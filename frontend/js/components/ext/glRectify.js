// @ts-check
/**
 * Image warp of the rectified camera view (core/rectify.js): native cylinder / deformed-cylinder image -> virtual
 * pinhole, per output pixel in a WebGL2 fragment shader (the same camUV maths as glPoints.js / geometry.cameraUV).
 * One shared offscreen context; source textures are uploaded once per decoded image (small LRU). Without WebGL2 a CPU
 * lookup map (rectify.buildMap) remaps the pixels (cached per camera geometry and output size).
 */
import { buildMap } from '../../core/rectify.js';

const VS = `#version 300 es
in vec2 a_p;
void main() { gl_Position = vec4(a_p, 0.0, 1.0); }`;

const FS = `#version 300 es
precision highp float;
uniform sampler2D u_src;
uniform vec2 u_out;          // output size (device px)
uniform vec4 u_pin;          // virtual fx, fy, cx, cy (virtual image px)
uniform vec2 u_vsize;        // virtual image size (px)
uniform vec4 u_intr;         // native fu, fv, u0, v0
uniform float u_cut;
uniform vec2 u_nsize;        // native image size (px)
out vec4 o;
vec2 camUV(vec3 c) {
  float fu = u_intr.x, fv = u_intr.y, u0 = u_intr.z, v0 = u_intr.w;
  float rho = sqrt(c.x * c.x + c.z * c.z);
  float r = max(rho, 1e-6);
  float alpha = atan(c.y, r);
  if (!(u_cut > 0.0) || abs(alpha) <= u_cut) {
    return vec2(u0 + fu * atan(c.x, c.z), v0 + fv * (rho > 1e-9 ? c.y / rho : 0.0));
  }
  float ch = tan(u_cut);
  float delta = asin(clamp(ch * cos(alpha), -1.0, 1.0));
  bool upper = alpha < -u_cut;
  float beta = upper ? alpha + delta : alpha - delta;
  float shift = upper ? -ch : ch;
  float sx = -cos(beta) * (-c.x / r), sy = sin(beta), sz = cos(beta) * (c.z / r);
  float rd = max(length(vec2(sx, sy)), 1e-6);
  float f = atan(rd, sz) / rd;
  float u = u0 + sx * f * fu;
  float w = ((u - u0) / fu) * 0.6366197723675814;
  return vec2(u, (v0 + shift * fv) + sy * f * (1.0 - 0.329594 * w * w) * fv);
}
void main() {
  vec2 px = vec2(gl_FragCoord.x, u_out.y - gl_FragCoord.y) / u_out * u_vsize;   // virtual image px, y down
  vec3 ray = vec3((px.x - u_pin.z) / u_pin.x, (px.y - u_pin.w) / u_pin.y, 1.0);
  vec2 s = camUV(ray) / u_nsize;
  if (s.x < 0.0 || s.x >= 1.0 || s.y < 0.0 || s.y >= 1.0) { o = vec4(0.0); return; }
  o = texture(u_src, s);
}`;

/** @type {GLRectify | null | undefined} */
let shared;

export class GLRectify {
  static get() {
    if (shared === undefined) {
      shared = null;
      try { shared = new GLRectify(); } catch { shared = null; }
    }
    return shared && !shared.lost ? shared : null;
  }

  constructor() {
    this.canvas = document.createElement('canvas');
    const gl = /** @type {WebGL2RenderingContext | null} */ (this.canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: false }));
    if (!gl) throw new Error('WebGL2 not available');
    this.gl = gl;
    this.lost = false;
    this.canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; this.tex.clear(); });
    this.canvas.addEventListener('webglcontextrestored', () => { this._init(); this.lost = false; });
    /** @type {Map<any, WebGLTexture>} */
    this.tex = new Map();
    this._init();
  }

  _init() {
    const gl = this.gl;
    const sh = (/** @type {number} */ t, /** @type {string} */ src) => {
      const s = /** @type {WebGLShader} */ (gl.createShader(t));
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('rectify shader: ' + gl.getShaderInfoLog(s));
      return s;
    };
    const p = /** @type {WebGLProgram} */ (gl.createProgram());
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('rectify link: ' + gl.getProgramInfoLog(p));
    this.prog = p;
    /** @type {Record<string, WebGLUniformLocation | null>} */
    this.u = {};
    for (const n of ['u_src', 'u_out', 'u_pin', 'u_vsize', 'u_intr', 'u_cut', 'u_nsize']) this.u[n] = gl.getUniformLocation(p, n);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(p, 'a_p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.tex = new Map();
  }

  /** @param {ImageBitmap | HTMLImageElement} img */
  _texture(img) {
    const gl = this.gl;
    let t = this.tex.get(img);
    if (t) {
      this.tex.delete(img);
      this.tex.set(img, t);
      return t;
    }
    t = /** @type {WebGLTexture} */ (gl.createTexture());
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    this.tex.set(img, t);
    while (this.tex.size > 24) {
      const [k, old] = /** @type {[any, WebGLTexture]} */ (this.tex.entries().next().value);
      gl.deleteTexture(old);
      this.tex.delete(k);
    }
    return t;
  }

  /**
   * Draw the rectified image of `img` (native camera `virt.native`) into target (device px W x H).
   * @param {CanvasRenderingContext2D} target @param {number} W @param {number} H @param {ImageBitmap | HTMLImageElement} img @param {any} virt
   */
  render(target, W, H, img, virt) {
    if (this.lost) return false;
    const gl = this.gl;
    W = Math.max(1, Math.floor(W)); H = Math.max(1, Math.floor(H));
    if (this.canvas.width !== W || this.canvas.height !== H) { this.canvas.width = W; this.canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._texture(img));
    const P = virt.intrinsics, N = virt.native.intrinsics;
    gl.uniform1i(this.u.u_src, 0);
    gl.uniform2f(this.u.u_out, W, H);
    gl.uniform4f(this.u.u_pin, P.fx, P.fy, P.cx, P.cy);
    gl.uniform2f(this.u.u_vsize, virt.image_size[0], virt.image_size[1]);
    gl.uniform4f(this.u.u_intr, N.fu, N.fv, N.u0, N.v0);
    gl.uniform1f(this.u.u_cut, N.cut_angle || 0);
    gl.uniform2f(this.u.u_nsize, virt.native.image_size[0], virt.native.image_size[1]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    target.save();
    target.setTransform(1, 0, 0, 1, 0, 0);
    target.drawImage(this.canvas, 0, 0);
    target.restore();
    return !gl.isContextLost();
  }
}

/** @type {Map<string, {map: Float32Array, w: number, h: number}>} */
const cpuMaps = new Map();

/**
 * CPU fallback: remap at a reduced resolution (<= 480 px wide) with a cached lookup map.
 * @param {CanvasRenderingContext2D} target @param {number} W @param {number} H @param {ImageBitmap | HTMLImageElement} img @param {any} virt
 */
export function rectifyCPU(target, W, H, img, virt) {
  const w = Math.min(480, Math.max(1, Math.floor(W))), hh = Math.max(1, Math.round((w * H) / W));
  const key = `${virt.id}|${JSON.stringify(virt.native.intrinsics)}|${virt.image_size}|${w}x${hh}`;
  let m = cpuMaps.get(key);
  if (!m) {
    m = { map: buildMap(virt, w, hh), w, h: hh };
    cpuMaps.set(key, m);
    if (cpuMaps.size > 16) cpuMaps.delete(/** @type {string} */ (cpuMaps.keys().next().value));
  }
  const iw = 'naturalWidth' in img ? img.naturalWidth : img.width, ih = 'naturalHeight' in img ? img.naturalHeight : img.height;
  const src = document.createElement('canvas');
  src.width = iw; src.height = ih;
  const sctx = /** @type {CanvasRenderingContext2D} */ (src.getContext('2d'));
  sctx.drawImage(img, 0, 0);
  const sd = sctx.getImageData(0, 0, iw, ih).data;
  const out = new ImageData(w, hh);
  const kx = iw / virt.native.image_size[0], ky = ih / virt.native.image_size[1];
  for (let i = 0, n = w * hh; i < n; i++) {
    const su = m.map[2 * i], sv = m.map[2 * i + 1];
    if (!(su === su)) continue;   // NaN: outside the native image
    const x = Math.min(iw - 1, (su * kx) | 0), y = Math.min(ih - 1, (sv * ky) | 0);
    const s = 4 * (y * iw + x), d = 4 * i;
    out.data[d] = sd[s]; out.data[d + 1] = sd[s + 1]; out.data[d + 2] = sd[s + 2]; out.data[d + 3] = 255;
  }
  const tmp = document.createElement('canvas');
  tmp.width = w; tmp.height = hh;
  /** @type {CanvasRenderingContext2D} */ (tmp.getContext('2d')).putImageData(out, 0, 0);
  target.save();
  target.setTransform(1, 0, 0, 1, 0, 0);
  target.drawImage(tmp, 0, 0, W, H);
  target.restore();
  return true;
}
