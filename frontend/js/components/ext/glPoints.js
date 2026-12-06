// @ts-check
/**
 * Minimal build-free WebGL2 point renderer for large clouds (real lidar: ~380k points per frame).
 *
 * One shared WebGL2 context on an offscreen canvas renders a view's points and is composited into the view's
 * own 2D canvas with drawImage (grids, boxes, labels stay on the 2D API). Three projections run in the vertex
 * shader, so the CPU never touches the points per draw:
 *   bev     x forward up, y left left: sx = W/2 - (y - cy) * scale, sy = H/2 - (x - cx) * scale (BevCanvas)
 *   orbit   perspective from the orbit camera (player_logic.orbitProjector), depth-tested
 *   camera  cylindrical / deformed-cylinder model of core/geometry.js cameraUV, depth = rho, image bounds culled;
 *           a virtual pinhole (intrinsics.model 'pinhole', core/rectify.js) for the rectified camera view
 * Columns are uploaded once per array object (x, y, z Float32Array; packed RGBA Uint32Array; 0/1 Uint8Array mask;
 * optional Uint8Array sizes) and kept in a byte-bounded GPU buffer LRU.
 *
 * `GLPoints.get()` returns null when WebGL2 is unavailable, the context is lost, or it is disabled with
 * `?gl=0` / localStorage `gtwb.gl = '0'`; callers then use the Canvas 2D splatter (pointSplat.js).
 */

import { bus } from '../../core/events.js';
import { netEvents } from '../../api/client.js';

const VS = `#version 300 es
precision highp float;
in float a_x; in float a_y; in float a_z; in vec4 a_color; in float a_vis; in float a_size;
uniform int u_mode;
uniform vec2 u_vp;
uniform vec3 u_bev;            // cx, cy, scale (device px per m)
uniform vec3 u_eye; uniform vec3 u_f; uniform vec3 u_r; uniform vec3 u_u; uniform float u_focal;
uniform mat3 u_R; uniform vec3 u_t; uniform vec4 u_intr; uniform float u_cut; uniform vec2 u_img; uniform float u_k;
uniform float u_far; uniform float u_sizeScale; uniform int u_pinOn; uniform vec4 u_pin;
out vec4 v_color;
const vec4 HIDE = vec4(2.0, 2.0, 2.0, 1.0);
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
  gl_PointSize = max(1.0, a_size * u_sizeScale);
  v_color = a_color;
  if (a_vis < 0.5 || isnan(a_x) || isnan(a_y) || a_x != a_x || a_y != a_y) { gl_Position = HIDE; return; }
  vec2 px; float depth = 0.5;
  if (u_mode == 0) {
    px = vec2(u_vp.x * 0.5 - (a_y - u_bev.y) * u_bev.z, u_vp.y * 0.5 - (a_x - u_bev.x) * u_bev.z);
  } else if (u_mode == 1) {
    if (isnan(a_z)) { gl_Position = HIDE; return; }
    vec3 d = vec3(a_x, a_y, a_z) - u_eye;
    float dd = dot(d, u_f);
    if (dd < 0.1) { gl_Position = HIDE; return; }
    px = vec2(u_vp.x * 0.5 + u_focal * dot(d, u_r) / dd, u_vp.y * 0.5 - u_focal * dot(d, u_u) / dd);
    depth = clamp(dd / u_far, 0.0, 1.0);
  } else {
    if (isnan(a_z)) { gl_Position = HIDE; return; }
    vec3 c = u_R * (vec3(a_x, a_y, a_z) - u_t);
    if (!(c.z > 0.5)) { gl_Position = HIDE; return; }
    vec2 uv = u_pinOn == 1 ? vec2(u_pin.z + u_pin.x * c.x / c.z, u_pin.w + u_pin.y * c.y / c.z) : camUV(c);
    if (!(uv.x >= 0.0 && uv.x < u_img.x && uv.y >= 0.0 && uv.y < u_img.y)) { gl_Position = HIDE; return; }
    px = uv * u_k;
    depth = clamp(sqrt(c.x * c.x + c.z * c.z) / u_far, 0.0, 1.0);
  }
  gl_Position = vec4(px.x / u_vp.x * 2.0 - 1.0, 1.0 - px.y / u_vp.y * 2.0, depth * 2.0 - 1.0, 1.0);
}`;

const FS = `#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 o;
void main() { o = v_color; }`;

// Depth pre-pass of an occluder mesh (the ego car in the orbit view): writes only depth, with the same linear
// depth mapping as the points. Homogeneous form (w = depth along the view axis) keeps the interpolation
// perspective-correct, so v_dd is exact per fragment.
const OCC_VS = `#version 300 es
precision highp float;
in vec3 a_p;
uniform vec2 u_vp; uniform vec3 u_eye; uniform vec3 u_f; uniform vec3 u_r; uniform vec3 u_u; uniform float u_focal;
out float v_dd;
void main() {
  vec3 d = a_p - u_eye;
  float dd = dot(d, u_f);
  v_dd = dd;
  gl_Position = vec4(2.0 * u_focal * dot(d, u_r) / u_vp.x, 2.0 * u_focal * dot(d, u_u) / u_vp.y, 0.0, dd);
}`;

const OCC_FS = `#version 300 es
precision highp float;
in float v_dd;
uniform float u_far; uniform float u_bias;
out vec4 o;
void main() { o = vec4(0.0); gl_FragDepth = clamp((v_dd + u_bias) / u_far, 0.0, 1.0); }`;

/**
 * @typedef {Object} GLLayer
 * @property {Float32Array} xs @property {Float32Array} ys @property {Float32Array | null} [zs]
 * @property {Uint32Array} colors packed RGBA (0xAABBGGRR)
 * @property {Uint8Array} visible 0/1
 * @property {Uint8Array | null} [sizes] css px per point (null: `size`), scaled by `dpr`
 * @property {number} size device px (constant size)
 * @property {number} [dpr] device pixel ratio applied to `sizes`
 */
/**
 * @typedef {{mode: 'bev', cx: number, cy: number, scale: number}
 *   | {mode: 'orbit', eye: number[], f: number[], r: number[], u: number[], focal: number, far?: number}
 *   | {mode: 'camera', cam: any, k: number, far?: number}} GLView
 */

/** Depth bias of the occluder (m): returns lying on the car's skin stay visible. */
export const OCC_BIAS_M = 0.04;
const GPU_BUDGET = 384 * 2 ** 20;
/** @type {GLPoints | null | undefined} */
let shared;

let forcedOff = false;

function disabledByUser() {
  if (forcedOff) return true;
  try {
    if (new URLSearchParams(location.search).get('gl') === '0') return true;
    return localStorage.getItem('gtwb.gl') === '0';
  } catch {
    return false;
  }
}

export class GLPoints {
  /** The shared renderer, or null (no WebGL2 / disabled / lost). */
  static get() {
    if (shared === undefined) {
      shared = null;
      if (!disabledByUser() && typeof document !== 'undefined') {
        try { shared = new GLPoints(); } catch { shared = null; }
      }
    }
    return shared && !shared.lost ? shared : null;
  }

  /** Switch to the Canvas 2D fallback for this page (advisory tray action). */
  static disable() { forcedOff = true; if (shared) shared.dispose(); shared = null; }

  /** For tests: forget the shared instance. */
  static reset() { if (shared) shared.dispose(); shared = undefined; }

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 2;
    this.canvas.height = 2;
    const gl = /** @type {WebGL2RenderingContext | null} */ (this.canvas.getContext('webgl2', {
      alpha: true, premultipliedAlpha: false, antialias: false, depth: true, preserveDrawingBuffer: false,
    }));
    if (!gl) throw new Error('WebGL2 not available');
    this.gl = gl;
    this.lost = false;
    this.canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; this.buffers.clear(); this.gpuBytes = 0; bus.emit('webgl-lost', {}); });
    this.canvas.addEventListener('webglcontextrestored', () => { this._init(); this.lost = false; bus.emit('webgl-restored', {}); });
    /** @type {Map<ArrayBufferView, {buf: WebGLBuffer, bytes: number, used: number}>} */
    this.buffers = new Map();
    this.gpuBytes = 0;
    this.draws = 0;
    this.uploadMs = 0;   // buffer upload time since the last render() (per-stage timing: 'upload')
    this._init();
  }

  _init() {
    const gl = this.gl;
    const sh = (/** @type {number} */ type, /** @type {string} */ src) => {
      const s = /** @type {WebGLShader} */ (gl.createShader(type));
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('GL shader: ' + gl.getShaderInfoLog(s));
      return s;
    };
    const p = /** @type {WebGLProgram} */ (gl.createProgram());
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('GL link: ' + gl.getProgramInfoLog(p));
    this.prog = p;
    /** @type {Record<string, number>} */
    this.attr = {};
    for (const a of ['a_x', 'a_y', 'a_z', 'a_color', 'a_vis', 'a_size']) this.attr[a] = gl.getAttribLocation(p, a);
    /** @type {Record<string, WebGLUniformLocation | null>} */
    this.uni = {};
    for (const u of ['u_mode', 'u_vp', 'u_bev', 'u_eye', 'u_f', 'u_r', 'u_u', 'u_focal', 'u_R', 'u_t', 'u_intr', 'u_cut',
      'u_img', 'u_k', 'u_far', 'u_sizeScale', 'u_pinOn', 'u_pin']) this.uni[u] = gl.getUniformLocation(p, u);
    this.vao = gl.createVertexArray();
    // the occluder pre-pass program is built lazily on the first orbit draw that has an occluder (see _occProgram)
    this.occProg = null;
    this.occFailed = false;
    this.occVao = null;
    this.buffers = new Map();
    this.gpuBytes = 0;
  }

  /**
   * The occluder program (compiled and linked on first use). A failure disables only the pre-pass, never the points.
   * @returns {WebGLProgram | null}
   */
  _occProgram() {
    if (this.occProg || this.occFailed) return this.occProg;
    const gl = this.gl;
    try {
      const sh = (/** @type {number} */ type, /** @type {string} */ src) => {
        const s = /** @type {WebGLShader} */ (gl.createShader(type));
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('GL shader: ' + gl.getShaderInfoLog(s));
        return s;
      };
      const op = /** @type {WebGLProgram} */ (gl.createProgram());
      gl.attachShader(op, sh(gl.VERTEX_SHADER, OCC_VS));
      gl.attachShader(op, sh(gl.FRAGMENT_SHADER, OCC_FS));
      gl.linkProgram(op);
      if (!gl.getProgramParameter(op, gl.LINK_STATUS)) throw new Error('GL link: ' + gl.getProgramInfoLog(op));
      this.occAttr = gl.getAttribLocation(op, 'a_p');
      /** @type {Record<string, WebGLUniformLocation | null>} */
      this.occUni = {};
      for (const u of ['u_vp', 'u_eye', 'u_f', 'u_r', 'u_u', 'u_focal', 'u_far', 'u_bias']) this.occUni[u] = gl.getUniformLocation(op, u);
      this.occVao = gl.createVertexArray();
      this.occProg = op;
    } catch {
      this.occProg = null;
      this.occFailed = true;
    }
    return this.occProg;
  }

  dispose() {
    for (const b of this.buffers.values()) this.gl.deleteBuffer(b.buf);
    this.buffers.clear();
    this.gpuBytes = 0;
  }

  /** GPU buffer of a typed array (uploaded once per array object, LRU by bytes). @param {ArrayBufferView} arr */
  _buffer(arr) {
    const gl = this.gl;
    let e = this.buffers.get(arr);
    if (!e) {
      const t0 = performance.now();
      const buf = /** @type {WebGLBuffer} */ (gl.createBuffer());
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      this.uploadMs += performance.now() - t0;
      e = { buf, bytes: arr.byteLength, used: 0 };
      this.buffers.set(arr, e);
      this.gpuBytes += e.bytes;
      this._evict(arr);
    }
    e.used = ++this.draws;
    return e.buf;
  }

  /** @param {ArrayBufferView} keep */
  _evict(keep) {
    if (this.gpuBytes <= GPU_BUDGET) return;
    const order = Array.from(this.buffers.entries()).sort((a, b) => a[1].used - b[1].used);
    for (const [k, e] of order) {
      if (this.gpuBytes <= GPU_BUDGET * 0.75) break;
      if (k === keep) continue;
      this.gl.deleteBuffer(e.buf);
      this.buffers.delete(k);
      this.gpuBytes -= e.bytes;
    }
  }

  stats() {
    return { gpu_bytes: this.gpuBytes, buffers: this.buffers.size, budget_bytes: GPU_BUDGET, lost: this.lost };
  }

  /**
   * Draw layers for one view and composite them onto `target` (device pixels, identity transform).
   * @param {CanvasRenderingContext2D} target @param {number} W device px @param {number} H device px
   * @param {GLLayer[]} layers @param {GLView} view
   * @param {Float32Array | null} [occ] orbit mode: occluder triangles (xyz triples, world frame) written to the depth
   *   buffer first (with a small bias so returns on the skin stay visible), hiding points behind them
   * @returns {boolean} false when the context is lost (caller falls back to Canvas 2D)
   */
  render(target, W, H, layers, view, occ = null) {
    if (this.lost) return false;
    const gl = this.gl;
    W = Math.max(1, Math.floor(W));
    H = Math.max(1, Math.floor(H));
    if (this.canvas.width < W || this.canvas.height < H) {
      this.canvas.width = Math.max(this.canvas.width, W);
      this.canvas.height = Math.max(this.canvas.height, H);
    }
    const CH = this.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    const U = this.uni;
    gl.uniform2f(U.u_vp, W, H);
    const far = /** @type {any} */ (view).far || 2000;
    gl.uniform1f(U.u_far, far);
    if (view.mode === 'bev') {
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1i(U.u_mode, 0);
      gl.uniform3f(U.u_bev, view.cx, view.cy, view.scale);
    } else if (view.mode === 'orbit') {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.uniform1i(U.u_mode, 1);
      gl.uniform3fv(U.u_eye, view.eye);
      gl.uniform3fv(U.u_f, view.f);
      gl.uniform3fv(U.u_r, view.r);
      gl.uniform3fv(U.u_u, view.u);
      gl.uniform1f(U.u_focal, view.focal);
    } else {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      const cam = view.cam;
      gl.uniform1i(U.u_mode, 2);
      const R = cam.R;
      gl.uniformMatrix3fv(U.u_R, false, [R[0][0], R[0][1], R[0][2], R[1][0], R[1][1], R[1][2], R[2][0], R[2][1], R[2][2]]);
      gl.uniform3f(U.u_t, cam.t[0], cam.t[1], cam.t[2]);
      const I = cam.intrinsics;
      gl.uniform4f(U.u_intr, I.fu, I.fv, I.u0, I.v0);
      gl.uniform1f(U.u_cut, I.cut_angle || 0);
      const pin = I.model === 'pinhole';
      gl.uniform1i(U.u_pinOn, pin ? 1 : 0);
      gl.uniform4f(U.u_pin, pin ? I.fx : 0, pin ? I.fy : 0, pin ? I.cx : 0, pin ? I.cy : 0);
      gl.uniform2f(U.u_img, cam.image_size[0], cam.image_size[1]);
      gl.uniform1f(U.u_k, view.k);
    }
    if (occ && occ.length && view.mode === 'orbit' && this._occProgram()) {
      gl.useProgram(this.occProg);
      gl.bindVertexArray(this.occVao);
      const O = this.occUni;
      gl.uniform2f(O.u_vp, W, H);
      gl.uniform3fv(O.u_eye, view.eye);
      gl.uniform3fv(O.u_f, view.f);
      gl.uniform3fv(O.u_r, view.r);
      gl.uniform3fv(O.u_u, view.u);
      gl.uniform1f(O.u_focal, view.focal);
      gl.uniform1f(O.u_far, far);
      gl.uniform1f(O.u_bias, OCC_BIAS_M);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._buffer(occ));
      gl.enableVertexAttribArray(this.occAttr);
      gl.vertexAttribPointer(this.occAttr, 3, gl.FLOAT, false, 0, 0);
      gl.colorMask(false, false, false, false);
      gl.depthMask(true);
      gl.drawArrays(gl.TRIANGLES, 0, occ.length / 3);
      gl.colorMask(true, true, true, true);
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);
    }
    const A = this.attr;
    const bindF = (/** @type {number} */ loc, /** @type {ArrayBufferView | null | undefined} */ arr, /** @type {number} */ n, /** @type {number} */ type, /** @type {boolean} */ norm, /** @type {number} */ fallback) => {
      if (loc < 0) return;
      if (!arr) {
        gl.disableVertexAttribArray(loc);
        gl.vertexAttrib1f(loc, fallback);
        return;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this._buffer(arr));
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, n, type, norm, 0, 0);
    };
    for (const L of layers) {
      const n = L.xs.length;
      if (!n) continue;
      bindF(A.a_x, L.xs, 1, gl.FLOAT, false, 0);
      bindF(A.a_y, L.ys, 1, gl.FLOAT, false, 0);
      bindF(A.a_z, L.zs || null, 1, gl.FLOAT, false, 0);
      bindF(A.a_color, L.colors, 4, gl.UNSIGNED_BYTE, true, 1);
      bindF(A.a_vis, L.visible, 1, gl.UNSIGNED_BYTE, false, 1);
      bindF(A.a_size, L.sizes || null, 1, gl.UNSIGNED_BYTE, false, L.size);
      gl.uniform1f(U.u_sizeScale, L.sizes ? (L.dpr || 1) : 1);
      gl.drawArrays(gl.POINTS, 0, n);
    }
    gl.disable(gl.SCISSOR_TEST);
    if (this.uploadMs > 0.5) netEvents.emit('stage', { name: 'upload', dur: this.uploadMs });
    this.uploadMs = 0;
    target.save();
    target.setTransform(1, 0, 0, 1, 0, 0);
    target.drawImage(this.canvas, 0, CH - H, W, H, 0, 0, W, H);
    target.restore();
    return !gl.isContextLost();
  }
}

/**
 * Orbit camera basis for the GL view (same maths as player_logic.orbitProjector).
 * @param {{yaw: number, pitch: number, dist: number, target: number[], fov?: number}} cam @param {number} H css px
 * @param {number} dpr
 */
export function orbitGLView(cam, H, dpr) {
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const ex = cam.target[0] + cam.dist * cp * cy, ey = cam.target[1] + cam.dist * cp * sy, ez = cam.target[2] + cam.dist * sp;
  let fx = cam.target[0] - ex, fy = cam.target[1] - ey, fz = cam.target[2] - ez;
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let rx = fy, ry = -fx;
  const rz = 0;
  const rl = Math.hypot(rx, ry) || 1;
  rx /= rl; ry /= rl;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  const focal = ((H * dpr) / 2) / Math.tan(((cam.fov ?? 50) * Math.PI) / 360);
  return /** @type {GLView} */ ({ mode: 'orbit', eye: [ex, ey, ez], f: [fx, fy, fz], r: [rx, ry, rz], u: [ux, uy, uz], focal, far: Math.max(500, cam.dist * 20) });
}
