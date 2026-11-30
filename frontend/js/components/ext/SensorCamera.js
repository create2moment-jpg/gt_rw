// @ts-check
/**
 * Camera image with projected sensor points (cylindrical model of schemas/README.md) and projected 3D boxes.
 * Points are projected and drawn on the GPU (glPoints.js, WebGL2) when available, else projected on the CPU and
 * splatted; the CPU projection is computed lazily for picking, the selection ring and the in-view count.
 * Click picks the nearest projected point or box.
 */
import { h, rafCoalesce } from '../../core/util.js';
import { palette } from '../../core/colors.js';
import { cameraUV, projectBoxEdges, projectCylindrical, Z_MIN } from '../../core/geometry.js';
import { nearestScreenPoint } from '../../tabs/ext/player_logic.js';
import { PointSplatter } from './pointSplat.js';
import { GLPoints } from './glPoints.js';
import { GLRectify, rectifyCPU } from './glRectify.js';
import { virtualPinhole } from '../../core/rectify.js';
import { trackedFetchBlob, netEvents } from '../../api/client.js';

/**
 * Camera images, decoded once off the main thread (createImageBitmap) at the display resolution and kept in a small
 * LRU. A plain <img> of a 2304x1280 JPEG is re-decoded synchronously inside drawImage whenever the browser has dropped
 * its decoded copy (5 cameras: ~0.5 s on a revisited frame); a held ImageBitmap never is.
 * @typedef {{url: string, value: ImageBitmap | HTMLImageElement | null, promise: Promise<boolean>, bytes: number, t0?: number, state: 'loading' | 'loaded' | 'failed'}} CamImage
 */
/** @type {Map<string, CamImage>} */
const images = new Map();
export const IMAGE_DECODE_WIDTH = 640;      // px; the camera tiles are 280-600 css px wide
const IMAGE_BUDGET = 192 * 2 ** 20;         // decoded bytes kept (native memory; real data: ~25 frames x 5 cameras)
let imageBytes = 0;

function evictImages() {
  for (const [k, e] of images) {
    if (imageBytes <= IMAGE_BUDGET || images.size <= 10) break;
    images.delete(k);
    imageBytes -= e.bytes;
    if (e.value && 'close' in e.value) /** @type {ImageBitmap} */ (e.value).close();
  }
}

/**
 * The cached, decoded image of a URL (starts loading it): used for the frame on screen and to preload the
 * neighbouring frames' cameras. Never rejects; `value` stays null when the image cannot be loaded.
 * @param {string} url @returns {CamImage}
 */
export function preloadImage(url) {
  let e = images.get(url);
  if (e) {
    images.delete(url);     // LRU: most recent last
    images.set(url, e);
    return e;
  }
  /** @type {CamImage} */
  const ent = { url, value: null, promise: Promise.resolve(false), bytes: 0, t0: 0, state: /** @type {CamImage['state']} */ ('loading') };
  if (typeof createImageBitmap === 'function') {
    ent.promise = trackedFetchBlob(url)
      .then((blob) => { ent.t0 = performance.now(); return createImageBitmap(blob, { resizeWidth: IMAGE_DECODE_WIDTH, resizeQuality: 'medium' }); })
      .then((bm) => {
        netEvents.emit('stage', { name: 'client_decode', dur: performance.now() - (ent.t0 || performance.now()) });
        ent.value = bm;
        ent.bytes = bm.width * bm.height * 4;
        imageBytes += ent.bytes;
        evictImages();
        ent.state = 'loaded';
        return true;
      }, () => { ent.state = 'failed'; return false; });
  } else {
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    ent.value = img;
    ent.bytes = 1;
    ent.promise = new Promise((res) => {
      img.addEventListener('load', () => { ent.state = 'loaded'; res(true); }, { once: true });
      img.addEventListener('error', () => { ent.state = 'failed'; res(false); }, { once: true });
    });
  }
  images.set(url, ent);
  return ent;
}

/**
 * Resolves when the image is decoded (true) or failed / timed out (false); never rejects.
 * @param {CamImage} e @param {number} [ms]
 * @returns {Promise<boolean>}
 */
export function imageReady(e, ms = 5000) {
  return Promise.race([e.promise, new Promise((res) => setTimeout(() => res(false), ms))]).then((v) => !!v);
}

/** Decoded-image cache usage (Resources tab). */
export function imageCacheStats() {
  return { items: images.size, bytes: imageBytes, budget_bytes: IMAGE_BUDGET };
}

/**
 * @typedef {Object} CamLayer
 * @property {string} sensor
 * @property {Float32Array} xs @property {Float32Array} ys @property {Float32Array} zs
 * @property {Uint8Array} mask
 * @property {Uint32Array} colors
 * @property {number} size
 * @property {ReturnType<typeof projectPoints>} [proj] CPU projection (computed on demand)
 */

/**
 * Project points into a camera.
 * @param {any} cam frame camera {R, t, intrinsics, image_size}
 * @param {Float32Array} xs @param {Float32Array} ys @param {Float32Array} zs @param {Uint8Array} mask
 * @returns {{u: Float32Array, v: Float32Array, valid: Uint8Array, depth: Float32Array, count: number}}
 */
export function projectPoints(cam, xs, ys, zs, mask) {
  const n = xs.length;
  const u = new Float32Array(n), v = new Float32Array(n), depth = new Float32Array(n);
  const valid = new Uint8Array(n);
  const R = cam.R, t = cam.t;
  const { fu, fv, u0, v0 } = cam.intrinsics;
  const cut = cam.intrinsics.cut_angle || cam.intrinsics.model === 'pinhole' ? 1 : 0;   // non-cylinder: geometry.cameraUV
  const [W, H] = cam.image_size;
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    const dx = xs[i] - t[0], dy = ys[i] - t[1], dz = zs[i] - t[2];
    const cx = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz;
    const cy = R[0][1] * dx + R[1][1] * dy + R[2][1] * dz;
    const cz = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz;
    if (!(cz > Z_MIN)) continue;
    const rho = Math.sqrt(cx * cx + cz * cz);
    let uu, vv;
    if (cut > 0) {
      [uu, vv] = cameraUV(cx, cy, cz, cam.intrinsics);
    } else {
      uu = u0 + fu * Math.atan2(cx, cz);
      vv = v0 + fv * (rho > 1e-9 ? cy / rho : 0);
    }
    if (!(uu >= 0 && uu < W && vv >= 0 && vv < H)) continue;
    u[i] = uu; v[i] = vv; depth[i] = rho; valid[i] = 1;
    count++;
  }
  return { u, v, valid, depth, count };
}

export class SensorCamera {
  /**
   * @param {HTMLElement} parent
   * @param {{onPick?: (pick: any) => void}} [opts]
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'cam-canvas' }));
    this.title = h('div', { class: 'cam-title' });
    this.root = h('div', { class: 'cam' }, this.title, this.canvas);
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {any} camera used for projection: the native one, or its virtual pinhole (rectified view) */
    this.cam = null;
    /** @type {any} */
    this.native = null;
    /** @type {{mode: 'native' | 'rectified', fovDeg: number, width: number, points: boolean, boxes: boolean}} */
    this.view = { mode: 'native', fovDeg: 100, width: 960, points: true, boxes: true };
    this.subtitle = '';
    /** @type {CamImage | null} */
    this.img = null;
    /** @type {CamLayer[]} */
    this.layers = [];
    /** @type {import('../CameraView.js').CamBox[]} */
    this.boxes = [];
    /** @type {{sensor: string, i: number} | null} */
    this.selected = null;
    this.splat = new PointSplatter();
    this.width = 0;
    this.height = 0;
    this.scale = 1;
    this.dpr = 1;
    /** @type {Array<{u: number, v: number, pick: any}>} */
    this.boxPicks = [];
    /** what the last draw showed (Display health) */
    this.lastDraw = { image: false, gl: false, boxes: 0, points: false };
    this.requestDraw = rafCoalesce(() => this.draw());
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.root);
    this.canvas.addEventListener('click', (e) => this._click(e));
  }

  /** @param {any} cam @param {string | null} url @param {string} [subtitle] */
  setCamera(cam, url, subtitle) {
    const same = this.native === cam;
    this.native = cam;
    this.subtitle = subtitle || '';
    if (!same || !this.cam) this._project();
    this.img = null;
    if (url) {
      const img = preloadImage(url);
      this.img = img;
      if (!img.value || ('complete' in img.value && !img.value.complete)) {
        img.promise.then(() => { if (this.img === img) this.requestDraw(); });
      }
    }
    this._resize();
    this.requestDraw();
  }

  /**
   * Native image or the rectified virtual pinhole (camera.view setting). @param {Partial<SensorCamera['view']>} v
   */
  setView(v) {
    const next = { ...this.view, ...v };
    if (JSON.stringify(next) === JSON.stringify(this.view)) return;
    this.view = next;
    if (this.native) { this._project(); this._resize(); this.requestDraw(); }
  }

  _project() {
    const cam = this.native;
    if (!cam) return;
    const rect = this.view.mode === 'rectified' && cam.intrinsics && cam.intrinsics.model !== 'pinhole';
    this.cam = rect ? virtualPinhole(cam, { fovDeg: this.view.fovDeg, width: this.view.width }) : cam;
    for (const L of this.layers) delete L.proj;
    this.title.textContent = `${cam.id}${rect ? ` · rectified ${Math.round(this.cam.hfovDeg)}°` : ''}${this.subtitle ? ' · ' + this.subtitle : ''}`;
    this.root.classList.toggle('cam-rectified', rect);
  }

  /** CPU projection of a layer (cached on the layer). @param {CamLayer} L */
  proj(L) {
    if (!L.proj) L.proj = projectPoints(this.cam, L.xs, L.ys, L.zs, L.mask);
    return L.proj;
  }

  /** Display health: what this camera shows now. */
  status() {
    const rect = !!(this.cam && this.native && this.cam !== this.native);
    return { id: this.native ? this.native.id : null, url: this.img ? this.img.url : null,
      state: this.img ? this.img.state : 'none', mode: rect ? 'rectified' : 'native', ...this.lastDraw };
  }

  /** Resolves when this camera's image is ready (loaded or failed). */
  ready() {
    return this.img ? imageReady(this.img) : Promise.resolve(true);
  }

  /**
   * @param {CamLayer[]} layers
   * @param {import('../CameraView.js').CamBox[]} boxes
   * @param {{sensor: string, i: number} | null} selected
   */
  setContent(layers, boxes, selected) {
    this.layers = layers;
    this.boxes = boxes;
    this.selected = selected;
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this.root.remove();
  }

  _resize() {
    if (!this.cam) return;
    const [W, H] = this.cam.image_size;
    const w = Math.max(50, this.root.clientWidth || 300);
    const hh = Math.round((w * H) / W);
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && hh === this.height && dpr === this.dpr) return;
    this.width = w; this.height = hh; this.scale = w / W; this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(hh * dpr);
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = hh + 'px';
    this.requestDraw();
  }

  /** @param {MouseEvent} e */
  _click(e) {
    if (!this.opts.onPick) return;
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null;
    let bd = 7;
    for (const L of this.layers) {
      const P = this.proj(L);
      const sx = new Float32Array(P.u.length), sy = new Float32Array(P.u.length);
      for (let i = 0; i < sx.length; i++) { sx[i] = P.u[i] * this.scale; sy[i] = P.v[i] * this.scale; }
      const i = nearestScreenPoint(sx, sy, P.valid, x, y, 7);
      if (i >= 0) {
        const d = Math.hypot(sx[i] - x, sy[i] - y);
        if (d < bd) { bd = d; best = { type: 'point', sensor: L.sensor, i }; }
      }
    }
    if (!best) {
      let bb = 18;
      for (const p of this.boxPicks) {
        const d = Math.hypot(p.u * this.scale - x, p.v * this.scale - y);
        if (d < bb) { bb = d; best = p.pick; }
      }
    }
    this.opts.onPick(best);
  }

  draw() {
    const ctx = this.ctx;
    const pal = palette();
    if (!this.cam || !this.width) return;
    const dpr = this.dpr, s = this.scale;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, this.width, this.height);
    const im = this.img && this.img.value;
    const hasImage = !!(im && ('naturalWidth' in im ? im.complete && im.naturalWidth : im.width));
    if (im && hasImage) {
      ctx.globalAlpha = 0.85;
      if (this.cam !== this.native) {
        const rg = GLRectify.get();
        if (!(rg && rg.render(ctx, this.width * dpr, this.height * dpr, im, this.cam))) rectifyCPU(ctx, this.width * dpr, this.height * dpr, im, this.cam);
      } else ctx.drawImage(im, 0, 0, this.width, this.height);
      ctx.globalAlpha = 1;
    } else {
      ctx.fillStyle = pal.textDim;
      ctx.font = '10px monospace';
      ctx.fillText(!this.img ? 'no image captured' : this.img.state === 'failed' ? 'image failed to load' : 'loading image…', 6, 14);
    }
    const layers = this.view.points ? this.layers : [];
    const gl = layers.length ? GLPoints.get() : null;
    const glOk = !layers.length || (!!gl && gl.render(ctx, this.width * dpr, this.height * dpr,
      layers.map((L) => ({ xs: L.xs, ys: L.ys, zs: L.zs, colors: L.colors, visible: L.mask, size: Math.max(1, Math.round(L.size * dpr)) })),
      { mode: 'camera', cam: this.cam, k: s * dpr, far: 1000 }));
    if (!glOk) {
      this.splat.begin(this.width * dpr, this.height * dpr);
      for (const L of layers) {
        const P = this.proj(L);
        const n = P.u.length;
        const sx = new Float32Array(n), sy = new Float32Array(n);
        for (let i = 0; i < n; i++) { sx[i] = P.u[i] * s * dpr; sy[i] = P.v[i] * s * dpr; }
        this.splat.draw(sx, sy, L.colors, null, Math.max(1, Math.round(L.size * dpr)), P.valid, P.depth);
      }
      this.splat.end(ctx);
    }
    this.boxPicks = [];
    let boxesDrawn = 0;
    ctx.save();
    ctx.scale(s, s);
    for (const b of this.view.boxes ? this.boxes : []) {
      const runs = projectBoxEdges(b, this.cam, this.cam === this.native ? 5 : 4);
      if (!runs.length) continue;
      ctx.lineWidth = (b.selected ? 2.5 : b.width ?? 1.2) / s;
      ctx.strokeStyle = b.selected ? pal.select : b.color;
      ctx.setLineDash((b.dash || []).map((x) => x / s));
      ctx.beginPath();
      for (const run of runs) {
        ctx.moveTo(run[0][0], run[0][1]);
        for (let i = 1; i < run.length; i++) ctx.lineTo(run[i][0], run[i][1]);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      boxesDrawn++;
      const c = projectCylindrical(b.center, this.cam);
      if (c.front && b.pick !== undefined) this.boxPicks.push({ u: c.u, v: c.v, pick: b.pick });
    }
    ctx.restore();
    this.lastDraw = { image: hasImage, gl: layers.length > 0 && glOk, boxes: boxesDrawn, points: layers.length > 0 };
    if (this.selected) {
      const L = this.layers.find((x) => x.sensor === this.selected?.sensor);
      const i = this.selected.i;
      const P = L && i < L.xs.length ? projectPoints(this.cam, L.xs.subarray(i, i + 1), L.ys.subarray(i, i + 1), L.zs.subarray(i, i + 1), L.mask.subarray(i, i + 1)) : null;
      if (P && P.valid[0]) {
        ctx.strokeStyle = pal.select;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(P.u[0] * s, P.v[0] * s, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    // in-view count: free with the CPU fallback; with the GPU path only once a pick projected the layers
    const known = this.layers.every((L) => L.proj);
    let n = 0;
    for (const L of this.layers) n += L.proj ? L.proj.count : L.xs.length;
    ctx.fillStyle = pal.textDim;
    ctx.font = '10px monospace';
    ctx.fillText(known ? `${n} points projected` : `${n} points (GPU projected)`, 6, this.height - 6);
  }
}
