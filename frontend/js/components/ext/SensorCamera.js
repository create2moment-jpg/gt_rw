// @ts-check
/**
 * Camera image with projected sensor points (cylindrical model of schemas/README.md) and projected 3D boxes.
 * Points are projected and drawn on the GPU (glPoints.js, WebGL2) when available, else projected on the CPU and
 * splatted; the CPU projection is computed lazily for picking, the selection ring and the in-view count.
 * Click picks the nearest projected point or box.
 */
import { toggleMaximize, releaseMaximize, isMaximized } from '../../core/maximize.js';
import { h, rafCoalesce } from '../../core/util.js';
import { keepDrawn } from '../../core/redraw.js';
import { palette, withAlpha } from '../../core/colors.js';
import { cameraUV, projectBoxEdges, projectCylindrical, projectPolyline, Z_MIN } from '../../core/geometry.js';
import { nearestScreenPoint } from '../../tabs/ext/player_logic.js';
import { PointSplatter } from './pointSplat.js';
import { GLPoints } from './glPoints.js';
import { GLRectify, rectifyCPU } from './glRectify.js';
import { virtualPinhole } from '../../core/rectify.js';
import { trackedFetchBlob, netEvents } from '../../api/client.js';
import { Tags, hull, pickHull, tracePath } from './boxDraw.js';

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
  if (e && e.state !== 'failed') {      // a failed one is asked for again (a timeout on a busy machine is no lasting error)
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

/** Largest zoomed canvas width in device pixels (memory: 8192 x 4608 x 4 B ~ 150 MB worst case). */
const MAX_CANVAS_PX = 8192;
/** Largest zoom of focusBox: beyond it the decoded picture shows no more detail. */
const FOCUS_ZOOM = 4;

export class SensorCamera {
  /**
   * Zoom: mouse wheel with Ctrl, or once the image was clicked (focused); drag pans when zoomed; double-click or 0
   * resets; + / - keys. The image, points and boxes are drawn again at the zoomed resolution (sharp, not a scaled
   * bitmap), up to MAX_CANVAS_PX device pixels wide. Title buttons: focus (onFocus, e.g. this camera alone at full
   * width) and fullscreen (browser fullscreen of this camera; Esc leaves).
   * @param {HTMLElement} parent
   * @param {{onPick?: (pick: any) => void, onFocus?: (cam: SensorCamera) => void, onResizeStart?: (cam: SensorCamera) => void, onResizeEnd?: (cam: SensorCamera, width: number) => void, boxesFirst?: () => boolean, decorate?: (ctx: CanvasRenderingContext2D, view: SensorCamera, project: (p: number[]) => [number, number] | null) => void}} [opts]  decorate: draws over the boxes; boxesFirst: a click inside a box picks the box, not a point in it
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'cam-canvas' }));
    this.title = h('span', { class: 'cam-title-text' });
    this.zoomLabel = h('span', { class: 'cam-zoom', hidden: true, title: 'zoom (double-click or 0 resets)' });
    const tbtn = (/** @type {string} */ label, /** @type {string} */ title, /** @type {() => void} */ fn) =>
      h('button', { class: 'cam-btn', type: 'button', title, 'aria-label': title, onclick: (/** @type {Event} */ e) => { e.stopPropagation(); fn(); } }, label);
    this.focusBtn = opts.onFocus ? tbtn('⤢', 'Focus: this camera alone, full width (again to go back)', () => opts.onFocus?.(this)) : null;
    this.head = h('div', { class: 'cam-title' }, this.title, h('span', { class: 'cam-tools' }, this.zoomLabel,
      tbtn('−', 'Zoom out (-)', () => this.zoomBy(1 / 1.5)), tbtn('+', 'Zoom in (+); or Ctrl + wheel on the image', () => this.zoomBy(1.5)),
      this.focusBtn, this.maxBtn = tbtn('⛶', 'Maximise to the window (Esc restores; F11 for the whole screen)', () => this.toggleFullscreen())));
    this.viewport = h('div', { class: 'cam-viewport', tabindex: '0', 'aria-label': 'camera image: click to focus, wheel to zoom, drag to pan' }, this.canvas);
    // resize grip (bottom-right corner): drag to make this camera wider / narrower (opts.onResizeStart / End)
    this.grip = opts.onResizeEnd ? h('div', { class: 'cam-grip', title: 'Drag to resize this camera (Reset sizes in the camera bar)', 'aria-hidden': 'true' }) : null;
    this.root = h('div', { class: 'cam' }, this.head, this.viewport, this.grip);
    parent.appendChild(this.root);
    /** zoom factor (1 = fit width) and pan offset in CSS px of the zoomed canvas */
    this.zoom = 1;
    this.pan = { x: 0, y: 0 };
    this.baseW = 0;
    this.baseH = 0;
    this._wireZoom();
    if (this.grip) this._wireGrip(this.grip);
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
    /** @type {{points: number[][], color: string, width?: number, dash?: number[]}[]} lines on the ground (lane borders), under the boxes */
    this.ground = [];
    /** @type {{sensor: string, i: number} | null} */
    this.selected = null;
    this.splat = new PointSplatter();
    this.width = 0;
    this.height = 0;
    this.scale = 1;
    this.dpr = 1;
    /** @type {Array<{u: number, v: number, pick: any, hull: [number, number][]}>} */
    this.boxPicks = [];
    /** what the last draw showed (Display health) */
    this.lastDraw = { image: false, gl: false, boxes: 0, points: false };
    this.requestDraw = rafCoalesce(() => this.draw());
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.viewport);
    this._undraw = keepDrawn(this.canvas, () => this.requestDraw());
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
    const key = `${cam.id}|${rect ? 'rect' : 'native'}`;
    if (key !== this.zoomKey) {                 // another camera or view: start unzoomed; the next frame keeps the zoom
      this.zoomKey = key;
      this.zoom = 1;
      this.pan = { x: 0, y: 0 };
    }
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

  /** Lines on the ground of the vehicle frame, drawn under the boxes. @param {{points: number[][], color: string, width?: number, dash?: number[]}[]} lines */
  setGround(lines) {
    this.ground = lines;
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this._undraw();
    releaseMaximize(this.root);
    this.root.remove();
  }

  /** Maximise this camera to the browser window (core/maximize.js); the image then fits the window. */
  toggleFullscreen() {
    toggleMaximize(this.root, (on) => {
      this.maxBtn.textContent = on ? '✕' : '⛶';
      this._resize(true);
      if (on) this.viewport.focus();
    });
  }

  /** @param {number} f factor @param {number} [cx] anchor x in viewport px (default centre) @param {number} [cy] */
  zoomBy(f, cx, cy) { this.setZoom(this.zoom * f, cx, cy); }

  /** @param {number} k @param {number} [cx] @param {number} [cy] */
  setZoom(k, cx, cy) {
    if (!this.baseW) return;
    const dpr = window.devicePixelRatio || 1;
    const maxK = Math.max(1, Math.min(8, MAX_CANVAS_PX / (this.baseW * dpr)));
    const nk = Math.min(maxK, Math.max(1, k));
    if (nk === this.zoom) return;
    const ax = cx ?? this.baseW / 2, ay = cy ?? this.baseH / 2;
    const ux = (ax + this.pan.x) / this.zoom, uy = (ay + this.pan.y) / this.zoom;   // anchor in fit-width px
    this.zoom = nk;
    this.pan = { x: ux * nk - ax, y: uy * nk - ay };
    this._resize(true);
  }

  /** Zoom so that a box fills about a third of the picture, in its middle; outside the picture: the whole picture. @param {{center: number[], size: number[], yaw: number}} box */
  focusBox(box) {
    if (!this.cam) return;
    this._resize();
    const seen = projectBoxEdges(/** @type {any} */ (box), this.cam).flat();
    const us = seen.map((p) => p[0]), vs = seen.map((p) => p[1]), [W, H] = this.cam.image_size;
    const u0 = Math.min(...us), u1 = Math.max(...us), v0 = Math.min(...vs), v1 = Math.max(...vs);
    if (!seen.length || u1 < 0 || v1 < 0 || u0 > W || v0 > H) { this.resetZoom(); return; }
    const fit = this.baseW / W, k = Math.min((0.35 * W) / Math.max(1, u1 - u0), (0.35 * H) / Math.max(1, v1 - v0), FOCUS_ZOOM);
    this.resetZoom();
    this.setZoom(k);
    this.pan = { x: ((u0 + u1) / 2) * fit * this.zoom - this.baseW / 2, y: ((v0 + v1) / 2) * fit * this.zoom - this.baseH / 2 };
    this._clampPan();
  }

  resetZoom() { this.zoom = 1; this.pan = { x: 0, y: 0 }; this._resize(true); }

  /** Drag the corner grip: the camera's width follows the pointer (160 px .. its container's width). @param {HTMLElement} grip */
  _wireGrip(grip) {
    /** @type {{x: number, w: number, max: number} | null} */
    let d = null;
    grip.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      this.opts.onResizeStart?.(this);
      const parent = /** @type {HTMLElement | null} */ (this.root.parentElement);
      d = { x: e.clientX, w: this.root.getBoundingClientRect().width, max: parent ? parent.clientWidth : 4000 };
      grip.setPointerCapture(e.pointerId);
      this.root.classList.add('cam-resizing');
    });
    grip.addEventListener('pointermove', (e) => {
      if (!d) return;
      const w = Math.round(Math.max(160, Math.min(d.max, d.w + (e.clientX - d.x))));
      this.root.style.width = `${w}px`;
    });
    const end = () => {
      if (!d) return;
      d = null;
      this.root.classList.remove('cam-resizing');
      this.opts.onResizeEnd?.(this, Math.round(this.root.getBoundingClientRect().width));
    };
    grip.addEventListener('pointerup', end);
    grip.addEventListener('pointercancel', end);
    grip.addEventListener('dblclick', (e) => { e.stopPropagation(); this.opts.onResizeEnd?.(this, 0); });   // 0 = default size
  }

  _clampPan() {
    this.pan.x = Math.max(0, Math.min(this.pan.x, this.width - this.baseW));
    this.pan.y = Math.max(0, Math.min(this.pan.y, this.height - this.baseH));
    this.canvas.style.transform = `translate(${-this.pan.x}px, ${-this.pan.y}px)`;
  }

  _wireZoom() {
    const vp = this.viewport;
    vp.addEventListener('wheel', (e) => {
      if (!(e.ctrlKey || document.activeElement === vp || isMaximized(this.root))) return;   // else: page scroll
      e.preventDefault();
      const r = vp.getBoundingClientRect();
      this.zoomBy(e.deltaY < 0 ? 1.25 : 1 / 1.25, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    vp.addEventListener('dblclick', () => this.resetZoom());
    vp.addEventListener('keydown', (e) => {
      if (e.key === '+' || e.key === '=') { e.preventDefault(); this.zoomBy(1.5); }
      else if (e.key === '-') { e.preventDefault(); this.zoomBy(1 / 1.5); }
      else if (e.key === '0') { e.preventDefault(); this.resetZoom(); }
    });
    /** @type {{x: number, y: number, px: number, py: number, moved: boolean} | null} */
    let drag = null;
    this._dragged = false;
    vp.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || this.zoom <= 1) return;
      drag = { x: e.clientX, y: e.clientY, px: this.pan.x, py: this.pan.y, moved: false };
      vp.setPointerCapture(e.pointerId);
    });
    vp.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
      vp.classList.add('panning');
      this.pan = { x: drag.px - dx, y: drag.py - dy };
      this._clampPan();
    });
    const end = () => {
      if (drag && drag.moved) this._dragged = true;    // the click that ends a pan does not pick
      drag = null;
      vp.classList.remove('panning');
    };
    vp.addEventListener('pointerup', end);
    vp.addEventListener('pointercancel', end);
  }

  /** @param {boolean} [force] */
  _resize(force) {
    if (!this.cam) return;
    const [W, H] = this.cam.image_size;
    const full = isMaximized(this.root);
    if (!full) this.viewport.style.width = '';   // measured below: the width of the window must not stay after maximising
    let w = full ? Math.max(100, window.innerWidth - 16) : Math.max(50, this.viewport.clientWidth || this.root.clientWidth || 300);
    let hh = Math.round((w * H) / W);
    if (full) {                                  // fit the screen: limit by height too
      const availH = Math.max(100, window.innerHeight - (this.head.offsetHeight || 20) - 8);
      if (hh > availH) { hh = availH; w = Math.round((hh * W) / H); }
    }
    const dpr = window.devicePixelRatio || 1;
    const rw = Math.round(w * this.zoom), rh = Math.round(hh * this.zoom);
    if (!force && w === this.baseW && rw === this.width && rh === this.height && dpr === this.dpr) return;
    if (this.baseW) this.pan = { x: (this.pan.x * w) / this.baseW, y: (this.pan.y * w) / this.baseW };      // the same part of the picture
    this.baseW = w; this.baseH = hh;
    this.viewport.style.height = hh + 'px';
    this.viewport.style.width = full ? w + 'px' : '';
    this.width = rw; this.height = rh; this.scale = rw / W; this.dpr = dpr;
    this.canvas.width = Math.round(rw * dpr);
    this.canvas.height = Math.round(rh * dpr);
    this.canvas.style.width = rw + 'px';
    this.canvas.style.height = rh + 'px';
    this._clampPan();
    this.zoomLabel.hidden = this.zoom <= 1;
    this.zoomLabel.textContent = `${this.zoom.toFixed(1)}×`;
    this.root.classList.toggle('cam-zoomed', this.zoom > 1);
    this.requestDraw();
  }

  /** @param {MouseEvent} e */
  _click(e) {
    if (this._dragged) { this._dragged = false; return; }
    if (!this.opts.onPick) return;
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    if (this.opts.boxesFirst && this.opts.boxesFirst()) {
      const hit = pickHull(this.boxPicks, x / this.scale, y / this.scale);
      if (hit) { this.opts.onPick(hit); return; }
    }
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
    /** @type {Array<() => void>} */
    const later = [];
    const tags = new Tags(ctx, this.width, this.height);
    ctx.save();
    ctx.scale(s, s);
    for (const g of this.view.boxes ? this.ground : []) {
      ctx.strokeStyle = g.color;
      ctx.lineWidth = (g.width ?? 1.5) / s;
      ctx.setLineDash((g.dash || []).map((x) => x / s));
      ctx.beginPath();
      for (const run of projectPolyline(g.points, this.cam, 2)) {
        ctx.moveTo(run[0][0], run[0][1]);
        for (let i = 1; i < run.length; i++) ctx.lineTo(run[i][0], run[i][1]);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    for (const b of this.view.boxes ? this.boxes : []) {
      const runs = projectBoxEdges(b, this.cam, this.cam === this.native ? 5 : 4);
      if (!runs.length) continue;
      ctx.lineWidth = (b.selected ? 2.5 : b.width ?? 1.2) / s;
      const outline = hull(/** @type {[number, number][]} */ (runs.flat()));
      if (b.fill) {
        ctx.fillStyle = withAlpha(b.fill, b.selected ? 0.22 : 0.1);
        tracePath(ctx, outline);
        ctx.fill();
      }
      ctx.strokeStyle = b.selected && !b.halo ? pal.select : b.color;
      ctx.setLineDash((b.dash || []).map((x) => x / s));
      ctx.beginPath();
      for (const run of runs) {
        ctx.moveTo(run[0][0], run[0][1]);
        for (let i = 1; i < run.length; i++) ctx.lineTo(run[i][0], run[i][1]);
      }
      if (b.selected) {          // the selected box stands out: a wide translucent halo under the solid outline
        ctx.save();
        ctx.setLineDash([]);
        ctx.lineWidth = (b.halo ? 5.5 : 7) / s;
        ctx.strokeStyle = b.halo ? withAlpha(pal.hover, 0.9) : withAlpha(pal.select, 0.35);
        ctx.stroke();
        if (b.halo) { ctx.lineWidth = 3.8 / s; ctx.strokeStyle = 'rgba(0,0,0,0.75)'; ctx.stroke(); }
        ctx.restore();
      }
      ctx.stroke();
      ctx.setLineDash([]);
      boxesDrawn++;
      const c = projectCylindrical(b.center, this.cam);
      if (c.front && b.pick !== undefined) this.boxPicks.push({ u: c.u, v: c.v, pick: b.pick, hull: outline });
      if (b.tag) {
        const tag = b.tag, x = outline.reduce((a, p) => a + p[0], 0) / outline.length, y = Math.min(...outline.map((p) => p[1]));
        if (x > 0 && x < this.cam.image_size[0]) later.push(() => tags.draw(x * s, y * s - 4, tag, b.color));
      }
    }
    ctx.restore();
    later.forEach((f) => f());
    if (this.opts.decorate && this.view.boxes) {
      const cam = this.cam;
      ctx.save();
      this.opts.decorate(ctx, this, (p) => { const q = projectCylindrical(p, cam); return q.front ? [q.u * s, q.v * s] : null; });
      ctx.restore();
    }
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
    if (this.opts.boxesFirst && this.opts.boxesFirst()) return;
    // in-view count: free with the CPU fallback; with the GPU path only once a pick projected the layers
    const known = this.layers.every((L) => L.proj);
    let n = 0;
    for (const L of this.layers) n += L.proj ? L.proj.count : L.xs.length;
    ctx.fillStyle = pal.textDim;
    ctx.font = '10px monospace';
    ctx.fillText(known ? `${n} points projected` : `${n} points (GPU projected)`, 6, this.height - 6);
  }
}
