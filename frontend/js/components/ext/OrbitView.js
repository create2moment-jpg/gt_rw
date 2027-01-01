// @ts-check
/**
 * Simple 3D orbit view of point clouds and 3D boxes: points on the GPU (glPoints.js) when WebGL2 is available, else
 * Canvas 2D perspective projection with depth-tested splats; screen positions for picking are computed on click.
 * Drag: orbit · Shift/right drag: pan · wheel (after a click, or with Ctrl): zoom · double-click: reset.
 */
import { h, rafCoalesce } from '../../core/util.js';
import { keepDrawn } from '../../core/redraw.js';
import { palette, withAlpha } from '../../core/colors.js';
import { boxCorners3d, BOX_EDGES } from '../../core/geometry.js';
import { orbitProjector, nearestScreenPoint } from '../../tabs/ext/player_logic.js';
import { PointSplatter } from './pointSplat.js';
import { GLPoints, orbitGLView } from './glPoints.js';
import { drawEgoOrbit, egoOptions, onEgoOptions } from '../egoModel.js';
import { Tags, hull, pickHull, tracePath } from './boxDraw.js';

/**
 * @typedef {Object} OrbitLayer
 * @property {string} sensor
 * @property {Float32Array} xs @property {Float32Array} ys @property {Float32Array} zs
 * @property {Uint32Array} colors
 * @property {Uint8Array | null} sizes
 * @property {number} size
 * @property {Uint8Array} visible
 */
/**
 * @typedef {Object} OrbitBox
 * @property {ArrayLike<number>} center @property {ArrayLike<number>} size @property {number} yaw
 * @property {string} color @property {boolean} [selected] @property {number[]} [dash] @property {any} [pick]
 * @property {number} [width] line width @property {string} [fill] colour of the body and of the front side (shows the heading)
 * @property {boolean} [halo] selected: keep the own colour and put a light halo around it @property {string} [tag] short text above the box
 */
/** Band on the ground: two edges with the same number of points. @typedef {{left: [number, number][], right: [number, number][], fill: string, edge?: string, dash?: number[]}} OrbitBand */
/** @typedef {{points: number[][], color: string, width?: number, dash?: number[]}} OrbitLine */

const DEFAULT_CAM = { yaw: Math.PI + 0.35, pitch: 0.45, dist: 70, target: /** @type {[number, number, number]} */ ([25, 0, 0]), fov: 50 };

export class OrbitView {
  /**
   * @param {HTMLElement} parent
   * @param {{onPick?: (pick: any) => void, boxesFirst?: () => boolean, decorate?: (ctx: CanvasRenderingContext2D, view: OrbitView, project: (p: number[]) => [number, number] | null) => void}} [opts]  decorate: draws over the boxes; boxesFirst: a click inside a box picks the box, not a point in it
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'orbit-canvas', tabindex: '0', role: 'img', 'aria-label': '3D orbit view of sensor points' }));
    this.hud = h('div', { class: 'bev-hud' }, 'drag: orbit · shift-drag: pan · wheel: zoom (click first) · dbl-click: reset');
    this.root = h('div', { class: 'bev orbit' }, this.canvas, this.hud);
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    this.cam = { ...DEFAULT_CAM, target: /** @type {[number, number, number]} */ ([...DEFAULT_CAM.target]) };
    /** @type {OrbitLayer[]} */
    this.layers = [];
    /** @type {OrbitBox[]} */
    this.boxes = [];
    /** @type {{sensor: string, i: number} | null} */
    this.selected = null;
    /** @type {Map<string, {sx: Float32Array, sy: Float32Array, vis: Uint8Array, dep: Float32Array}>} */
    this.screen = new Map();
    /** @type {OrbitBand[]} */
    this.bands = [];
    /** @type {OrbitLine[]} */
    this.lines = [];
    /** @type {Array<{x: number, y: number, pick: any, hull: [number, number][]}>} */
    this.boxPicks = [];
    this.splat = new PointSplatter();
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.requestDraw = rafCoalesce(() => this.draw());
    this._unEgo = onEgoOptions(() => this.requestDraw());
    this._bind();
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.root);
    this._undraw = keepDrawn(this.canvas, () => this.requestDraw());
    this._resize();
  }

  /** @param {{layers: OrbitLayer[], boxes: OrbitBox[], selected?: {sensor: string, i: number} | null, bands?: OrbitBand[], lines?: OrbitLine[]}} s */
  setScene(s) {
    this.bands = s.bands || [];
    this.lines = s.lines || [];
    this.layers = s.layers;
    this.boxes = s.boxes;
    this.selected = s.selected || null;
    this.screen = new Map();
    this.requestDraw();
  }

  /** @param {number} x @param {number} y @param {number} [z] */
  focus(x, y, z = 0) {
    this.cam.target = [x, y, z];
    this.cam.dist = Math.min(this.cam.dist, 30);
    this.requestDraw();
  }

  reset() {
    this.cam = { ...DEFAULT_CAM, target: /** @type {[number, number, number]} */ ([...DEFAULT_CAM.target]) };
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this._undraw();
    this._unEgo();
    window.removeEventListener('mousemove', this._move);
    window.removeEventListener('mouseup', this._up);
    this.root.remove();
  }

  /** Depth pre-pass of the ego car for the Canvas 2D splat path (the GL path does it in glPoints.js). */
  _occlude(/** @type {any} */ P, /** @type {Float32Array} */ occ, /** @type {number} */ dpr) {
    const n = occ.length / 9;
    if (!this._occTris || this._occTris.length < occ.length) this._occTris = new Float32Array(occ.length);
    const t = this._occTris;
    let m = 0;
    for (let i = 0; i < n; i++) {
      let ok = true;
      for (let k = 0; k < 3; k++) {
        const p = P.project(occ[i * 9 + k * 3], occ[i * 9 + k * 3 + 1], occ[i * 9 + k * 3 + 2]);
        if (!p) { ok = false; break; }
        t[m * 9 + k * 3] = p[0] * dpr; t[m * 9 + k * 3 + 1] = p[1] * dpr; t[m * 9 + k * 3 + 2] = p[2];
      }
      if (!ok) continue;
      // back faces (screen area >= 0; outward faces wind clockwise on the y-down screen, as in egoModel.js) are skipped
      const q = m * 9;
      const area = (t[q + 3] - t[q]) * (t[q + 7] - t[q + 1]) - (t[q + 6] - t[q]) * (t[q + 4] - t[q + 1]);
      if (area < 0) m++;
    }
    this.splat.occlude(t, m);
  }

  _resize() {
    const r = this.root.getBoundingClientRect();
    const w = Math.max(10, Math.floor(r.width)), hh = Math.max(10, Math.floor(r.height));
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && hh === this.height && dpr === this.dpr) return;
    this.width = w; this.height = hh; this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(hh * dpr);
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = hh + 'px';
    this.requestDraw();
  }

  _bind() {
    const c = this.canvas;
    /** @type {{x: number, y: number, cam: any, pan: boolean, moved: boolean} | null} */
    let drag = null;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('mousedown', (e) => {
      drag = { x: e.clientX, y: e.clientY, cam: { ...this.cam, target: [...this.cam.target] }, pan: e.shiftKey || e.button === 2, moved: false };
      c.focus({ preventScroll: true });
      e.preventDefault();
    });
    /** @param {MouseEvent} e */
    this._move = (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 3) return;
      drag.moved = true;
      if (drag.pan) {
        const k = drag.cam.dist / 600;
        const cy = Math.cos(drag.cam.yaw), sy = Math.sin(drag.cam.yaw);
        // screen right = (sy, -cy), screen up (projected on ground) = (-cy, -sy)
        this.cam.target = [drag.cam.target[0] - (dx * sy - dy * -cy) * k, drag.cam.target[1] - (-dx * cy - dy * -sy) * k, drag.cam.target[2]];
      } else {
        this.cam.yaw = drag.cam.yaw - dx * 0.008;
        this.cam.pitch = Math.max(0.03, Math.min(1.5, drag.cam.pitch + dy * 0.006));
      }
      this.requestDraw();
    };
    /** @param {MouseEvent} e */
    this._up = (e) => {
      if (!drag) return;
      const moved = drag.moved;
      drag = null;
      if (moved || e.target !== c) return;
      const r = c.getBoundingClientRect();
      this._click(e.clientX - r.left, e.clientY - r.top);
    };
    window.addEventListener('mousemove', this._move);
    window.addEventListener('mouseup', this._up);
    c.addEventListener('wheel', (e) => {
      if (!(e.ctrlKey || e.metaKey || document.activeElement === c)) return;
      e.preventDefault();
      this.cam.dist = Math.max(3, Math.min(400, this.cam.dist * Math.pow(1.0015, e.deltaY * (e.deltaMode === 1 ? 30 : 1))));
      this.requestDraw();
    }, { passive: false });
    c.addEventListener('dblclick', () => this.reset());
  }

  /** @param {number} x @param {number} y CSS px */
  /** Screen positions (device px) of every layer for the current camera, computed on demand (picking). */
  _screen() {
    if (this.screen.size || !this.layers.length) return this.screen;
    const P = orbitProjector(this.cam, this.width, this.height);
    const dpr = this.dpr;
    for (const L of this.layers) {
      const n = L.xs.length;
      const sx = new Float32Array(n), sy = new Float32Array(n), dep = new Float32Array(n);
      const vis = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        if (!L.visible[i]) continue;
        const p = P.project(L.xs[i], L.ys[i], L.zs[i]);
        if (!p) continue;
        sx[i] = p[0] * dpr; sy[i] = p[1] * dpr; dep[i] = p[2]; vis[i] = 1;
      }
      this.screen.set(L.sensor, { sx, sy, vis, dep });
    }
    return this.screen;
  }

  _click(x, y) {
    if (!this.opts.onPick) return;
    if (this.opts.boxesFirst && this.opts.boxesFirst()) {
      const hit = pickHull(this.boxPicks, x, y);
      if (hit) { this.opts.onPick(hit); return; }
    }
    this._screen();
    const d = this.dpr;
    let best = null;
    let bd = 7;
    for (const [sensor, s] of this.screen) {
      const i = nearestScreenPoint(s.sx, s.sy, s.vis, x * d, y * d, 7 * d);
      if (i >= 0) {
        const dd = Math.hypot(s.sx[i] - x * d, s.sy[i] - y * d) / d;
        if (dd < bd) { bd = dd; best = { type: 'point', sensor, i }; }
      }
    }
    if (!best) {
      let bb = 16;
      for (const p of this.boxPicks) {
        const dd = Math.hypot(p.x - x, p.y - y);
        if (dd < bb) { bb = dd; best = p.pick; }
      }
    }
    this.opts.onPick(best);
  }

  draw() {
    const ctx = this.ctx;
    const pal = palette();
    const W = this.width, H = this.height, dpr = this.dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);
    const P = orbitProjector(this.cam, W, H);
    // ground grid (10 m) around the target
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    const R = 100, step = 10;
    const tx = Math.round(this.cam.target[0] / step) * step, ty = Math.round(this.cam.target[1] / step) * step;
    for (let k = -R; k <= R; k += step) {
      this._seg(ctx, P, [tx + k, ty - R, 0], [tx + k, ty + R, 0]);
      this._seg(ctx, P, [tx - R, ty + k, 0], [tx + R, ty + k, 0]);
    }
    ctx.stroke();
    for (const g of this.bands) this._band(ctx, P, g);
    // ego vehicle (a dot at small sizes); the points and boxes below draw over it
    const ego = drawEgoOrbit(ctx, P, pal, egoOptions());
    const occ = ego ? ego.occ : null;
    // points
    this.screen = new Map();
    const gl = GLPoints.get();
    const glOk = !!gl && gl.render(ctx, W * dpr, H * dpr, this.layers.map((L) => ({
      xs: L.xs, ys: L.ys, zs: L.zs, colors: L.colors, visible: L.visible, sizes: L.sizes, dpr,
      size: Math.max(1, Math.round(L.size * dpr)) })), orbitGLView(this.cam, H, dpr), occ);
    if (!glOk) {
      this.splat.begin(W * dpr, H * dpr);
      if (occ) this._occlude(P, occ, dpr);
      for (const [sensor, sc] of this._screen()) {
        const L = /** @type {OrbitLayer} */ (this.layers.find((x) => x.sensor === sensor));
        this.splat.draw(sc.sx, sc.sy, L.colors, L.sizes, Math.max(1, Math.round(L.size * dpr)), sc.vis, sc.dep);
      }
      this.splat.end(ctx);
    }
    // boxes
    this.boxPicks = [];
    const tags = new Tags(ctx, W, H);
    /** @type {Array<() => void>} */
    const later = [];
    const depth = (/** @type {OrbitBox} */ b) => Math.hypot(b.center[0] - P.eye[0], b.center[1] - P.eye[1]);
    const order = this.boxes.some((b) => b.fill) ? this.boxes.slice().sort((a, b) => depth(b) - depth(a)) : this.boxes;    // filled bodies: far ones first
    for (const b of order) {
      const cs = boxCorners3d(b.center, b.size, b.yaw);
      const ps = cs.map((c) => P.project(c[0], c[1], c[2]));
      const outline = ps.every(Boolean) ? hull(ps.map((p) => /** @type {[number, number]} */ ([/** @type {any} */ (p)[0], /** @type {any} */ (p)[1]]))) : [];
      if (b.fill && outline.length) {
        ctx.fillStyle = withAlpha(b.fill, b.selected ? 0.24 : 0.12);
        tracePath(ctx, outline);
        ctx.fill();
        const front = [0, 3, 7, 4].map((i) => /** @type {[number, number]} */ ([/** @type {any} */ (ps[i])[0], /** @type {any} */ (ps[i])[1]]));
        ctx.fillStyle = withAlpha(b.fill, b.selected ? 0.5 : 0.32);
        tracePath(ctx, front);
        ctx.fill();
      }
      const width = b.width ?? 1.2;
      const edges = () => { ctx.beginPath(); for (const [a, c] of BOX_EDGES) this._seg(ctx, P, cs[a], cs[c]); ctx.stroke(); };
      if (b.selected && b.halo) {
        ctx.strokeStyle = withAlpha(pal.hover, 0.9);
        ctx.lineWidth = width + 3.4;
        edges();
        ctx.strokeStyle = pal.bg;
        ctx.lineWidth = width + 1.6;
        edges();
      }
      ctx.strokeStyle = b.selected && !b.halo ? pal.select : b.color;
      ctx.lineWidth = b.selected ? width + 1 : width;
      ctx.setLineDash(b.dash || []);
      edges();
      ctx.setLineDash([]);
      const pc = P.project(b.center[0], b.center[1], b.center[2]);
      if (pc && b.pick !== undefined) this.boxPicks.push({ x: pc[0], y: pc[1], pick: b.pick, hull: outline });
      if (b.tag && outline.length) {
        const top = Math.min(...outline.map((p) => p[1])), mid = outline.reduce((a, p) => a + p[0], 0) / outline.length, tag = b.tag;
        if (mid > 0 && mid < W && top > -20 && top < H) later.push(() => tags.draw(mid, top - 5, tag, b.color));
      }
    }
    for (const l of this.lines) {
      ctx.strokeStyle = l.color;
      ctx.lineWidth = l.width ?? 1.2;
      ctx.setLineDash(l.dash || []);
      ctx.beginPath();
      for (let i = 0; i + 1 < l.points.length; i++) this._seg(ctx, P, l.points[i], l.points[i + 1]);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    later.forEach((f) => f());
    if (this.opts.decorate) {
      ctx.save();
      this.opts.decorate(ctx, this, (p) => { const q = P.project(p[0], p[1], p[2]); return q ? [q[0], q[1]] : null; });
      ctx.restore();
    }
    // selected point
    if (this.selected) {
      const L = this.layers.find((x) => x.sensor === this.selected?.sensor);
      const i = this.selected.i;
      const p = L && L.visible[i] ? P.project(L.xs[i], L.ys[i], L.zs[i]) : null;
      if (p) {
        ctx.strokeStyle = pal.select;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(p[0], p[1], 7, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    if (this.opts.boxesFirst && this.opts.boxesFirst()) return;
    ctx.fillStyle = withAlpha(pal.textDim, 0.9);
    ctx.font = '10px var(--font-mono, monospace)';
    ctx.fillText(`yaw ${(this.cam.yaw * 180 / Math.PI).toFixed(0)}° pitch ${(this.cam.pitch * 180 / Math.PI).toFixed(0)}° dist ${this.cam.dist.toFixed(0)} m`, 6, H - 6);
  }

  /** A band on the ground, piece by piece (a piece behind the eye is left out). @param {CanvasRenderingContext2D} ctx @param {ReturnType<typeof orbitProjector>} P @param {OrbitBand} g */
  _band(ctx, P, g) {
    const l = g.left.map((p) => P.project(p[0], p[1], 0.02)), r = g.right.map((p) => P.project(p[0], p[1], 0.02));
    ctx.fillStyle = g.fill;
    ctx.beginPath();
    for (let i = 0; i + 1 < l.length; i++) {
      const q = [l[i], l[i + 1], r[i + 1], r[i]];
      if (!q.every(Boolean)) continue;
      q.forEach((p, k) => { const [x, y] = /** @type {number[]} */ (p); if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    }
    ctx.fill();
    if (!g.edge) return;
    ctx.strokeStyle = g.edge;
    ctx.lineWidth = 1.2;
    ctx.setLineDash(g.dash || []);
    ctx.beginPath();
    for (const e of [g.left, g.right]) for (let i = 0; i + 1 < e.length; i++) this._seg(ctx, P, [e[i][0], e[i][1], 0.02], [e[i + 1][0], e[i + 1][1], 0.02]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  /**
   * Clipped segment (both ends in front of the camera).
   * @param {CanvasRenderingContext2D} ctx @param {ReturnType<typeof orbitProjector>} P
   * @param {ArrayLike<number>} a @param {ArrayLike<number>} b
   */
  _seg(ctx, P, a, b) {
    const pa = P.project(a[0], a[1], a[2]);
    const pb = P.project(b[0], b[1], b[2]);
    if (!pa || !pb) return;
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
  }
}
