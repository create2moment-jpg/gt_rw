// @ts-check
/**
 * Camera view: the camera image (or a synthetic azimuth grid when no image was captured) with
 * 3D boxes projected through the cylindrical model of schemas/README.md and 2D sample points.
 * Box edges are sampled because straight 3D lines are curves under a cylindrical projection.
 */
import { h, rafCoalesce } from '../core/util.js';
import { keepDrawn } from '../core/redraw.js';
import { projectBoxEdges, projectCylindrical } from '../core/geometry.js';
import { palette, withAlpha } from '../core/colors.js';

/**
 * @typedef {Object} CamBox
 * @property {ArrayLike<number>} center
 * @property {ArrayLike<number>} size
 * @property {number} yaw
 * @property {string} color
 * @property {number} [width]
 * @property {boolean} [selected]
 * @property {string} [label]
 * @property {number[]} [dash]
 * @property {any} [pick]
 * @property {string} [fill]   light tint of the body (SensorCamera)
 * @property {boolean} [halo]  selected: keep the own colour and put a light halo around it (SensorCamera)
 * @property {string} [tag]    short text above the box (SensorCamera)
 */
/**
 * @typedef {Object} CamPoint
 * @property {number} u
 * @property {number} v
 * @property {string} color
 * @property {number} [r]
 * @property {boolean} [valid]
 * @property {string} [label]
 * @property {boolean} [selected]
 */

/**
 * 2D image-space rectangle (e.g. an aux camera head's box2d), image pixels [u0, v0, u1, v1].
 * @typedef {Object} CamRect
 * @property {ArrayLike<number>} box
 * @property {string} color
 * @property {string} [label]
 * @property {number[]} [dash]
 */

/** @type {Map<string, HTMLImageElement>} */
const imageCache = new Map();

export class CameraView {
  /**
   * @param {HTMLElement} parent
   * @param {{onPick?: (pick: any) => void, onClickTitle?: () => void, compact?: boolean}} [opts]
   */
  constructor(parent, opts = {}) {
    this.opts = opts;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'cam-canvas' }));
    this.title = h('div', { class: 'cam-title' });
    this.root = h('div', { class: `cam ${opts.compact ? 'cam-compact' : ''}` }, this.title, this.canvas);
    parent.appendChild(this.root);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D not available');
    this.ctx = ctx;
    /** @type {any} */
    this.cam = null;
    /** @type {HTMLImageElement | null} */
    this.img = null;
    /** @type {CamBox[]} */
    this.boxes = [];
    /** @type {CamPoint[]} */
    this.points = [];
    /** @type {CamRect[]} */
    this.rects = [];
    /** @type {Array<{u: number, v: number, pick: any}>} */
    this.pickables = [];
    /** @type {((ctx: CanvasRenderingContext2D, imgW: number, imgH: number) => void) | null} */
    this.underlay = null;
    this.scale = 1;
    this.width = 0;
    this.height = 0;
    this.requestDraw = rafCoalesce(() => this.draw());
    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(this.root);
    this._undraw = keepDrawn(this.canvas, () => this.requestDraw());
    this.canvas.addEventListener('click', (e) => this._click(e));
    if (opts.onClickTitle) {
      this.title.classList.add('clickable');
      this.title.addEventListener('click', () => opts.onClickTitle && opts.onClickTitle());
    }
  }

  /**
   * @param {any} cam frame camera JSON {id, image, image_size, intrinsics, R, t}
   * @param {string | null} imageUrl
   * @param {string} [subtitle]
   */
  setCamera(cam, imageUrl, subtitle) {
    this.cam = cam;
    this.title.textContent = cam ? `${cam.id}${subtitle ? ' · ' + subtitle : ''}` : 'no camera';
    this.img = null;
    if (imageUrl) {
      let img = imageCache.get(imageUrl);
      if (!img) {
        img = new Image();
        img.decoding = 'async';
        img.src = imageUrl;
        imageCache.set(imageUrl, img);
        if (imageCache.size > 60) {
          const first = imageCache.keys().next().value;
          if (first !== undefined) imageCache.delete(first);
        }
      }
      this.img = img;
      if (!img.complete) {
        img.addEventListener('load', () => this.requestDraw(), { once: true });
        img.addEventListener('error', () => { this.img = null; this.requestDraw(); }, { once: true });
      }
    }
    this._resize();
    this.requestDraw();
  }

  /** @param {CamBox[]} boxes */
  setBoxes(boxes) {
    this.boxes = boxes;
    this.requestDraw();
  }

  /** @param {CamPoint[]} points */
  setPoints(points) {
    this.points = points;
    this.requestDraw();
  }

  /**
   * Drawn over the image (or placeholder) and under the boxes; `fn(ctx2d, imgW, imgH)` draws in image-pixel space and
   * is clipped to the image. Pass null to remove.
   * @param {((ctx: CanvasRenderingContext2D, imgW: number, imgH: number) => void) | null} fn
   */
  setUnderlay(fn) {
    this.underlay = fn || null;
    this.requestDraw();
  }

  /** 2D overlay rectangles (aux heads). @param {CamRect[]} rects */
  setRects(rects) {
    this.rects = rects;
    this.requestDraw();
  }

  destroy() {
    this.ro.disconnect();
    this._undraw();
    this.root.remove();
  }

  _resize() {
    if (!this.cam) return;
    const [W, H] = this.cam.image_size;
    const avail = this.root.clientWidth || 300;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(50, avail);
    const hh = Math.round((w * H) / W);
    if (w === this.width && hh === this.height) return;
    this.width = w;
    this.height = hh;
    this.scale = w / W;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(hh * dpr);
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = hh + 'px';
    this.dpr = dpr;
    this.requestDraw();
  }

  /** @param {MouseEvent} e */
  _click(e) {
    if (!this.opts.onPick) return;
    const r = this.canvas.getBoundingClientRect();
    const u = (e.clientX - r.left) / this.scale;
    const v = (e.clientY - r.top) / this.scale;
    let best = null;
    let bd = 18 / this.scale;
    for (const p of this.pickables) {
      const d = Math.hypot(p.u - u, p.v - v);
      if (d < bd) { bd = d; best = p.pick; }
    }
    this.opts.onPick(best);
  }

  draw() {
    const ctx = this.ctx;
    const pal = palette();
    if (!this.cam || !this.width) return;
    const dpr = this.dpr || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, this.width, this.height);
    const s = this.scale;
    if (this.img && this.img.complete && this.img.naturalWidth) {
      ctx.drawImage(this.img, 0, 0, this.width, this.height);
    } else {
      this._drawPlaceholder(ctx, pal);
    }
    this.pickables = [];
    ctx.save();
    ctx.scale(s, s);
    if (this.underlay) {
      const [iw, ih] = this.cam.image_size;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, iw, ih);
      ctx.clip();
      this.underlay(ctx, iw, ih);
      ctx.restore();
    }
    for (const b of this.boxes) {
      const runs = projectBoxEdges(b, this.cam, 5);
      if (!runs.length) continue;
      ctx.lineWidth = ((b.selected ? 2.5 : b.width ?? 1.2)) / s;
      ctx.strokeStyle = b.selected ? pal.select : b.color;
      ctx.setLineDash((b.dash || []).map((x) => x / s));
      ctx.beginPath();
      for (const run of runs) {
        ctx.moveTo(run[0][0], run[0][1]);
        for (let i = 1; i < run.length; i++) ctx.lineTo(run[i][0], run[i][1]);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      const c = projectCylindrical(b.center, this.cam);
      if (c.front && b.pick !== undefined) this.pickables.push({ u: c.u, v: c.v, pick: b.pick });
      if (b.label && c.front) {
        ctx.fillStyle = b.selected ? pal.select : b.color;
        ctx.font = `${10 / s}px monospace`;
        ctx.fillText(b.label, c.u + 4 / s, c.v - 4 / s);
      }
    }
    for (const rc of this.rects) {
      const [u0, v0, u1, v1] = Array.from(rc.box);
      ctx.lineWidth = 1.2 / s;
      ctx.strokeStyle = rc.color;
      ctx.setLineDash((rc.dash || []).map((x) => x / s));
      ctx.strokeRect(u0, v0, u1 - u0, v1 - v0);
      ctx.setLineDash([]);
      if (rc.label) {
        ctx.fillStyle = rc.color;
        ctx.font = `${9 / s}px monospace`;
        ctx.fillText(rc.label, u0 + 2 / s, v0 - 3 / s);
      }
    }
    for (const p of this.points) {
      const r = (p.r ?? 4) / s;
      ctx.beginPath();
      ctx.arc(p.u, p.v, r, 0, Math.PI * 2);
      if (p.valid === false) {
        ctx.lineWidth = 1.5 / s;
        ctx.strokeStyle = withAlpha(p.color, 0.6);
        ctx.setLineDash([2 / s, 2 / s]);
        ctx.stroke();
        ctx.setLineDash([]);
      } else {
        ctx.fillStyle = p.color;
        ctx.fill();
        ctx.lineWidth = 1 / s;
        ctx.strokeStyle = pal.bg;
        ctx.stroke();
      }
      if (p.selected) {
        ctx.beginPath();
        ctx.arc(p.u, p.v, r + 3 / s, 0, Math.PI * 2);
        ctx.lineWidth = 2 / s;
        ctx.strokeStyle = pal.select;
        ctx.stroke();
      }
      if (p.label) {
        ctx.fillStyle = p.color;
        ctx.font = `${10 / s}px monospace`;
        ctx.fillText(p.label, p.u + r + 2 / s, p.v + 3 / s);
      }
    }
    ctx.restore();
  }

  /** Synthetic azimuth / elevation grid derived from the same intrinsics. */
  /** @param {CanvasRenderingContext2D} ctx @param {import('../core/colors.js').Palette} pal */
  _drawPlaceholder(ctx, pal) {
    const { fu, fv, u0, v0 } = this.cam.intrinsics;
    const s = this.scale;
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = pal.textDim;
    ctx.font = '9px monospace';
    ctx.beginPath();
    for (let deg = -180; deg <= 180; deg += 15) {
      const u = (u0 + fu * (deg * Math.PI / 180)) * s;
      if (u < 0 || u > this.width) continue;
      ctx.moveTo(u + 0.5, 0);
      ctx.lineTo(u + 0.5, this.height);
    }
    for (const t of [-0.4, -0.2, 0, 0.2, 0.4]) {
      const v = (v0 + fv * t) * s;
      ctx.moveTo(0, v + 0.5);
      ctx.lineTo(this.width, v + 0.5);
    }
    ctx.stroke();
    for (let deg = -180; deg <= 180; deg += 30) {
      const u = (u0 + fu * (deg * Math.PI / 180)) * s;
      if (u < 0 || u > this.width) continue;
      ctx.fillText(`${deg}°`, u + 2, this.height - 4);
    }
    ctx.strokeStyle = pal.gridStrong;
    ctx.beginPath();
    ctx.moveTo(0, v0 * s + 0.5);
    ctx.lineTo(this.width, v0 * s + 0.5);
    ctx.stroke();
    ctx.fillText('no image captured: azimuth grid', 6, 12);
  }
}
