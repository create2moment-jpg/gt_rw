// @ts-check
/**
 * Small drawing helpers shared by the BEV, the 3D and the camera view for boxes that carry a meaning (colour, line style, tag):
 * the outline of a projected box, picking inside it, and short text tags that do not cover each other.
 */
import { palette, withAlpha } from '../../core/colors.js';

/** @typedef {[number, number]} P2 */

/** Convex outline of a few points (monotone chain), counter-clockwise. @param {P2[]} pts @returns {P2[]} */
export function hull(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (/** @type {P2} */ o, /** @type {P2} */ a, /** @type {P2} */ b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (/** @type {P2[]} */ list) => {
    /** @type {P2[]} */
    const out = [];
    for (const q of list) {
      while (out.length > 1 && cross(out[out.length - 2], out[out.length - 1], q) <= 0) out.pop();
      out.push(q);
    }
    out.pop();
    return out;
  };
  return [...half(p), ...half(p.reverse())];
}

/** Area of a convex outline (px²). @param {P2[]} h */
export function area(h) {
  let s = 0;
  for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i + 1) % h.length]; s += a[0] * b[1] - a[1] * b[0]; }
  return Math.abs(s) / 2;
}

/** @param {P2[]} h convex outline @param {number} x @param {number} y @param {number} [pad] px outside that still count */
export function inHull(h, x, y, pad = 3) {
  if (h.length < 3) return false;
  let sign = 0;
  for (let i = 0; i < h.length; i++) {
    const a = h[i], b = h[(i + 1) % h.length];
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const d = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / l;
    if (Math.abs(d) <= pad) continue;
    if (sign && Math.sign(d) !== sign) return false;
    sign = Math.sign(d);
  }
  const xs = h.map((p) => p[0]), ys = h.map((p) => p[1]);
  return x >= Math.min(...xs) - pad && x <= Math.max(...xs) + pad && y >= Math.min(...ys) - pad && y <= Math.max(...ys) + pad;
}

/** The smallest outline under the mouse, so that a box inside another one can be picked. @param {{hull: P2[], pick: any}[]} list @param {number} x @param {number} y */
export function pickHull(list, x, y) {
  let best = null, size = Infinity;
  for (const e of list) {
    if (!inHull(e.hull, x, y)) continue;
    const s = area(e.hull);
    if (s < size) { size = s; best = e.pick; }
  }
  return best;
}

/** @param {CanvasRenderingContext2D} ctx @param {P2[]} h */
export function tracePath(ctx, h) {
  ctx.beginPath();
  h.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
}

/**
 * Text tags on one canvas: a dark rounded plate with a coloured dot. A tag moves up, then down, until it covers no other tag, and
 * stays inside the canvas. Create one per draw.
 */
export class Tags {
  /** @param {CanvasRenderingContext2D} ctx @param {number} W @param {number} H */
  constructor(ctx, W, H) {
    this.ctx = ctx;
    this.W = W;
    this.H = H;
    /** @type {{x: number, y: number, w: number, h: number}[]} */
    this.used = [];
  }

  /** @param {number} x centre @param {number} y lower edge of the tag (px) @param {string} text @param {string} color */
  draw(x, y, text, color) {
    const { ctx, W, H } = this;
    const pal = palette();
    ctx.save();
    ctx.setLineDash([]);
    ctx.font = '600 11px system-ui, "Segoe UI", sans-serif';
    const w = Math.ceil(ctx.measureText(text).width) + 22, h = 18;
    const px = Math.max(2, Math.min(W - w - 2, Math.round(x - w / 2)));
    const base = Math.max(2, Math.min(H - h - 2, Math.round(y - h)));
    const free = (/** @type {number} */ yy) => yy >= 2 && yy + h <= H - 2 && !this.used.some((u) => px < u.x + u.w + 3 && px + w + 3 > u.x && yy < u.y + u.h + 2 && yy + h + 2 > u.y);
    const tries = [0, -1, 1, -2, 2, -3, 3, -4, 4].map((k) => base + k * (h + 3));
    const py = tries.find(free) ?? base;
    this.used.push({ x: px, y: py, w, h });
    ctx.fillStyle = withAlpha(pal.bg, 0.86);
    ctx.strokeStyle = withAlpha(color, 0.75);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(px + 0.5, py + 0.5, w - 1, h - 1, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px + 9, py + h / 2, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = pal.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, px + 16, py + h / 2 + 0.5);
    ctx.restore();
  }
}
