// @ts-check
/**
 * Canvas drawing of the reference-point bird's-eye heatmap: ego frame with x forward (screen up) and y left (screen left), as the
 * Detections BEV. Only the occupied cells are drawn (sparse), plus range rings, the metric FOV sector edges and the ego car at the origin.
 * Pure geometry and colours come from refpoints_logic.js; this module only paints and answers hover queries.
 */
import { h } from '../../core/util.js';
import { palette, rampRGB } from '../../core/colors.js';
import { cellTip, intensity, sectorRays } from './refpoints_logic.js';

/** @typedef {import('./refpoints_logic.js').Cell} Cell */
/** @typedef {import('./refpoints_logic.js').View} View */

const RING_STEP_M = 50;
const MARGIN = { l: 34, r: 8, t: 8, b: 16 };

/**
 * @param {number} spanX metres forward @param {number} spanY metres sideways @param {number} maxW @param {number} maxH
 * @returns {{ppm: number, w: number, h: number}} pixels per metre (equal on both axes) and the canvas size
 */
export function canvasSize(spanX, spanY, maxW, maxH) {
  const ppm = Math.max(0.5, Math.min((maxW - MARGIN.l - MARGIN.r) / Math.max(1, spanY), (maxH - MARGIN.t - MARGIN.b) / Math.max(1, spanX)));
  return { ppm, w: Math.round(spanY * ppm + MARGIN.l + MARGIN.r), h: Math.round(spanX * ppm + MARGIN.t + MARGIN.b) };
}

/**
 * One heatmap canvas with a hover tooltip.
 * @param {{cells: Cell[], n: number, bin: number, view: View, vmax: number, mode: 'log' | 'linear', sectors: Record<string, [number, number]>,
 *   title: string, maxW: number, maxH: number, rawCells?: Cell[]}} o
 * @returns {HTMLElement}
 */
export function bevCanvas(o) {
  const spanX = o.view.x1 - o.view.x0, spanY = o.view.y1 - o.view.y0;
  const sz = canvasSize(spanX, spanY, o.maxW, o.maxH);
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'chart-canvas', role: 'img', 'aria-label': `${o.title}: reference points, bird's-eye view`,
    style: `width:${sz.w}px;height:${sz.h}px;display:block` }));
  const tip = h('div', { class: 'canvas-tip', hidden: true });
  const wrap = h('div', { class: 'chart', style: `position:relative;width:${sz.w}px;height:${sz.h}px` }, canvas, tip);
  const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
  canvas.width = Math.round(sz.w * dpr);
  canvas.height = Math.round(sz.h * dpr);
  const ctx = canvas.getContext('2d');
  /** @param {number} x @param {number} y world metres -> canvas px */
  const px = (x, y) => [MARGIN.l + (o.view.y1 - y) * sz.ppm, MARGIN.t + (o.view.x1 - x) * sz.ppm];
  if (ctx) paint(ctx, o, sz, dpr, px);
  canvas.addEventListener('mousemove', (e) => {
    const r = canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const y = o.view.y1 - (sx - MARGIN.l) / sz.ppm, x = o.view.x1 - (sy - MARGIN.t) / sz.ppm;
    if (x < o.view.x0 || x > o.view.x1 || y < o.view.y0 || y > o.view.y1) { tip.hidden = true; return; }
    tip.textContent = cellTip(o.rawCells || o.cells, x, y, o.bin, o.n);
    tip.hidden = false;
    tip.style.transform = `translate(${Math.max(0, sx + 12 + 200 > sz.w ? sx - 212 : sx + 12)}px, ${Math.max(0, sy - 24)}px)`;
  });
  canvas.addEventListener('mouseleave', () => { tip.hidden = true; });
  return wrap;
}

/**
 * @param {CanvasRenderingContext2D} ctx @param {any} o @param {{ppm: number, w: number, h: number}} sz @param {number} dpr
 * @param {(x: number, y: number) => number[]} px
 */
function paint(ctx, o, sz, dpr, px) {
  const pal = palette();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, sz.w, sz.h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(MARGIN.l, MARGIN.t, sz.w - MARGIN.l - MARGIN.r, sz.h - MARGIN.t - MARGIN.b);
  const cs = Math.max(1, o.bin * sz.ppm);
  ctx.save();
  ctx.beginPath();
  ctx.rect(MARGIN.l, MARGIN.t, sz.w - MARGIN.l - MARGIN.r, sz.h - MARGIN.t - MARGIN.b);
  ctx.clip();
  for (const c of o.cells) {
    const t = intensity(c.c, o.vmax, o.mode);
    if (t <= 0) continue;
    const [r, g, b] = rampRGB(0.12 + 0.88 * t);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    const [x, y] = px(c.x + o.bin, c.y + o.bin);               // the cell spans [x, x + bin) forward and [y, y + bin) left: top-left on screen
    ctx.fillRect(x, y, Math.ceil(cs), Math.ceil(cs));
  }
  ctx.strokeStyle = pal.gridStrong;
  ctx.fillStyle = pal.textDim;
  ctx.font = '10px var(--font-mono, monospace)';
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  const rmax = Math.hypot(Math.max(Math.abs(o.view.x0), Math.abs(o.view.x1)), Math.max(Math.abs(o.view.y0), Math.abs(o.view.y1)));
  const [ox, oy] = px(0, 0);
  for (let r = RING_STEP_M; r <= rmax; r += RING_STEP_M) {
    ctx.beginPath();
    ctx.arc(ox, oy, r * sz.ppm, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillText(`${r} m`, ox + 3, oy - r * sz.ppm + 10);
  }
  ctx.strokeStyle = pal.warn;
  for (const ray of sectorRays(o.sectors)) {
    const a = (ray.angle * Math.PI) / 180;
    const [ex, ey] = px(Math.cos(a) * rmax, Math.sin(a) * rmax);
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.fillStyle = pal.text;                                    // the ego car (4.8 x 1.9 m, origin at its reference point)
  const [ex0, ey0] = px(4.8, 0.95);
  ctx.fillRect(ex0, ey0, 1.9 * sz.ppm, 4.8 * sz.ppm);
  ctx.restore();
  ctx.fillStyle = pal.textDim;
  ctx.textAlign = 'right';
  const stepX = niceStep(o.view.x1 - o.view.x0);
  for (let x = Math.ceil(o.view.x0 / stepX) * stepX; x <= o.view.x1; x += stepX) ctx.fillText(String(x), MARGIN.l - 3, px(x, 0)[1] + 3);
  ctx.textAlign = 'center';
  const stepY = niceStep(o.view.y1 - o.view.y0);
  for (let y = Math.ceil(o.view.y0 / stepY) * stepY; y <= o.view.y1; y += stepY) ctx.fillText(String(y), px(0, y)[0], sz.h - 4);
}

/** A round tick step giving about 5 ticks. @param {number} span */
export function niceStep(span) {
  const raw = span / 5;
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-6))));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}
