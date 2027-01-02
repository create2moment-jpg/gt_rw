// @ts-check
/**
 * Multi-series step chart for the Training & Loss tab: numeric x (training step), linear or log y,
 * horizontal reference lines and bands, vertical markers (warmup end, epoch boundaries), a crosshair
 * tooltip listing all series at the nearest step, and a legend whose items toggle series visibility.
 */
import { h, rafCoalesce } from '../../core/util.js';
import { palette } from '../../core/colors.js';
import { extent, linTicks, logTicks, fmtNum, fmtStep, nearestIndex, isNum, colorAt } from './training_logic.js';

/**
 * @typedef {Object} StepSeries
 * @property {string} name
 * @property {Array<number | null>} values
 * @property {string} [color]
 * @property {number[]} [dash]
 * @property {number[]} [x] own x values (default: spec.x)
 */
/**
 * @typedef {Object} StepChartSpec
 * @property {number[]} x
 * @property {StepSeries[]} series
 * @property {boolean} [log]
 * @property {number} [yMin]
 * @property {number} [yMax]
 * @property {Array<{y: number, color?: string, label?: string}>} [refLines]
 * @property {Array<{y0: number, y1: number, color?: string}>} [bands]
 * @property {Array<{x: number, color?: string, label?: string, dash?: number[]}>} [vLines]
 * @property {(v: number) => string} [fmt]
 * @property {string} [empty] message when there is nothing to draw
 */

/**
 * Pure geometry: value -> pixel mappings for a spec and a plot box (exported for tests).
 * @param {StepChartSpec} spec @param {{left: number, top: number, w: number, h: number}} box
 */
export function scales(spec, box) {
  const visible = spec.series;
  const xs = [spec.x, ...visible.map((s) => s.x || [])].flat().filter(isNum);
  const x0 = xs.length ? Math.min(...xs) : 0, x1 = xs.length ? Math.max(...xs) : 1;
  const arrays = visible.map((s) => s.values);
  if (spec.refLines) arrays.push(spec.refLines.map((r) => r.y));
  const ext = extent(arrays, !!spec.log) || (spec.log ? [0.1, 1] : [0, 1]);
  let lo = spec.yMin ?? ext[0], hi = spec.yMax ?? ext[1];
  if (spec.log) {
    lo = Math.max(lo, 1e-12);
    if (hi <= lo) hi = lo * 10;
  } else if (hi <= lo) hi = lo + 1;
  const tf = spec.log ? (/** @type {number} */ v) => Math.log10(v) : (/** @type {number} */ v) => v;
  const tlo = tf(lo), thi = tf(hi);
  const pad = (thi - tlo) * 0.04;
  const a = tlo - pad, b = thi + pad;
  const X = (/** @type {number} */ x) => box.left + (x1 === x0 ? box.w / 2 : ((x - x0) / (x1 - x0)) * box.w);
  const Y = (/** @type {number} */ v) => box.top + box.h - ((tf(v) - a) / (b - a || 1)) * box.h;
  const ticks = spec.log ? logTicks(lo, hi) : linTicks(lo, hi, 4);
  return { X, Y, x0, x1, lo, hi, ticks };
}

/**
 * @param {HTMLElement} parent
 * @param {StepChartSpec} spec
 * @param {{height?: number, title?: string, note?: string}} [o]
 */
export function createStepChart(parent, spec, o = {}) {
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'chart-canvas', role: 'img', 'aria-label': o.title || 'chart' }));
  const tip = h('div', { class: 'canvas-tip tl-tip', hidden: true });
  const legendEl = h('div', { class: 'chart-legend tl-legend' });
  const root = h('div', { class: 'chart', style: `height:${o.height ?? 180}px;position:relative` }, canvas, tip);
  const wrap = h('div', { class: 'chart-wrap tl-chart' },
    o.title ? h('div', { class: 'chart-title' }, o.title, o.note ? h('span', { class: 'tl-note' }, ` ${o.note}`) : null) : null,
    root, legendEl);
  parent.appendChild(wrap);
  const ctx = canvas.getContext('2d');
  /** @type {StepChartSpec} */
  let cur = spec;
  /** @type {Set<string>} */
  const hidden = new Set();
  let W = 0, H = 0;
  /** @type {ReturnType<typeof scales> | null} */
  let sc = null;
  const box = () => ({ left: 46, top: 8, w: Math.max(10, W - 46 - 10), h: Math.max(10, H - 8 - 20) });
  const vis = () => cur.series.filter((s) => !hidden.has(s.name));

  const draw = rafCoalesce(() => {
    if (!ctx) return;
    const r = root.getBoundingClientRect();
    W = Math.max(10, Math.floor(r.width));
    H = Math.max(10, Math.floor(r.height));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const pal = palette();
    const bx = box();
    const series = vis();
    if (!cur.x.length || !series.length) {
      ctx.fillStyle = pal.textDim;
      ctx.font = '11px var(--font-ui, sans-serif)';
      ctx.textAlign = 'center';
      ctx.fillText(cur.empty || 'no data', W / 2, H / 2);
      sc = null;
      return;
    }
    sc = scales({ ...cur, series }, bx);
    const { X, Y, ticks, x0, x1, lo, hi } = sc;
    const fmt = cur.fmt || fmtNum;
    ctx.font = '10px var(--font-mono, monospace)';
    ctx.lineWidth = 1;
    // bands
    for (const b of cur.bands || []) {
      const ya = Y(Math.max(b.y0, cur.log ? lo : -Infinity)), yb = Y(Math.min(b.y1, hi));
      ctx.fillStyle = b.color || 'rgba(62,207,142,0.10)';
      ctx.fillRect(bx.left, Math.min(ya, yb), bx.w, Math.abs(ya - yb));
    }
    // y grid
    ctx.strokeStyle = pal.grid;
    ctx.fillStyle = pal.textDim;
    ctx.textAlign = 'right';
    ctx.beginPath();
    for (const t of ticks) {
      if (t < lo * 0.999 || t > hi * 1.001) continue;
      const y = Math.round(Y(t)) + 0.5;
      ctx.moveTo(bx.left, y);
      ctx.lineTo(bx.left + bx.w, y);
      ctx.fillText(fmt(t), bx.left - 4, y + 3);
    }
    ctx.stroke();
    // x ticks
    ctx.textAlign = 'center';
    for (const t of linTicks(x0, x1, Math.max(2, Math.floor(bx.w / 70)))) {
      if (t < x0 || t > x1) continue;
      ctx.fillText(fmtStep(t), X(t), H - 5);
    }
    // vertical markers
    for (const v of cur.vLines || []) {
      if (!isNum(v.x) || v.x < x0 || v.x > x1) continue;
      ctx.strokeStyle = v.color || pal.gridStrong;
      ctx.setLineDash(v.dash || [3, 3]);
      ctx.beginPath();
      ctx.moveTo(Math.round(X(v.x)) + 0.5, bx.top);
      ctx.lineTo(Math.round(X(v.x)) + 0.5, bx.top + bx.h);
      ctx.stroke();
      ctx.setLineDash([]);
      if (v.label) {
        ctx.fillStyle = v.color || pal.textDim;
        ctx.textAlign = 'left';
        ctx.fillText(v.label, X(v.x) + 3, bx.top + 10);
      }
    }
    // reference lines
    for (const rl of cur.refLines || []) {
      if (!isNum(rl.y) || (cur.log && rl.y <= 0)) continue;
      ctx.strokeStyle = rl.color || pal.warn;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(bx.left, Y(rl.y) + 0.5);
      ctx.lineTo(bx.left + bx.w, Y(rl.y) + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
      if (rl.label) {
        ctx.fillStyle = rl.color || pal.warn;
        ctx.textAlign = 'right';
        ctx.fillText(rl.label, bx.left + bx.w - 2, Y(rl.y) - 3);
      }
    }
    // series
    ctx.save();
    ctx.beginPath();
    ctx.rect(bx.left, bx.top, bx.w, bx.h);
    ctx.clip();
    series.forEach((s, k) => {
      const xs = s.x || cur.x;
      ctx.strokeStyle = s.color || colorAt(k);
      ctx.lineWidth = 1.4;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < s.values.length && i < xs.length; i++) {
        const v = s.values[i];
        if (!isNum(v) || (cur.log && v <= 0)) { pen = false; continue; }
        const px = X(xs[i]), py = Y(v);
        if (!pen) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        pen = true;
      }
      ctx.stroke();
    });
    ctx.restore();
    ctx.setLineDash([]);
  });

  const renderLegend = () => {
    legendEl.textContent = '';
    if (cur.series.length < 2) return;
    cur.series.forEach((s, k) => {
      const off = hidden.has(s.name);
      legendEl.appendChild(h('button', {
        class: `legend-item tl-legend-item ${off ? 'off' : ''}`, title: off ? 'show' : 'hide',
        onclick: () => { if (hidden.has(s.name)) hidden.delete(s.name); else hidden.add(s.name); renderLegend(); draw(); },
      }, h('span', { class: 'legend-swatch', style: `background:${s.dash ? `repeating-linear-gradient(90deg, ${s.color || colorAt(k)} 0 3px, transparent 3px 5px)` : s.color || colorAt(k)}` }), s.name));
    });
  };

  canvas.addEventListener('mousemove', (e) => {
    if (!sc) { tip.hidden = true; return; }
    const r = canvas.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const bx = box();
    if (px < bx.left || px > bx.left + bx.w) { tip.hidden = true; return; }
    const xv = sc.x0 + ((px - bx.left) / bx.w) * (sc.x1 - sc.x0);
    const lines = [];
    for (const s of vis()) {
      const xs = s.x || cur.x;
      const i = nearestIndex(xs, xv);
      if (i < 0) continue;
      const v = s.values[i];
      if (isNum(v)) lines.push({ name: s.name, v, step: xs[i] });
    }
    if (!lines.length) { tip.hidden = true; return; }
    lines.sort((a, b) => b.v - a.v);
    const fmt = cur.fmt || fmtNum;
    tip.textContent = `step ${fmtStep(lines[0].step)}\n` + lines.slice(0, 10).map((l) => `${l.name}: ${fmt(l.v)}`).join('\n')
      + (lines.length > 10 ? `\n… ${lines.length - 10} more` : '');
    tip.hidden = false;
    const left = px + 14 + 200 > W ? px - 210 : px + 14;
    tip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, py - 30)}px)`;
  });
  canvas.addEventListener('mouseleave', () => { tip.hidden = true; });
  const ro = new ResizeObserver(() => draw());
  ro.observe(root);
  renderLegend();
  draw();
  return {
    root: wrap,
    /** @param {StepChartSpec} s */
    update(s) { cur = s; renderLegend(); draw(); },
    destroy() { ro.disconnect(); wrap.remove(); },
  };
}
