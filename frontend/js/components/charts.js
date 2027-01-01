// @ts-check
/**
 * Small canvas charts: bars (grouped/stacked, vertical/horizontal), lines, heatmap, histogram.
 * `createChart(parent, kind, spec)` returns a handle that redraws on resize and shows tooltips
 * from hit regions returned by the draw functions. `histogram()` is pure and unit-tested.
 */
import { h, rafCoalesce } from '../core/util.js';
import { keepDrawn } from '../core/redraw.js';
import { palette } from '../core/colors.js';

/** @typedef {{x: number, y: number, w: number, h: number, text: string}} Hit */
/**
 * @typedef {Object} Series
 * @property {string} name
 * @property {ArrayLike<number | null>} values
 * @property {string} [color]
 * @property {number[]} [dash]
 */
/**
 * @typedef {Object} BarSpec
 * @property {string[]} labels
 * @property {Series[]} series
 * @property {boolean} [stacked]
 * @property {boolean} [horizontal]
 * @property {number} [ticks]  y grid lines above zero (default 4); fewer for a chart only a few lines high
 * @property {number} [yMax]
 * @property {(v: number) => string} [fmt]
 * @property {string} [yLabel]
 * @property {number} [highlight] index of a highlighted category
 */
/**
 * @typedef {Object} LineSpec
 * @property {string[]} [xLabels]
 * @property {Series[]} series
 * @property {number} [yMin]
 * @property {number} [yMax]
 * @property {(v: number) => string} [fmt]
 * @property {number | null} [refLine] horizontal reference line (e.g. threshold)
 * @property {number} [highlightX]
 * @property {boolean} [points]
 * @property {Series[]} [right] series on a right axis
 * @property {(v: number) => string} [fmtRight]
 * @property {boolean} [slots]  points at the centres of as many equal slots as a bar chart of the same width uses, so the two line up
 */
/**
 * @typedef {Object} HeatSpec
 * @property {number} rows
 * @property {number} cols
 * @property {ArrayLike<number>} values row-major
 * @property {(t: number, v: number) => string} color t normalised 0..1
 * @property {number} [vmin]
 * @property {number} [vmax]
 * @property {string[]} [rowLabels]
 * @property {string[]} [colLabels]
 * @property {(r: number, c: number, v: number) => string} [tip]
 * @property {boolean} [showValues]
 * @property {(v: number) => string} [fmt]
 */

/**
 * Pure histogram.
 * @param {ArrayLike<number>} values
 * @param {{bins?: number, min?: number, max?: number}} [o]
 * @returns {{edges: number[], counts: number[]}}
 */
export function histogram(values, o = {}) {
  const bins = Math.max(1, o.bins ?? 20);
  let min = o.min;
  let max = o.max;
  if (min === undefined || max === undefined) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    if (lo === hi) { hi = lo + 1; }
    min = min ?? lo;
    max = max ?? hi;
  }
  const counts = new Array(bins).fill(0);
  const w = (max - min) / bins;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v) || v < min || v > max) continue;
    const b = Math.min(bins - 1, Math.floor((v - min) / w));
    counts[b]++;
  }
  const edges = Array.from({ length: bins + 1 }, (_, i) => min + i * w);
  return { edges, counts };
}

/** @param {number} v */
const defFmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

/** Nice axis max. @param {number} v */
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/**
 * @param {CanvasRenderingContext2D} ctx @param {number} W @param {number} H @param {BarSpec} spec
 * @returns {Hit[]}
 */
export function drawBars(ctx, W, H, spec) {
  const pal = palette();
  /** @type {Hit[]} */
  const hits = [];
  const fmt = spec.fmt || defFmt;
  const n = spec.labels.length;
  const S = spec.series.length;
  if (!n || !S) return hits;
  let maxV = 0;
  for (let i = 0; i < n; i++) {
    let st = 0;
    for (const s of spec.series) {
      const v = Number(s.values[i] ?? 0) || 0;
      if (spec.stacked) st += v;
      else maxV = Math.max(maxV, v);
    }
    if (spec.stacked) maxV = Math.max(maxV, st);
  }
  const yMax = spec.yMax ?? niceMax(maxV);
  ctx.font = '10px var(--font-mono, monospace)';
  if (spec.horizontal) {
    const labelW = Math.min(110, Math.max(...spec.labels.map((l) => ctx.measureText(l).width)) + 8);
    const plotW = W - labelW - 40;
    const rowH = (H - 4) / n;
    const barH = Math.max(2, Math.min(18, rowH * 0.75));
    for (let i = 0; i < n; i++) {
      const y = 2 + i * rowH;
      ctx.fillStyle = spec.highlight === i ? pal.select : pal.textDim;
      ctx.textAlign = 'right';
      ctx.fillText(spec.labels[i], labelW - 4, y + rowH / 2 + 3);
      let x = labelW;
      const subH = spec.stacked ? barH : barH / S;
      spec.series.forEach((s, k) => {
        const v = Number(s.values[i] ?? 0) || 0;
        const w = (v / yMax) * plotW;
        const by = spec.stacked ? y + (rowH - barH) / 2 : y + (rowH - barH) / 2 + k * subH;
        ctx.fillStyle = s.color || pal.sensors[k % pal.sensors.length];
        ctx.fillRect(x, by, Math.max(0, w), subH - (spec.stacked ? 0 : 1));
        hits.push({ x, y: by, w: Math.max(3, w), h: subH, text: `${spec.labels[i]} · ${s.name}: ${fmt(v)}` });
        if (spec.stacked) x += w;
        else {
          ctx.fillStyle = pal.textDim;
          ctx.textAlign = 'left';
          if (S === 1) ctx.fillText(fmt(v), labelW + w + 4, by + subH / 2 + 3);
        }
      });
      if (spec.stacked) {
        ctx.fillStyle = pal.textDim;
        ctx.textAlign = 'left';
        let tot = 0;
        for (const s of spec.series) tot += Number(s.values[i] ?? 0) || 0;
        ctx.fillText(fmt(tot), x + 4, y + rowH / 2 + 3);
      }
    }
    return hits;
  }
  const left = 34, bottom = 18, top = 6;
  const plotW = W - left - 6;
  const plotH = H - bottom - top;
  // y grid
  ctx.strokeStyle = pal.grid;
  ctx.fillStyle = pal.textDim;
  ctx.textAlign = 'right';
  ctx.lineWidth = 1;
  ctx.beginPath();
  const ticks = spec.ticks || 4;
  for (let k = 0; k <= ticks; k++) {
    const v = (yMax * k) / ticks;
    const y = Math.round(top + plotH - (v / yMax) * plotH) + 0.5;
    ctx.moveTo(left, y);
    ctx.lineTo(W - 4, y);
    ctx.fillText(fmt(v), left - 4, y + 3);
  }
  ctx.stroke();
  const groupW = plotW / n;
  const barW = spec.stacked ? Math.max(1, groupW * 0.7) : Math.max(1, (groupW * 0.8) / S);
  const showEvery = Math.ceil(n / Math.max(1, Math.floor(plotW / 40)));
  for (let i = 0; i < n; i++) {
    const gx = left + i * groupW + (groupW - (spec.stacked ? barW : barW * S)) / 2;
    let base = 0;
    spec.series.forEach((s, k) => {
      const v = Number(s.values[i] ?? 0) || 0;
      const bh = (v / yMax) * plotH;
      const x = spec.stacked ? gx : gx + k * barW;
      const y = top + plotH - bh - (spec.stacked ? (base / yMax) * plotH : 0);
      ctx.fillStyle = s.color || pal.sensors[k % pal.sensors.length];
      ctx.globalAlpha = spec.highlight !== undefined && spec.highlight !== i ? 0.55 : 1;
      ctx.fillRect(x, y, Math.max(1, barW - (spec.stacked ? 0 : 1)), Math.max(0, bh));
      ctx.globalAlpha = 1;
      hits.push({ x, y: Math.min(y, top + plotH - 4), w: barW, h: Math.max(4, bh), text: `${spec.labels[i]} · ${s.name}: ${fmt(v)}` });
      if (spec.stacked) base += v;
    });
    if (i % showEvery === 0) {
      ctx.fillStyle = spec.highlight === i ? pal.select : pal.textDim;
      ctx.textAlign = 'center';
      ctx.fillText(spec.labels[i], left + i * groupW + groupW / 2, H - 5);
    }
  }
  return hits;
}

/**
 * @param {CanvasRenderingContext2D} ctx @param {number} W @param {number} H @param {LineSpec} spec
 * @returns {Hit[]}
 */
export function drawLines(ctx, W, H, spec) {
  const pal = palette();
  /** @type {Hit[]} */
  const hits = [];
  const fmt = spec.fmt || defFmt;
  const all = spec.series;
  const n = Math.max(0, ...all.map((s) => s.values.length), ...(spec.right || []).map((s) => s.values.length));
  if (!n) return hits;
  let lo = Infinity, hi = -Infinity;
  for (const s of all) for (let i = 0; i < s.values.length; i++) {
    const v = s.values[i];
    if (v === null || v === undefined || !Number.isFinite(v)) continue;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (spec.refLine !== null && spec.refLine !== undefined) { lo = Math.min(lo, spec.refLine); hi = Math.max(hi, spec.refLine); }
  const yMin = spec.yMin ?? (Number.isFinite(lo) ? Math.min(0, lo) : 0);
  const yMax = spec.yMax ?? (Number.isFinite(hi) ? niceMax(hi) : 1);
  const left = 34, bottom = 18, top = 8;
  const right = spec.right && spec.right.length ? 34 : spec.slots ? 6 : 8;
  const plotW = W - left - right;
  const plotH = H - top - bottom;
  const X = (/** @type {number} */ i) => left + (spec.slots ? ((i + 0.5) / n) * plotW : n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const Y = (/** @type {number} */ v) => top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;
  ctx.font = '10px var(--font-mono, monospace)';
  ctx.strokeStyle = pal.grid;
  ctx.fillStyle = pal.textDim;
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.beginPath();
  for (let k = 0; k <= 4; k++) {
    const v = yMin + ((yMax - yMin) * k) / 4;
    const y = Math.round(Y(v)) + 0.5;
    ctx.moveTo(left, y);
    ctx.lineTo(W - right, y);
    ctx.fillText(fmt(v), left - 4, y + 3);
  }
  ctx.stroke();
  ctx.textAlign = 'center';
  const every = Math.ceil(n / Math.max(1, Math.floor(plotW / 36)));
  for (let i = 0; i < n; i += every) ctx.fillText(spec.xLabels ? spec.xLabels[i] ?? String(i) : String(i), X(i), H - 5);
  if (spec.highlightX !== undefined) {
    ctx.strokeStyle = pal.select;
    ctx.beginPath();
    ctx.moveTo(X(spec.highlightX) + 0.5, top);
    ctx.lineTo(X(spec.highlightX) + 0.5, top + plotH);
    ctx.stroke();
  }
  if (spec.refLine !== null && spec.refLine !== undefined) {
    ctx.strokeStyle = pal.warn;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(left, Y(spec.refLine) + 0.5);
    ctx.lineTo(W - right, Y(spec.refLine) + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  /** @param {Series} s @param {number} k @param {(v: number) => number} Yf @param {(v: number) => string} f */
  const drawSeries = (s, k, Yf, f) => {
    const color = s.color || pal.sensors[k % pal.sensors.length];
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.6;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < s.values.length; i++) {
      const v = s.values[i];
      if (v === null || v === undefined || !Number.isFinite(v)) { pen = false; continue; }
      if (!pen) ctx.moveTo(X(i), Yf(v));
      else ctx.lineTo(X(i), Yf(v));
      pen = true;
    }
    ctx.stroke();
    ctx.setLineDash([]);
    for (let i = 0; i < s.values.length; i++) {
      const v = s.values[i];
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      if (spec.points !== false && n <= 40) {
        ctx.beginPath();
        ctx.arc(X(i), Yf(v), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      hits.push({ x: X(i) - 5, y: Yf(v) - 5, w: 10, h: 10, text: `${s.name} @ ${spec.xLabels ? spec.xLabels[i] : i}: ${f(v)}` });
    }
  };
  all.forEach((s, k) => drawSeries(s, k, Y, fmt));
  if (spec.right && spec.right.length) {
    let rhi = -Infinity;
    for (const s of spec.right) for (let i = 0; i < s.values.length; i++) {
      const v = s.values[i];
      if (v !== null && v !== undefined && Number.isFinite(v)) rhi = Math.max(rhi, v);
    }
    const rMax = niceMax(Number.isFinite(rhi) ? rhi : 1);
    const Yr = (/** @type {number} */ v) => top + plotH - (v / rMax) * plotH;
    const fr = spec.fmtRight || defFmt;
    ctx.fillStyle = pal.textDim;
    ctx.textAlign = 'left';
    for (let k = 0; k <= 4; k++) ctx.fillText(fr((rMax * k) / 4), W - right + 4, Yr((rMax * k) / 4) + 3);
    spec.right.forEach((s, k) => drawSeries(s, k + all.length, Yr, fr));
  }
  return hits;
}

/**
 * @param {CanvasRenderingContext2D} ctx @param {number} W @param {number} H @param {HeatSpec} spec
 * @returns {Hit[]}
 */
export function drawHeat(ctx, W, H, spec) {
  const pal = palette();
  /** @type {Hit[]} */
  const hits = [];
  const { rows, cols, values } = spec;
  if (!rows || !cols) return hits;
  let vmin = spec.vmin, vmax = spec.vmax;
  if (vmin === undefined || vmax === undefined) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < values.length; i++) {
      if (!Number.isFinite(values[i])) continue;
      lo = Math.min(lo, values[i]);
      hi = Math.max(hi, values[i]);
    }
    vmin = vmin ?? (Number.isFinite(lo) ? lo : 0);
    vmax = vmax ?? (Number.isFinite(hi) ? hi : 1);
  }
  ctx.font = '10px var(--font-mono, monospace)';
  const left = spec.rowLabels ? Math.min(90, Math.max(...spec.rowLabels.map((l) => ctx.measureText(l).width)) + 8) : 2;
  const bottom = spec.colLabels ? 16 : 2;
  const cw = (W - left - 2) / cols;
  const ch = (H - bottom - 2) / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = values[r * cols + c];
      const t = (v - vmin) / (vmax - vmin || 1);
      ctx.fillStyle = Number.isFinite(v) ? spec.color(t, v) : pal.grid;
      const x = left + c * cw;
      const y = 2 + r * ch;
      ctx.fillRect(x, y, Math.ceil(cw), Math.ceil(ch));
      if (spec.showValues && cw > 28 && ch > 12 && Number.isFinite(v)) {
        ctx.fillStyle = t > 0.6 ? '#111' : '#eee';
        ctx.textAlign = 'center';
        ctx.fillText((spec.fmt || defFmt)(v), x + cw / 2, y + ch / 2 + 3);
      }
      hits.push({ x, y, w: cw, h: ch, text: spec.tip ? spec.tip(r, c, v) : `${spec.rowLabels ? spec.rowLabels[r] : r} · ${spec.colLabels ? spec.colLabels[c] : c}: ${(spec.fmt || defFmt)(v)}` });
    }
  }
  ctx.fillStyle = pal.textDim;
  if (spec.rowLabels) {
    ctx.textAlign = 'right';
    for (let r = 0; r < rows; r++) ctx.fillText(spec.rowLabels[r], left - 4, 2 + r * ch + ch / 2 + 3);
  }
  if (spec.colLabels) {
    ctx.textAlign = 'center';
    const every = Math.ceil(cols / Math.max(1, Math.floor((W - left) / 40)));
    for (let c = 0; c < cols; c += every) ctx.fillText(spec.colLabels[c], left + c * cw + cw / 2, H - 4);
  }
  return hits;
}

const DRAW = { bar: drawBars, line: drawLines, heat: drawHeat };

/**
 * @typedef {Object} ChartHandle
 * @property {(spec: any) => void} update
 * @property {() => void} destroy
 * @property {HTMLElement} root
 */

/**
 * @param {HTMLElement} parent
 * @param {'bar' | 'line' | 'heat'} kind
 * @param {BarSpec | LineSpec | HeatSpec} spec
 * @param {{height?: number, title?: string, legend?: boolean}} [o]
 * @returns {ChartHandle}
 */
export function createChart(parent, kind, spec, o = {}) {
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'chart-canvas', role: 'img', 'aria-label': o.title || `${kind} chart` }));
  const tip = h('div', { class: 'canvas-tip', hidden: true });
  const legendEl = h('div', { class: 'chart-legend' });
  const root = h('div', { class: 'chart', style: `height:${o.height ?? 140}px` }, canvas, tip);
  const wrap = h('div', { class: 'chart-wrap' }, o.title ? h('div', { class: 'chart-title' }, o.title) : null, root, legendEl);
  parent.appendChild(wrap);
  const ctx = canvas.getContext('2d');
  /** @type {any} */
  let cur = spec;
  /** @type {Hit[]} */
  let hits = [];
  let W = 0, H = 0;
  let destroyed = false;
  const draw = rafCoalesce(() => {
    if (!ctx || destroyed) return;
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
    hits = DRAW[kind](ctx, W, H, cur);
  });
  const renderLegend = () => {
    legendEl.textContent = '';
    if (o.legend === false || kind === 'heat') return;
    const series = [...(cur.series || []), ...(cur.right || [])];
    if (series.length < 2) return;
    const pal = palette();
    series.forEach((s, k) => {
      legendEl.appendChild(h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: `background:${s.color || pal.sensors[k % pal.sensors.length]}` }), s.name));
    });
  };
  let seenConnected = false;
  const ro = new ResizeObserver(() => {
    if (destroyed) return;
    // Safety net: a chart whose root was removed from the document (and never destroyed) stops observing.
    if (root.isConnected) seenConnected = true;
    else if (seenConnected) { destroy(); return; }
    draw();
  });
  ro.observe(root);
  const undraw = keepDrawn(canvas, draw);
  const onMove = (/** @type {MouseEvent} */ e) => {
    const r = canvas.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    const hit = hits.find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    if (hit) {
      tip.textContent = hit.text;
      tip.hidden = false;
      const left = x + 12 + 180 > W ? x - 190 : x + 12;
      tip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, y - 24)}px)`;
    } else tip.hidden = true;
  };
  const onLeave = () => { tip.hidden = true; };
  canvas.addEventListener('mousemove', onMove);
  canvas.addEventListener('mouseleave', onLeave);
  /** Disconnects the observer, removes the canvas listeners and the chart's DOM. Idempotent. */
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    ro.disconnect();
    undraw();
    canvas.removeEventListener('mousemove', onMove);
    canvas.removeEventListener('mouseleave', onLeave);
    wrap.remove();
  }
  renderLegend();
  draw();
  return {
    root: wrap,
    update(s) {
      if (destroyed) return;
      cur = s;
      renderLegend();
      draw();
    },
    destroy,
  };
}
