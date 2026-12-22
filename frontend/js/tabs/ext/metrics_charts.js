// @ts-check
/**
 * The drawings of the metrics view, as SVG: a range on a scale from 0 to 1, two runs on that scale, and the numbers against the match distance
 * (one scale per chart; the distance is chosen by a click). Colours come from the tested palette of the sensor state, and every line also has its
 * own dash and its name at the end.
 */
import { h, clear } from '../../core/util.js';
import { PALETTE } from './sensor_state_model.js';
import { num } from './metrics_logic.js';

const NS = 'http://www.w3.org/2000/svg';
/** @param {string} tag @param {Record<string, any>} attrs @param {...any} kids */
function s(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, String(v));
  }
  for (const k of kids.flat()) if (k) e.append(k);
  return e;
}

export const theme = () => /** @type {'dark' | 'light'} */ (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

/** Lines of the first chart: colour slot (-1: text colour), dash. */
const LINES = [
  { key: 'precision', label: 'precision', slot: 4, dash: null }, { key: 'recall', label: 'recall', slot: 2, dash: '7 4' }, { key: 'f1', label: 'F1', slot: -1, dash: '2 3' },
];
const ink = (/** @type {number} */ slot) => (slot < 0 ? 'var(--text-dim)' : PALETTE[theme()][slot]);

/** A value with its range on 0 to 1: band = range, tick = value. @param {import('./metrics_logic.js').Ratio} r */
export function rangeBar(r) {
  const p = (/** @type {number} */ v) => `${(100 * v).toFixed(1)}%`;
  return h('div', { class: 'mx-range', 'aria-hidden': 'true' },
    r.low !== null && r.high !== null ? h('span', { class: 'mx-range-band', style: `left:${p(r.low)};width:max(2px, ${p(r.high - r.low)})` }) : null,
    r.value !== null ? h('span', { class: 'mx-range-tick', style: `left:${p(r.value)}` }) : null);
}

/** Two runs on 0 to 1: A is the ring, B the dot. @param {number | null} a @param {number | null} b */
export function pairBar(a, b) {
  if (a === null || b === null) return h('div', { class: 'mx-pair' });
  const x = (/** @type {number} */ v) => 6 + 148 * v;
  return h('div', { class: 'mx-pair' }, s('svg', { width: 160, height: 14, 'aria-hidden': 'true' },
    s('line', { x1: 6, x2: 154, y1: 7, y2: 7, class: 'mx-axis' }), s('line', { x1: x(a), x2: x(b), y1: 7, y2: 7, stroke: 'var(--text-dim)', 'stroke-width': 2 }),
    s('circle', { cx: x(b), cy: 7, r: 4.5, fill: ink(4), stroke: 'var(--bg-1)', 'stroke-width': 1.5 }),
    s('circle', { cx: x(a), cy: 7, r: 4, fill: 'var(--bg-1)', stroke: 'var(--text)', 'stroke-width': 1.8 })));
}

/** A round upper end of a scale. @param {number} v */
export function niceTop(v) {
  if (!(v > 0)) return 1;
  const e = 10 ** Math.floor(Math.log10(v)), m = v / e;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 3 ? 3 : m <= 5 ? 5 : 10) * e;
}

/** Names at line ends pushed apart so that they do not overlap. @template {{y: number}} T @param {T[]} ends @param {number} gap @param {number} max @returns {T[]} */
export function spread(ends, gap, max) {
  const o = ends.slice().sort((a, b) => a.y - b.y);
  for (let i = 1; i < o.length; i++) o[i].y = Math.max(o[i].y, o[i - 1].y + gap);
  const over = o.length ? o[o.length - 1].y - max : 0;
  if (over > 0) { o[o.length - 1].y = max; for (let i = o.length - 2; i >= 0; i--) o[i].y = Math.min(o[i].y, o[i + 1].y - gap); }
  return ends;
}

/**
 * One small chart over the four distances. @param {{rows: any[], lines: {key: string, label: string, slot: number, dash: string | null}[], top: number, unit?: string, digits: number,
 *   chosen: number, title: string, names?: boolean, onPick: (d: number) => void, onHover: (row: any | null) => void}} o @param {number} W
 */
function plot(o, W) {
  const H = 146, L = 34, R = o.names ? 62 : 12, T = 12, B = 26, n = o.rows.length;
  const x = (/** @type {number} */ i) => L + ((W - L - R) * (i + 0.5)) / n;
  const y = (/** @type {number} */ v) => T + (H - T - B) * (1 - v / o.top);
  const step = (W - L - R) / n;
  /** @type {any[]} */ const kids = [];
  for (const f of [0, 0.5, 1]) {
    kids.push(s('line', { x1: L, x2: W - R, y1: y(o.top * f), y2: y(o.top * f), class: 'mx-grid' }),
      s('text', { x: L - 6, y: y(o.top * f) + 3.5, 'text-anchor': 'end', class: 'mx-tick' }, String(Number((o.top * f).toFixed(2)))));
  }
  o.rows.forEach((r, i) => {
    if (r.distance_m === o.chosen) kids.push(s('rect', { x: x(i) - step / 2 + 3, y: T - 6, width: step - 6, height: H - T - B + 6, rx: 6, class: 'mx-chosen' }));
    kids.push(s('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', class: `mx-tick${r.distance_m === o.chosen ? ' on' : ''}` }, r.available ? `${r.distance_m} m` : `${r.distance_m} m ?`));
  });
  /** @type {{label: string, x: number, y: number}[]} */ const ends = [];
  for (const l of o.lines) {
    const pts = o.rows.map((r, i) => (r.available && typeof r[l.key] === 'number' ? { x: x(i), y: y(Math.min(o.top, r[l.key])) } : null));
    let d = '', pen = false;
    for (const p of pts) { if (!p) { pen = false; continue; } d += `${pen ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`; pen = true; }
    if (d) kids.push(s('path', { d, fill: 'none', stroke: ink(l.slot), 'stroke-width': 2, 'stroke-dasharray': l.dash, 'stroke-linejoin': 'round' }));
    for (const p of pts) if (p) kids.push(s('circle', { cx: p.x, cy: p.y, r: 4, fill: ink(l.slot), stroke: 'var(--bg-1)', 'stroke-width': 2 }));
    const last = pts.filter((p) => p !== null).pop();
    if (last && o.names) ends.push({ label: l.label, y: last.y, x: last.x });
  }
  for (const e of spread(ends, 13, H - B)) kids.push(s('text', { x: e.x + 9, y: e.y + 3.5, class: 'mx-name' }, e.label));
  o.rows.forEach((r, i) => kids.push(s('rect', {
    x: x(i) - step / 2, y: 0, width: step, height: H, fill: 'transparent', class: 'mx-hit', onclick: () => o.onPick(r.distance_m), onmouseenter: () => o.onHover(r), onmouseleave: () => o.onHover(null),
  })));
  return s('svg', { width: W, height: H, role: 'img', 'aria-label': `${o.title} at ${o.rows.map((r) => `${r.distance_m} m: ${o.lines.map((l) => `${l.label} ${num(r[l.key], o.digits)}`).join(', ')}`).join('; ')}` }, kids);
}

/**
 * What changes when the match distance changes: precision, recall and F1; false boxes; position error. Hover reads a column, a click chooses it.
 * @param {any[]} rows @param {number} chosen @param {(d: number) => void} onPick
 * @param {boolean} boxes precision and false boxes are defined @returns {HTMLElement}
 */
export function relaxCharts(rows, chosen, onPick, boxes) {
  const read = h('div', { class: 'mx-readout' });
  const show = (/** @type {any | null} */ hover) => {
    const r = hover || rows.find((x) => x.distance_m === chosen) || rows[0];
    clear(read);
    read.append(h('b', null, `within ${r.distance_m} m`));
    if (!r.available) { read.append(h('span', { class: 'dim' }, 'not matched with this distance')); return; }
    for (const l of LINES) if (boxes || l.key === 'recall') read.append(h('span', null, s('svg', { width: 20, height: 8, 'aria-hidden': 'true' }, s('line', { x1: 0, x2: 20, y1: 4, y2: 4, stroke: ink(l.slot), 'stroke-width': 2, 'stroke-dasharray': l.dash })), `${l.label} `, h('b', null, num(r[l.key]))));
    read.append(h('span', null, 'found ', h('b', null, String(r.tp))), h('span', null, 'missed ', h('b', null, String(r.fn))));
    if (boxes) read.append(h('span', null, 'false ', h('b', null, String(r.fp))));
    read.append(h('span', null, 'position error ', h('b', null, r.position_error_m === null ? '–' : `${num(r.position_error_m)} m`)));
  };
  show(null);
  const charts = [{ title: boxes ? 'Precision, recall, F1' : 'Recall', lines: boxes ? LINES : LINES.filter((l) => l.key === 'recall'), top: 1, digits: 2, names: true, grow: 2.2 }];
  if (boxes) charts.push({ title: 'False boxes', lines: [{ key: 'fp', label: 'false boxes', slot: -1, dash: null }], top: niceTop(Math.max(...rows.map((r) => r.fp || 0))), digits: 0, names: false, grow: 1 });
  charts.push({ title: 'Position error in m (median)', lines: [{ key: 'position_error_m', label: 'position error', slot: -1, dash: null }], top: niceTop(Math.max(...rows.map((r) => r.position_error_m || 0))), digits: 2, names: false, grow: 1 });
  const row = h('div', { class: 'mx-plots' }, charts.map((c) => {
    const host = h('div', { class: 'mx-plot-svg' });
    let width = 0;
    new ResizeObserver(() => {
      const w = Math.floor(host.clientWidth);
      if (!w || w === width) return;
      width = w;
      clear(host).append(plot({ ...c, rows, chosen, onPick, onHover: show }, w));
    }).observe(host);
    return h('div', { class: 'mx-plot', style: `flex-grow:${c.grow}` }, h('div', { class: 'mx-plot-title' }, c.title), host);
  }));
  return h('div', { class: 'mx-relax' }, read, row);
}
