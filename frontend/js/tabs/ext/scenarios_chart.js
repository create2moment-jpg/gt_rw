// @ts-check
/** The chart of the page "Scenarios": one measure over the bands, a line per model with the 95 % ranges, one axis. Hovering a band writes its values into the legend; the table below has them all. */
import { SLOT_COLORS } from '../../core/colors.js';
import { h, clear } from '../../core/util.js';
import { LETTERS } from './metrics_many_logic.js';
import { spread } from './metrics_charts.js';
import { bandText, formatOf, scaleOf, valueOf, valueText } from './scenarios_logic.js';

/** @typedef {{name: string, slot: number}} Model */

const NS = 'http://www.w3.org/2000/svg', H = 210, L = 50, R = 26, T = 12, B = 26;
/** @param {string} tag @param {Record<string, any>} at @param {...any} kids */
function svg(tag, at, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(at)) if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, String(v));
  e.append(...kids.flat());
  return e;
}

/** The colour of a model in both themes, as CSS variables. @param {number} slot */
export const colourOf = (slot) => `--dark:${SLOT_COLORS.dark[slot % SLOT_COLORS.dark.length]};--light:${SLOT_COLORS.light[slot % SLOT_COLORS.light.length]}`;
/** Dot, letter and name of a model. @param {Model} m @param {number} run */
export const who = (m, run) => h('span', { class: 'sc-who', title: m.name }, h('i', { class: 'sc-key', style: colourOf(m.slot), 'aria-hidden': 'true' }), h('span', null, `${LETTERS[run]} ${m.name}`));

/** @param {any} doc @param {import('./scenarios_logic.js').Measure} m @param {Model[]} models @returns {HTMLElement} */
export function bandChart(doc, m, models) {
  const f = formatOf(m), legend = h('div', { class: 'sc-legend' }), host = h('div', { class: 'sc-chart' });
  const at = models.map((_, run) => doc.bands.map((/** @type {any} */ b) => valueOf(doc, m, run, b)));
  const shown = (/** @type {any} */ x) => (!x ? null : x.over ? 4 : typeof x.value === 'number' ? x.value * f.by : null);
  const all = at.flat().flatMap((x) => [shown(x), ...((x && x.interval) || []).map((/** @type {number} */ v) => v * f.by)]).filter((v) => v !== null);
  const read = (/** @type {number | null} */ i) => {
    clear(legend).append(h('b', null, i === null ? m.label : bandText(doc.bands[i], doc.split)), ...models.map((x, run) => h('span', null, who(x, run), i === null ? '' : h('b', null, valueText(m, at[run][i])))));
  };
  read(null);
  if (!all.length) return h('div', null, legend, h('p', { class: 'sc-dim' }, 'No band has a value for this.'));
  const s = scaleOf(m, all);

  function plot(/** @type {number} */ W) {
    const n = doc.bands.length, step = (W - L - R) / n, y = (/** @type {number} */ v) => T + (H - T - B) * (1 - (Math.min(s.hi, Math.max(s.lo, v)) - s.lo) / (s.hi - s.lo));
    const x = (/** @type {number} */ i, /** @type {number} */ run) => L + step * (i + 0.5) + (run - (models.length - 1) / 2) * Math.min(7, step / 8);        // side by side, so that the ranges do not cover each other
    const text = (/** @type {number} */ t) => `${String(Number(t.toFixed(2))).replace('-', '−')}${f.unit}`;
    /** @type {Element[]} */ const out = s.ticks.flatMap((t) => [svg('line', { x1: L, x2: W - R, y1: y(t), y2: y(t), class: t === 0 && s.lo < 0 ? 'zero' : 'mx-grid' }), svg('text', { x: L - 6, y: y(t) + 3.5, 'text-anchor': 'end', class: 'mx-tick' }, text(t))]);
    const every = Math.ceil((12 + 5.6 * Math.max(...doc.bands.map((/** @type {any} */ b) => bandText(b, doc.split).length))) / step);                       // narrow: not every band is named, none is cut
    doc.bands.forEach((/** @type {any} */ b, /** @type {number} */ i) => { if (i % every === 0) out.push(svg('text', { x: L + step * (i + 0.5), y: H - 8, 'text-anchor': 'middle', class: 'mx-tick' }, bandText(b, doc.split))); });
    /** @type {{y: number, text: string}[]} */ const ends = [];
    models.forEach((model, run) => {
      const g = svg('g', { class: 'm', style: colourOf(model.slot) }), points = at[run].map((/** @type {any} */ v, /** @type {number} */ i) => { const u = shown(v); return u === null ? null : { x: x(i, run), y: y(u), v }; });
      let d = '', pen = false;
      for (const p of points) { if (p) d += `${pen ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`; pen = !!p; }
      g.append(svg('path', { d, class: 'l' }));
      for (const p of points) if (p && p.v.interval) g.append(svg('line', { x1: p.x, x2: p.x, y1: y(p.v.interval[0] * f.by), y2: y(p.v.interval[1] * f.by), class: 'i' }));
      for (const p of points) if (p) g.append(svg('circle', { cx: p.x, cy: p.y, r: 4.5, class: p.v.over || !p.v.interval ? 'p open' : 'p' }));
      const last = points[n - 1];
      if (last) ends.push({ y: last.y, text: LETTERS[run] });            // a line that ends earlier has its name in the legend only
      out.push(g);
    });
    if (models.length > 1) for (const e of spread(ends, 13, H - B)) out.push(svg('text', { x: Math.min(W - R + 8, L + step * (n - 0.5) + 22), y: e.y + 3.5, class: 'mx-name' }, e.text));
    doc.bands.forEach((/** @type {any} */ _, /** @type {number} */ i) => out.push(svg('rect', { x: L + step * i, y: 0, width: step, height: H, fill: 'transparent', class: 'mx-hit', style: 'cursor:default', onmouseenter: () => read(i), onmouseleave: () => read(null) })));
    return svg('svg', { width: W, height: H, role: 'img', 'aria-label': `${m.label} over the bands. ${models.map((_, run) => `${LETTERS[run]}: ${doc.bands.map((/** @type {any} */ b, /** @type {number} */ i) => `${bandText(b, doc.split)} ${valueText(m, at[run][i])}`).join(', ')}`).join('. ')}` }, out);
  }
  let width = 0;
  new ResizeObserver(() => { const w = Math.floor(host.clientWidth); if (w && w !== width) { width = w; clear(host).append(plot(w)); } }).observe(host);
  const values = at.flat().filter((v) => shown(v) !== null);
  const notes = [s.lo > 0 ? `The scale starts at ${s.lo}${f.unit}.` : '', values.some((v) => !v.interval && !v.over) ? 'Open dot: no range can be given.' : '', values.some((v) => v.over) ? 'Open dot at 4 m: farther than that.' : ''].filter(Boolean).join(' ');
  return h('div', null, legend, host, notes ? h('p', { class: 'sc-dim' }, notes) : '');
}
