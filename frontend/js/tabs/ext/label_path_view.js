// @ts-check
/** Draws the path of one suspicious label (label_path.js) in the judging bar. SVG, so that colours follow the theme without drawing again; styles: label_review_style.js. */
import { SLOT_COLORS } from '../../core/colors.js';
import { clear, h } from '../../core/util.js';
import { barMetres, cornersOf, fitPath } from './label_path.js';

const NS = 'http://www.w3.org/2000/svg';
const TOP = 26, ARROW = 9;          // px: the line with the words above the drawing; half an arrow head

/** @param {string} tag @param {Record<string, string | number>} at @param {...(Node | string)} kids */
function svg(tag, at, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(at)) e.setAttribute(k, String(v));
  e.append(...kids);
  return e;
}

/** @returns {{el: HTMLElement, show(p: import('./label_path.js').Path | {why: string} | null): void, destroy(): void}} `show(null)`: the place stays, without a picture */
export function createPathView() {
  const el = h('div', { class: 'lr-path', hidden: true });
  /** @type {import('./label_path.js').Path | {why: string} | null} */ let now = null;
  function render() {
    clear(el);
    if (now && 'why' in now) el.append(h('p', null, now.why));
    else if (now && el.clientWidth && el.clientHeight) el.append(draw(now, el.clientWidth, el.clientHeight));
  }
  const sized = new ResizeObserver(render);
  sized.observe(el);
  return { el, show(p) { now = p; render(); }, destroy() { sized.disconnect(); } };
}

/** @param {import('./label_path.js').Path} p @param {number} width @param {number} height */
function draw(p, width, height) {
  const fit = fitPath(p, width, height - TOP), at = (/** @type {import('./label_path.js').Point} */ q) => { const [x, y] = fit.to(q); return /** @type {[number, number]} */ ([x, y + TOP]); };
  const points = (/** @type {import('./label_path.js').Point[]} */ l) => l.map((q) => at(q).map((v) => v.toFixed(1)).join(',')).join(' ');
  const line = (/** @type {import('./label_path.js').Point[]} */ l, /** @type {string} */ cls) => (l.length > 1 ? [svg('polyline', { class: cls, points: points(l) })] : []);
  const box = (/** @type {import('./label_path.js').Spot} */ s, /** @type {string} */ cls) => { const k = cornersOf(s), [x, y] = at(s); return k.length ? svg('polygon', { class: cls, points: points(k) }) : svg('circle', { class: cls, cx: x, cy: y, r: 5 }); };
  const arrow = (/** @type {import('./label_path.js').Spot} */ s, /** @type {string} */ cls) => {
    const a = (s.yaw || 0) - p.direction, [x, y] = at(s), c = Math.cos(a), n = -Math.sin(a), to = (/** @type {number} */ u, /** @type {number} */ v) => `${(x + u * c - v * n).toFixed(1)},${(y + u * n + v * c).toFixed(1)}`;
    return svg('polyline', { class: cls, points: `${to(-ARROW, -ARROW)} ${to(ARROW, 0)} ${to(-ARROW, ARROW)}` });
  };
  const i = p.own.indexOf(p.now), m = p.mark, gap = m?.kind === 'gap', here = p.second.find((s) => s.frame === p.now.frame);
  /** @type {Element[]} */ const out = [];
  for (const l of p.others) out.push(...line(l, 'lp-other'), ...l.filter((s) => s.frame === p.now.frame).map((s) => box(s, 'lp-other')));
  for (const { slot, boxes } of p.models || []) {
    const g = svg('g', { class: 'lp-model' }, ...boxes.filter((s) => s.frame !== p.now.frame).map((s) => box(s, 'lp-box')), ...line(boxes, 'lp-line'), ...boxes.filter((s) => s.frame === p.now.frame).map((s) => box(s, 'lp-now')));
    for (const theme of /** @type {const} */ (['light', 'dark'])) g.style.setProperty(`--${theme}`, SLOT_COLORS[theme][slot % SLOT_COLORS[theme].length]);
    out.push(g);
  }
  if (!p.models) out.push(...p.own.filter((s) => s !== p.now).map((s) => box(s, 'lp-box')), ...p.second.filter((s) => s !== here).map((s) => box(s, 'lp-box lp-second')));
  if (!p.models) out.push(...(gap ? [...line(p.own.slice(0, i), 'lp-line'), ...line(p.own.slice(i), 'lp-line')] : line(p.own, 'lp-line')), ...line(p.second, 'lp-line lp-second'));
  if (gap && m.from && m.to) out.push(...line([m.from, m.to], 'lp-gap'));
  if (!p.models) out.push(box(p.now, 'lp-now'), ...(here ? [box(here, 'lp-now lp-second')] : []));
  if (m?.kind === 'heading') out.push(...p.own.filter((s) => s.yaw !== null).map((s) => arrow(s, s === p.now ? 'lp-mark' : 'lp-line')));
  if (m?.kind === 'offset' && m.from && m.to) out.push(...line(m.line || [], 'lp-expected'), ...line([m.from, m.to], 'lp-mark'));
  const metres = barMetres(fit.scale, width / 5), x1 = width - 10, x0 = x1 - metres * fit.scale;
  return svg('svg', { role: 'img', 'aria-label': p.alt, width, height, viewBox: `0 0 ${width} ${height}` },
    svg('svg', { y: TOP, width, height: height - TOP, viewBox: `0 ${TOP} ${width} ${height - TOP}` }, ...out),
    svg('text', { class: 'lp-text', x: 10, y: 18 }, p.text),
    svg('text', { class: 'lp-scale', x: x0 - 8, y: 18, 'text-anchor': 'end' }, `${metres} m`), svg('path', { class: 'lp-scale', d: `M${x0} 8v10M${x0} 13H${x1}M${x1} 8v10` }));
}
