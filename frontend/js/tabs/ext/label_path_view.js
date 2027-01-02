// @ts-check
/** Draws the path of one suspicious label (label_path.js) in the judging bar, and the boxes of models beside a label on the page Scenarios (`withLabel`). SVG, so that colours follow the theme without drawing again; styles: label_review_style.js. */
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
  if (p.withLabel) out.push(...beside(p, at, line));
  else for (const { slot, boxes } of p.models || []) {
    const g = svg('g', { class: 'lp-model' }, ...boxes.filter((s) => s.frame !== p.now.frame).map((s) => box(s, 'lp-box')), ...line(boxes, 'lp-line'), ...boxes.filter((s) => s.frame === p.now.frame).map((s) => box(s, 'lp-now')));
    out.push(coloured(g, slot));
  }
  if (!p.models) out.push(...p.own.filter((s) => s !== p.now).map((s) => box(s, 'lp-box')), ...p.second.filter((s) => s !== here).map((s) => box(s, 'lp-box lp-second')));
  if (!p.models) out.push(...(gap ? [...line(p.own.slice(0, i), 'lp-line'), ...line(p.own.slice(i), 'lp-line')] : line(p.own, 'lp-line')), ...line(p.second, 'lp-line lp-second'));
  if (gap && m.from && m.to) out.push(...line([m.from, m.to], 'lp-gap'));
  if (!p.models) out.push(box(p.now, 'lp-now'), ...(here ? [box(here, 'lp-now lp-second')] : []));
  if (m?.kind === 'heading') out.push(...p.own.filter((s) => s.yaw !== null).map((s) => arrow(s, s === p.now ? 'lp-mark' : 'lp-line')));
  if (m?.kind === 'offset' && m.from && m.to) out.push(...line(m.line || [], 'lp-expected'), ...line([m.from, m.to], 'lp-mark'));
  const metres = barMetres(fit.scale, width / 5, !!p.fit), x1 = width - 10, x0 = x1 - metres * fit.scale;
  return svg('svg', { role: 'img', 'aria-label': p.alt, width, height, viewBox: `0 0 ${width} ${height}` },
    svg('svg', { y: TOP, width, height: height - TOP, viewBox: `0 ${TOP} ${width} ${height - TOP}` }, ...out),
    svg('text', { class: 'lp-text', x: 10, y: 18 }, p.text),
    svg('text', { class: 'lp-scale', x: x0 - 8, y: 18, 'text-anchor': 'end' }, `${metres} m`), svg('path', { class: 'lp-scale', d: `M${x0} 8v10M${x0} 13H${x1}M${x1} 8v10` }));
}

/** The colour of a model in both themes. @param {Element} g @param {number} slot */
function coloured(g, slot) {
  for (const theme of /** @type {const} */ (['light', 'dark'])) /** @type {SVGElement} */ (g).style.setProperty(`--${theme}`, SLOT_COLORS[theme][slot % SLOT_COLORS[theme].length]);
  return g;
}

/**
 * The label as a broad quiet line, and each model over it: a dot with its heading per frame, a line that breaks where it saw nothing, and a ring at each label it missed.
 * @param {import('./label_path.js').Path} p @param {(q: import('./label_path.js').Point) => [number, number]} at @param {(l: import('./label_path.js').Point[], cls: string) => Element[]} line @returns {Element[]}
 */
function beside(p, at, line) {
  const dot = (/** @type {import('./label_path.js').Spot} */ s, /** @type {number} */ r, /** @type {string} */ cls) => {
    const [x, y] = at(s), a = (s.yaw || 0) - p.direction, far = r + 7;
    return [...(s.yaw === null ? [] : [svg('path', { class: cls, d: `M${x.toFixed(1)} ${y.toFixed(1)}L${(x + far * Math.cos(a)).toFixed(1)} ${(y - far * Math.sin(a)).toFixed(1)}` })]), svg('circle', { class: cls, cx: x.toFixed(1), cy: y.toFixed(1), r })];
  };
  const label = svg('g', { class: 'lp-label' }, ...line(p.own, 'lp-wide'), ...p.own.flatMap((s) => dot(s, 3.5, 'lp-dot')));
  return [label, ...(p.models || []).map(({ slot, boxes, missed }, n) => {
    /** @type {import('./label_path.js').Spot[][]} */ const pieces = [];
    for (const s of boxes) { const last = pieces[pieces.length - 1]; if (last && s.frame - last[last.length - 1].frame === 1) last.push(s); else pieces.push([s]); }
    return coloured(svg('g', { class: 'lp-model' }, ...pieces.flatMap((l) => line(l, 'lp-line')), ...boxes.flatMap((s) => dot(s, 3, 'lp-dot')),
      ...(missed || []).map((s) => { const [x, y] = at(s); return svg('circle', { class: 'lp-missed', cx: x.toFixed(1), cy: y.toFixed(1), r: 7 + 3 * n }); })), slot);
  })];
}
