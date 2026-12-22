// @ts-check
/**
 * The card "Why missed" (and "Why false") in its finer form: the four groups of the metrics view as a bar and as headings, and under each group the
 * causes the module found (`why`), each with its count, its share, the share among all of the same class, and who has to act. A click on a group or a
 * cause lists its objects. Draws only; what a click does is the view's. Logic: metrics_why_logic.js.
 */
import { h } from '../../core/util.js';
import { PALETTE, UNKNOWN_COLOR } from './sensor_state_model.js';
import { theme } from './metrics_charts.js';
import { count } from './metrics_logic.js';
import { areaWord, groupsOf, special } from './metrics_why_logic.js';

const ID = 'metrics-why-style';
const CSS = `
.mx-fine { display: grid; gap: 2px; margin-top: 4px; }
.mx-fine .grp, .mx-fine .cause { all: unset; box-sizing: border-box; display: grid; grid-template-columns: 12px minmax(0, 1fr) 4.5em 3.5em; gap: 0 10px; align-items: baseline; cursor: pointer; padding: 5px 8px; border-radius: var(--radius-sm); }
.mx-fine .grp { margin-top: 8px; font-weight: 650; font-size: var(--fs-sm); border-top: 0.5px solid var(--border); border-radius: 0; padding-top: 8px; } .mx-fine .grp:first-child { margin-top: 0; border-top: 0; padding-top: 5px; }
.mx-fine .cause { font-size: var(--fs-sm); padding-left: 22px; grid-template-columns: 12px minmax(0, 1fr) 4.5em 3.5em; }
.mx-fine .grp:hover, .mx-fine .cause:hover { background: var(--fill); } .mx-fine .on { background: var(--fill-hover); }
.mx-fine button:focus-visible { outline: 3px solid var(--ring); outline-offset: -3px; }
.mx-fine i { width: 10px; height: 10px; border-radius: 3px; background: var(--c); align-self: center; }
.mx-fine .cnt { text-align: right; font-variant-numeric: tabular-nums; } .mx-fine .pct { text-align: right; color: var(--text-dim); font-variant-numeric: tabular-nums; }
.mx-fine small { grid-column: 2 / -1; color: var(--text-dim); font-size: var(--fs-xs); line-height: 1.45; font-weight: 400; }
.mx-fine small.more { color: var(--text); } .mx-fine small b { font-weight: 600; }
.mx-fine.flat .cause { padding-left: 8px; }
.mx-fine .next { grid-column: 2 / -1; font-size: var(--fs-xs); line-height: 1.45; padding: 2px 0 2px; }
`;

/** False boxes have no coarse groups: a cause is coloured by who has to act. */
const AREA_SLOT = /** @type {Record<string, number>} */ ({ model: 4, sensor: 0, tracking: 2, label: 1, unknown: -1 });

/**
 * @param {{fine: any, kind: 'misses' | 'false', run?: string, border?: string, on: (id: string) => boolean, pick: (id: string) => void}} o
 * @returns {HTMLElement}
 */
export function fineCard(o) {
  if (!document.getElementById(ID)) document.head.appendChild(h('style', { id: ID }, CSS));
  const { fine, kind } = o, th = theme(), misses = kind === 'misses';
  const color = (/** @type {number} */ slot) => `--c:${slot < 0 ? UNKNOWN_COLOR[th] : PALETTE[th][slot]}`;
  const title = misses ? (o.run ? `Why ${o.run.toUpperCase()} missed` : 'Why missed') : (o.run ? `Why ${o.run.toUpperCase()} has false boxes` : 'Why boxes are false');
  const unit = misses ? 'object' : 'box';
  const sub = `${count(fine.total, unit, misses ? 'objects' : 'boxes')}${o.run ? '' : ', each counted once'}; click to list`;
  /** @type {{id: string, label: string, hint: string, slot: number, n: number, share: number, causes: any[]}[]} */
  const groups = misses ? groupsOf(fine) : [{ id: '', label: '', hint: '', slot: 0, n: fine.total, share: 1, causes: fine.causes }];
  const slot = (/** @type {any} */ c, /** @type {any} */ g) => (misses ? g.slot : AREA_SLOT[c.area] ?? -1);
  // the bar: the four groups (misses), or one part per cause (false boxes); a part is lit when it or one of its causes is the open list
  const parts = misses ? groups.map((g) => ({ id: g.id, n: g.n, share: g.share, slot: g.slot, label: g.label, hint: g.hint, ids: g.causes.map((/** @type {any} */ c) => c.id) }))
    : fine.causes.map((/** @type {any} */ c) => ({ id: c.id, n: c.n, share: c.share, slot: slot(c, groups[0]), label: c.title, hint: c.next, ids: [c.id] }));
  const lit = (/** @type {{id: string, ids: string[]}} */ p) => o.on(p.id) || p.ids.some((id) => o.on(id));
  const bar = h('div', { class: `mx-why${parts.some(lit) ? ' pick' : ''}` }, parts.map((p) => h('button', { type: 'button', class: lit(p) ? 'on' : '', style: `${color(p.slot)};flex:${p.share} 1 0`,
    title: `${p.n} ${p.label}: ${p.hint}`, 'aria-label': `${p.n} ${p.label}`, onclick: () => o.pick(p.id) })));
  const row = (/** @type {any} */ c, /** @type {any} */ g) => {
    const sp = special(c), on = o.on(c.id);
    return h('button', { type: 'button', class: `cause${on ? ' on' : ''}`, style: color(slot(c, g)), 'aria-pressed': String(on), title: c.next, onclick: () => o.pick(c.id) },
      h('i'), h('span', null, c.title), h('span', { class: 'cnt' }, String(c.n)), h('span', { class: 'pct' }, `${Math.round(100 * c.share)} %`),
      h('small', { class: sp && sp.level === 'more' ? 'more' : '' }, `fix: ${areaWord(c)}${sp && sp.level !== 'same' ? ` · ${sp.text}` : ''}`),
      on ? h('small', { class: 'next' }, c.next) : null);
  };
  const body = misses
    ? groups.flatMap((g) => [h('button', { type: 'button', class: `grp${o.on(g.id) ? ' on' : ''}`, style: color(g.slot), 'aria-pressed': String(o.on(g.id)), title: g.hint, onclick: () => o.pick(g.id) },
      h('i'), h('span', null, g.label), h('span', { class: 'cnt' }, String(g.n)), h('span', { class: 'pct' }, `${Math.round(100 * g.share)} %`)), ...g.causes.map((c) => row(c, g))])
    : fine.causes.map((/** @type {any} */ c) => row(c, groups[0]));
  const unknown = fine.unknown ? h('p', { class: 'mx-foot' }, `${count(fine.unknown, unit, misses ? 'objects' : 'boxes')} with unknown membership are not in these numbers.`) : null;
  return h('section', { class: 'mx-card' }, h('h3', null, title, h('small', null, sub)), bar, h('div', { class: `mx-fine${misses ? '' : ' flat'}` }, body), unknown, o.border ? h('p', { class: 'mx-foot st-border' }, o.border) : null);
}

/** The change per cause of two runs as a small table. @param {any[]} rows lines of changeRows @param {string} title */
export function changeCard(rows, title) {
  return h('section', { class: 'mx-card' }, h('h3', null, title, h('small', null, 'B minus A, on the objects both runs support')),
    h('div', { class: 'mx-scroll' }, h('table', { class: 'mx-tbl' }, h('thead', null, h('tr', null, h('th', null, 'cause'), h('th', { class: 'r' }, 'A'), h('th', { class: 'r' }, 'B'), h('th', { class: 'r' }, 'change'))),
      h('tbody', null, rows.map((r) => h('tr', null, h('td', null, r.title), h('td', { class: 'r' }, String(r.a)), h('td', { class: 'r' }, String(r.b)), h('td', { class: 'r' }, `${r.change > 0 ? '+' : '−'}${Math.abs(r.change)}`)))))));
}
