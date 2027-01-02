// @ts-check
/** One table for three or four models, a row each (Query & Cohorts, sensor state). Draws only; numbers and reasons come from metrics_many_logic.js. */
import { h } from '../../core/util.js';
import { count, num, signed } from './metrics_logic.js';
import { LETTERS, columnsOf, firstDecides, lostBy, manyRows, sharedReasons } from './metrics_many_logic.js';

/**
 * @param {any} doc the answer for one kind of labels @param {string[]} names of the models in order
 * @param {{pair?: (run: number) => void, first?: (run: number) => void}} act open one against A; make one the first. Missing while the numbers are old
 * @param {boolean} [setChosen] the sensor set was chosen on the page
 */
export function manyTable(doc, names, act, setChosen = false) {
  const columns = columnsOf(doc.many), rows = manyRows(doc), shared = sharedReasons(rows, columns), lost = lostBy(doc), decides = firstDecides(doc, setChosen);
  const all = doc.pairs.flatMap((/** @type {any} */ c) => c.rows.map((/** @type {any} */ r) => r.interval || {})), few = all.length && all.every((/** @type {any} */ i) => !i.interval) ? all[0] : null;
  /** @param {import('./metrics_many_logic.js').Column} c @param {import('./metrics_many_logic.js').Cell} x */
  const value = (c, x) => h('td', { class: 'r', title: x.title || null }, h('div', { class: `mx-many-v${x.value === null ? ' none' : ''}` }, x.value === null ? '–' : `${num(x.value, c.digits)}${c.unit}`),
    x.difference === null ? null : h('small', null, `${signed(x.difference, c.digits)}${c.unit}`), x.interval ? h('small', null, `${signed(x.interval[0], c.digits)} to ${signed(x.interval[1], c.digits)}`) : null,
    x.note && !shared.some((s) => s.column === c) ? h('small', { class: 'mx-many-note' }, x.note) : null);
  const action = (/** @type {string} */ text, /** @type {number} */ run, /** @type {((run: number) => void) | undefined} */ fn) =>
    h('button', { class: 'mx-link', type: 'button', disabled: !fn, 'aria-label': `${text}: ${names[run]}`, onclick: () => fn && fn(run) }, text);
  const foot = [
    few ? `No interval: it needs ${few.needed || 20} recordings, here are ${few.recordings || 0}. Do not read small differences as an improvement.` : 'Under each value: the difference to A with its interval. An interval that contains 0 is no proven difference.',
    few ? '' : 'Each interval is 95 %, not corrected for the number of models or queries.',
    ...shared.map(({ column, reason }) => `${column.head}${column.key === 'equal' ? ` ${column.sub}` : ''}: ${reason}.`)];
  return h('div', null,
    decides ? h('p', { class: 'mx-foot mx-many-say' }, decides) : null,
    lost.length ? h('p', { class: 'mx-foot mx-many-say' }, `Not counted, because another model does not cover it: ${lost.map((x) => `${LETTERS[x.run]} ${x.text}`).join('; ')}.`) : null,
    h('div', { class: 'mx-scroll mx-many', tabindex: '0', role: 'region', 'aria-label': `${count(rows.length, 'model')}, one row each` }, h('table', { class: 'mx-tbl' },
      h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'Model'), columns.map((c) => h('th', { class: 'r', scope: 'col', title: c.title }, c.head, h('small', null, c.sub))), h('td', null))),
      h('tbody', null, rows.map(({ run, cells }) => h('tr', null, h('th', { scope: 'row', title: names[run] }, h('span', { class: 'mx-many-name' }, h('b', null, LETTERS[run]), ' ', names[run])), columns.map((c) => value(c, cells[c.key])),
        h('td', { class: 'mx-many-do' }, run ? [action('Open against A', run, act.pair), action('Make first', run, act.first)] : null)))))),
    h('p', { class: 'mx-foot' }, foot.filter(Boolean).join(' ')));
}
