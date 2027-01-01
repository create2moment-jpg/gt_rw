// @ts-check
/**
 * All chosen models in one table: each against the same reference, with the numbers the comparison of two shows (`metrics/run`, one pair after the
 * other, so that the numbers of the page are not held up for long). A row opens that pair below.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { SensorStateApi } from './sensor_state_api.js';
import { num, refusal, signed } from './metrics_logic.js';
import { commonKind, groupRow, unevenPairs } from './compare_nights_logic.js';

const BUSY_MS = 2000;
/** @type {[keyof import('./compare_nights_logic.js').Values, string, string][]} */
const COLUMNS = [['found', 'Object found', 'Share of the labelled objects with a box at their place, whatever its class'], ['right', 'Right class', 'Share of the found objects with the right class'],
  ['recall', 'Recall', 'Found with the right class, of all objects'], ['precision', 'Precision', 'Boxes that are right, of all boxes'], ['f1', 'F1', 'Precision and recall in one number'],
  ['fp', 'False boxes', 'Boxes that belong to no object'], ['ap', 'AP (mean)', 'Over all score limits and distances'], ['position', 'Position error', 'Median, where both found the object']];

/**
 * @param {{base: string, models: {id: string, name: string}[], reference: string, selected: string, kind: string, waiting: boolean, choose: (id: string) => void, api?: Pick<SensorStateApi, 'post'>}} o
 *   models: all chosen, with the reference; waiting: a command runs, so nothing is calculated unasked
 * @returns {{el: HTMLElement, unmount: () => void, ready: Promise<void>}}
 */
export function createGroupTable(o) {
  const api = o.api || new SensorStateApi(o.base), client = `scorecard_group_${Math.random().toString(36).slice(2, 10)}`;
  const ctl = new AbortController(), others = o.models.filter((m) => m.id !== o.reference), ref = /** @type {{id: string, name: string}} */ (o.models.find((m) => m.id === o.reference));
  /** @type {Map<string, {answer: any, row?: import('./compare_nights_logic.js').GroupRow | null, why: string}>} */ const got = new Map();
  const box = h('div', { class: 'mx-scroll' }), foot = h('p', { class: 'mx-foot' }), labels = h('span', { class: 'cg-dim' });
  const el = h('section', { class: 'ov-card cg-card' }, h('h3', null, `All ${o.models.length} models`, labels), box, foot);

  /** @param {string} name @param {import('./compare_nights_logic.js').Values | null} v @param {any} change @param {string} [why] */
  const cells = (name, v, change, why = '') => [h('td', { class: 'cg-name', title: name }, name),
    ...(v ? [...COLUMNS.map(([k]) => h('td', { class: 'r' }, k === 'fp' ? (v[k] === null ? '–' : v[k].toLocaleString('en-US')) : `${num(v[k])}${k === 'position' && v[k] !== null ? ' m' : ''}`)), change]
      : [h('td', { class: 'cg-dim', colspan: String(COLUMNS.length + 1) }, why || 'Calculating …')])];

  function draw() {
    const kind = commonKind([...got.values()].filter((x) => x.answer).map((x) => x.answer), o.kind);
    for (const x of got.values()) x.row = x.answer ? groupRow(x.answer, kind) : null;
    const first = [...got.values()].find((x) => x.row), rows = [...got.values()].map((x) => x.row || null);
    clear(box).append(h('table', { class: 'mx-tbl' }, h('thead', null, h('tr', null, h('th', null, 'model'), COLUMNS.map(([, label, title]) => h('th', { class: 'r', title }, label)), h('th', { class: 'r', title: 'F1 minus that of the reference' }, 'F1 change'))),
      h('tbody', null, h('tr', null, cells(`${ref.name} (reference)`, first && first.row ? first.row.reference : null, h('td', { class: 'r cg-dim' }, '–'), got.size === others.length ? 'No pair could be calculated' : '')),
        others.map((m) => {
          const x = got.get(m.id), pick = () => o.choose(m.id);
          return h('tr', { class: `go${m.id === o.selected ? ' cg-on' : ''}`, tabindex: '0', title: 'Show this one below, against the reference', onclick: pick, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') pick(); } },
            cells(m.name, x && x.row ? x.row.values : null, x && x.row ? h('td', { class: `r${x.row.better === 'b' ? ' mx-better' : ''}` }, signed(x.row.change)) : null, x ? x.why : ''));
        }))));
    const kinds = [...new Set(rows.filter(Boolean).map((r) => /** @type {import('./compare_nights_logic.js').GroupRow} */ (r).kind))].map((k) => (k === 'auto' ? 'automatic' : k));
    labels.textContent = kinds.length === 1 && kinds[0] ? ` · ${kinds[0]} labels` : '';
    foot.textContent = `Every model against the reference, on the objects both have.${kinds.length > 1 ? ` The rows use different labels (${kinds.join(', ')}): do not compare them with each other.` : ''} Click a row for the details.${unevenPairs(rows) ? ' The pairs were counted on different objects: compare each row with the reference, not with another row.' : ''}`;
  }

  /** @param {string} id */
  async function ask(id) {
    for (;;) {
      try {
        const out = await api.post('metrics/run', { text: '', runs: [o.reference, id], score: null, distance: 2, any_class: false, by: 'class', label_kind: '', sensor_set: '', client }, ctl.signal);
        return { answer: out.answer, why: 'No comparison in the answer' };
      } catch (err) {
        if (ctl.signal.aborted || isAbortError(err)) throw err;
        const e = /** @type {any} */ (err);
        if (e.code === 'busy') { await new Promise((done) => setTimeout(done, BUSY_MS)); if (ctl.signal.aborted) throw err; continue; }   // the numbers of the page are calculated first
        return { answer: null, why: ['ranges_differ', 'areas_differ'].includes(e.code) ? 'Must be matched again first (CPU only): click here, the button is below' : refusal(e, '').message };
      }
    }
  }

  async function run() {
    draw();
    for (const m of others) {
      try { got.set(m.id, await ask(m.id)); } catch { return; }      // the page was left
      draw();
    }
  }
  let ready = Promise.resolve();
  if (o.waiting) box.append(h('button', { class: 'btn', type: 'button', onclick: () => { ready = run(); } }, 'Calculate now')); else ready = run();
  return { el, get ready() { return ready; }, unmount() { ctl.abort(); void api.post('metrics/cancel', { client }).catch(() => {}); } };
}
