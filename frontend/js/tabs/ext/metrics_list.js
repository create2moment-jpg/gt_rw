// @ts-check
/**
 * The objects behind the numbers: missed ones, false boxes, pairs at the edge of the selection, found ones. Loaded when a kind is opened, sorted and
 * paged here (the module gives at most 200 rows and says how many there are). A row opens in the Sensor Player.
 */
import { h, isAbortError } from '../../core/util.js';
import { segmented } from '../../components/ui.js';
import { PAGE, WHY, num, refusal, sortList } from './metrics_logic.js';

/** @type {Record<string, [string, string][]>} column, title; per kind of list */
const COLUMNS = {
  misses: [['class', 'class'], ['distance_m', 'distance'], ['why', 'why missed'], ['score', 'score of its box'], ['recording_key', 'recording'], ['frame_index', 'frame']],
  false: [['class', 'class'], ['distance_m', 'distance'], ['score', 'score'], ['recording_key', 'recording'], ['frame_index', 'frame']],
  hits: [['class', 'class'], ['distance_m', 'distance'], ['score', 'score'], ['position_error_m', 'position error'], ['recording_key', 'recording'], ['frame_index', 'frame']],
  edge: [['class', 'class'], ['distance_m', 'distance'], ['edge', 'where'], ['score', 'score'], ['position_error_m', 'position error'], ['recording_key', 'recording'], ['frame_index', 'frame']],
};
/** The most telling order: near misses and sure false boxes first. @type {Record<string, [string, number]>} */
const FIRST = { misses: ['distance_m', 1], false: ['score', -1], hits: ['position_error_m', -1], edge: ['distance_m', 1] };
const RIGHT = new Set(['distance_m', 'score', 'position_error_m', 'frame_index']);
/** The lists of one cause of `why`: what decided is a column of its own. @type {Record<string, [string, string][]>} */
const FINE_COLUMNS = {
  misses: [['class', 'class'], ['distance_m', 'distance'], ['why', 'why missed'], ['detail', 'what decided'], ['recording_key', 'recording'], ['frame_index', 'frame']],
  false: [['class', 'class'], ['distance_m', 'distance'], ['why', 'why false'], ['detail', 'what decided'], ['score', 'score'], ['recording_key', 'recording'], ['frame_index', 'frame']],
};

export class ResultList {
  /**
   * @param {{st: any, ask: (doc: any, signal: AbortSignal) => Promise<any>, open: (row: any, what: string) => void, changed: () => void, fine?: () => boolean, askFine?: (id: string, swap: boolean, signal: AbortSignal) => Promise<any>, label?: (id: string) => {label: string, hint: string} | null}} o
   *   st: what the view remembers (list, why, run, page, sort, seen: the row opened last). fine / askFine / label: the finer split of `why`; when `fine()` is true a
   *   reason that is clicked is listed by the module of `why` (the same causes as the card), otherwise by the coarse reason of the list itself
   */
  constructor(o) {
    this.o = o;
    /** @type {any} */ this.doc = null;
    this.error = '';
    /** @type {AbortController | null} */ this.ctl = null;
    /** @type {any} the list of the open cause, from `why` */ this.fineDoc = null;
    this.fineKey = '';
    this.fineError = '';
    /** @type {AbortController | null} */ this.fineCtl = null;
  }

  stop() { if (this.ctl) this.ctl.abort(); this.ctl = null; if (this.fineCtl) this.fineCtl.abort(); this.fineCtl = null; }

  loading() { return !!this.ctl || !!this.fineCtl; }

  /** Is the open reason listed by `why`? */
  useFine() { return !!this.o.st.why && !!this.o.fine && !!this.o.askFine && this.o.fine(); }

  /** Open a kind of list; a reason limits the missed ones. @param {string} kind @param {string} [why] */
  show(kind, why = '') {
    const { st } = this.o, same = st.list === kind && (this.doc || this.ctl);
    st.list = kind;
    st.why = why;
    st.page = 0;
    if (!same) { st.sort = FIRST[kind]; this.load(); }
    this.loadFine();
  }

  /** The answer changed: the open list follows. */
  renew() { this.doc = null; this.fineDoc = null; this.fineKey = ''; if (this.o.st.list) { this.load(); this.loadFine(); } }

  /** The objects of the open cause (or group), asked from `why`; once for the same cause and run. */
  async loadFine() {
    const { st } = this.o;
    if (!this.useFine()) { if (this.fineCtl) this.fineCtl.abort(); this.fineCtl = null; this.fineDoc = null; this.fineKey = ''; return; }
    const key = `${st.list}|${st.why}|${this.swapped()}`;
    if (key === this.fineKey && (this.fineDoc || this.fineCtl)) return;
    if (this.fineCtl) this.fineCtl.abort();
    const ctl = (this.fineCtl = new AbortController());
    this.fineKey = key;
    this.fineDoc = null;
    this.fineError = '';
    try {
      const got = await /** @type {NonNullable<typeof this.o.askFine>} */ (this.o.askFine)(st.why, this.swapped(), ctl.signal);
      if (ctl.signal.aborted) return;
      this.fineDoc = got;
    } catch (err) {
      if (isAbortError(err) || ctl.signal.aborted) return;
      this.fineError = refusal(/** @type {any} */ (err), '').message;
    }
    this.fineCtl = null;
    this.o.changed();
  }

  async load() {
    this.stop();
    const ctl = (this.ctl = new AbortController()), { st } = this.o;
    this.doc = null;
    this.error = '';
    if (this.useFine()) { this.ctl = null; return; }                           // the module of `why` lists this one
    try {
      const got = await this.o.ask({ list: st.list, ...(this.swapped() ? { swap: true } : {}) }, ctl.signal);
      if (ctl.signal.aborted) return;
      this.doc = got.answer.list;
    } catch (err) {
      if (isAbortError(err) || ctl.signal.aborted) return;
      this.error = refusal(/** @type {any} */ (err), '').message;
    }
    this.ctl = null;
    this.o.changed();
  }

  /** The module lists the first run; for run B the two are given the other way round. */
  swapped() { return !!this.o.st.b && this.o.st.run === 'b'; }

  /** @param {any} doc the answer the numbers come from */
  card(doc) {
    const { st } = this.o, a = doc.answers.find((/** @type {any} */ x) => x.run === (this.swapped() ? 1 : 0)) || doc.answers[0], c = a.counts, e = a.edge;
    const kinds = [{ value: 'misses', label: `Missed ${c.fn}` }, ...(c.fp === null ? [] : [{ value: 'false', label: `False boxes ${c.fp}` }]), { value: 'edge', label: `At the edge ${e.found_box_outside + e.box_inside_object_outside + e.box_inside_object_unknown}` }, { value: 'hits', label: `Found ${c.tp}` }];
    const pick = (/** @type {string} */ v) => { if (v === st.list) { st.list = st.why = ''; this.stop(); } else this.show(v); this.o.changed(); };
    return h('section', { class: 'mx-card mx-list' }, h('h3', null, 'Look at them', segmented(kinds, st.list, pick, 'Which objects'),
      st.b ? segmented([{ value: 'a', label: 'of A' }, { value: 'b', label: 'of B' }], st.run, (v) => { st.run = v; if (st.list) this.load(); this.o.changed(); }, 'Of which run') : null, st.list ? null : h('small', null, 'a row opens in the player')), st.list ? this.table() : null);
  }

  table() {
    const { st } = this.o;
    const fine = this.useFine();
    if (fine && this.fineError) return h('div', { class: 'mx-row', role: 'alert' }, this.fineError, h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { this.fineKey = ''; this.loadFine(); this.o.changed(); } }, 'Try again'));
    if (fine && !this.fineDoc) return h('p', { class: 'mx-foot', role: 'status' }, 'Loading …');
    if (!fine && this.error) return h('div', { class: 'mx-row', role: 'alert' }, this.error, h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { this.load(); this.o.changed(); } }, 'Try again'));
    if (!fine && !this.doc) return h('p', { class: 'mx-foot', role: 'status' }, 'Loading …');
    const src = fine ? this.fineDoc : this.doc;
    const named = (/** @type {any} */ r) => ({ ...r, why_title: (this.o.label && this.o.label(r.why) || { label: '' }).label });
    const all = fine ? src.rows.map(named) : src.rows.filter((/** @type {any} */ r) => !st.why || r.why === st.why), rows = sortList(all, st.sort[0], st.sort[1]);
    if (!rows.length) return h('p', { class: 'mx-foot' }, src.truncated ? 'None among the first 200.' : 'None.');
    st.page = Math.min(st.page, Math.floor((rows.length - 1) / PAGE));
    const from = st.page * PAGE, cols = fine ? FINE_COLUMNS[st.list] : COLUMNS[st.list], why = fine ? (this.o.label ? this.o.label(st.why) : null) : WHY.find((w) => w.id === st.why);
    const go = (/** @type {number} */ d) => () => { st.page += d; this.o.changed(); };
    const head = (/** @type {[string, string]} */ [k, t]) => h('th', { class: RIGHT.has(k) ? 'r' : '', 'aria-sort': st.sort[0] === k ? (st.sort[1] > 0 ? 'ascending' : 'descending') : 'none' },
      h('button', { type: 'button', onclick: () => { st.sort = [k, st.sort[0] === k ? -st.sort[1] : 1]; st.page = 0; this.o.changed(); } }, t, st.sort[0] === k ? (st.sort[1] > 0 ? ' ▴' : ' ▾') : ''));
    return h('div', null,
      why ? h('p', { class: 'mx-foot', style: 'margin:0 0 6px' }, `Only: ${why.label}. ${why.hint} `, h('button', { class: 'mx-link', type: 'button', onclick: () => { st.why = ''; this.o.changed(); } }, 'Show all')) : null,
      h('div', { class: 'mx-scroll' }, h('table', { class: 'mx-tbl' }, h('thead', null, h('tr', null, cols.map(head))),
        h('tbody', null, rows.slice(from, from + PAGE).map((r) => {
          const id = r.object_key || r.prediction_key, open = () => { st.seen = id; this.o.open(r, st.list); };
          return h('tr', { class: `go${id === st.seen ? ' last' : ''}`, tabindex: '0', title: 'Open in the player', onclick: open, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') open(); } },
            cols.map(([k]) => h('td', { class: RIGHT.has(k) ? 'r' : '', title: k === 'recording_key' ? r[k] : k === 'detail' ? r[k] : null }, cellText(k, r[k], r))));
        })))),
      h('div', { class: 'mx-row', style: 'margin-top:8px' }, h('span', { class: 'mx-field' }, `${from + 1} to ${Math.min(rows.length, from + PAGE)} of ${rows.length}`),
        rows.length > PAGE ? [h('button', { class: 'btn btn-sm', type: 'button', disabled: !st.page, onclick: go(-1) }, 'Previous'), h('button', { class: 'btn btn-sm', type: 'button', disabled: from + PAGE >= rows.length, onclick: go(1) }, 'Next')] : null,
        src.truncated ? h('span', { class: 'mx-field' }, `These are the first ${src.rows.length} of ${src.total}. Narrow the condition to see others, for example with a class or a recording.`) : null));
  }
}

/** @param {string} col @param {any} v @param {any} [row] */
function cellText(col, v, row) {
  if (v === null || v === undefined || v === '') return '–';
  if (col === 'distance_m') return `${num(v, 1)} m`;
  if (col === 'position_error_m') return `${num(v)} m`;
  if (col === 'score') return num(v);
  if (col === 'why') return (row && row.why_title) || (WHY.find((w) => w.id === v) || { label: v }).label;
  if (col === 'recording_key') return `${v.slice(0, 10)}…`;
  return String(v);
}
