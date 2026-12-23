// @ts-check
/**
 * Table of the stored objects under the views of the Sensor Player: this frame, this recording (both from the facts already loaded) or
 * all recordings of the store (filtered, sorted and paged by the backend). One filter state is shared with the legend and the views.
 * Click or Enter selects the object and jumps to its frame; a row of another recording opens that recording.
 */
import { h, clear, isAbortError, debounce } from '../../core/util.js';
import { segmented } from '../../components/ui.js';
import { errorText, formatCell, keyStep, moveIndex, nextSort, rowObject, rowsQuery, unknownReason, PAGE_SIZE } from './sensor_state_logic.js';
import { MODES, PALETTE, UNKNOWN_COLOR, UNKNOWN_ID, activeFilters, boxLook, onExtension, passes, sortRows } from './sensor_state_model.js';
import { patchRegion } from './sensor_state_patch.js';
import { factMeaning, fullName, plainValue, laneText } from './sensor_state_facts.js';

/** @typedef {import('./sensor_state_model.js').Row} Row */

/** Columns, those the store has. The mode gives the coloured mark of a fact. @type {{name: string, mode?: string, digits?: number, head?: string}[]} */
const COLUMNS = [
  { name: 'frame_index' }, { name: 'class' }, { name: 'track_id' }, { name: 'distance_m', digits: 1 }, { name: 'speed_m_s', digits: 1 }, { name: 'camera_visibility', mode: 'visibility' },
  { name: 'hidden_by_traffic_share', digits: 2, head: 'covered' }, { name: 'road_place', mode: 'road' }, { name: 'direction', mode: 'direction' }, { name: 'seen_by', mode: 'seen_by' },
  { name: 'radar_points' }, { name: 'lidar_points' }, { name: 'in_ego_path', mode: 'in_path' },
];

/** The line next to the scope: all recordings is always as built, so say so while a set is chosen. @param {string} scope @param {string} [set] */
export function scopeNote(scope, set) {
  return scope === 'all' && set ? 'values as built; for a sensor set use Weak spots & queries' : '';
}

export class ObjectTable {
  /**
   * @param {HTMLElement} host
   * @param {{ctx: any, api: any, st: any, theme: () => 'dark' | 'light', modes: () => import('./sensor_state_model.js').Mode[], env: () => any, selectKey: (k: string) => void,
   *   seek: (stored: number, k: string) => void, open: (row: Row) => void, filtersChanged: () => void, close: () => void}} o
   */
  constructor(host, o) {
    this.o = o;
    this.ts = o.st.tableState;
    this.ts.scope = this.ts.scope ?? 'recording';
    this.ts.sort = this.ts.sort ?? '';
    this.ts.dir = this.ts.dir ?? 'asc';
    this.offset = 0;
    this.head = h('div', { class: 'ss-table-head' });
    this.scroll = h('div', { class: 'ss-table-scroll', tabindex: '0', 'aria-label': 'Objects: arrow keys move, Enter opens' });
    this.scroll.addEventListener('keydown', (e) => this.onKey(e));
    host.append(this.head, this.scroll);
    /** @type {Row[]} */
    this.rows = [];
    this.total = 0;
    this.cursor = -1;
    this.sig = '';
    /** the page of 'all recordings': idle (no request), loading, ok, or error @type {'idle' | 'loading' | 'ok' | 'error'} */
    this.state = 'idle';
    this.error = '';
    this.shown = '';                                    // the selected object the table last scrolled to
    /** @type {AbortController | null} */
    this.ctl = null;
    this.classes = /** @type {string[]} */ ([]);
    this.later = debounce(() => this.o.filtersChanged(), 250);
  }

  destroy() { if (this.ctl) this.ctl.abort(); this.later.cancel(); }

  columns() {
    const e = this.o.env();
    const have = new Set((e.cols ? e.cols.columns : []).map((/** @type {any} */ c) => c.name));
    return COLUMNS.filter((c) => have.has(c.name));
  }

  render() {
    const e = this.o.env();
    if (!e.facts || !e.link) return;
    const filters = activeFilters(this.o.st.filters, this.o.modes());
    const sig = JSON.stringify([this.ts.scope === 'all' ? '' : e.sensorSet || '', this.ts.scope, filters, this.ts.sort, this.ts.dir, this.ts.scope === 'all' ? '' : e.link.recording_key, this.ts.scope === 'frame' && e.cur ? e.cur.at : '']);
    if (sig !== this.sig) { this.offset = 0; this.cursor = -1; }
    const changed = sig !== this.sig;
    this.sig = sig;
    if (this.ts.scope === 'all') {
      // other filters or sorting: the rows and the total on screen belong to the old ones and go at once; a failed request is shown, not repeated by every redraw
      if (changed) { this.rows = []; this.total = 0; this.state = 'idle'; this.error = ''; }
      if (this.state === 'idle') this.fetchPage(filters); else this.renderRows();
      this.renderHead();
      return;
    }
    if (this.ctl) this.ctl.abort();
    this.state = 'idle';
    this.error = '';
    const src = /** @type {Row[]} */ (this.ts.scope === 'frame' ? (e.cur ? e.cur.rows : []) : e.facts.rows);
    const rows = sortRows(src.filter((r) => filters.every((f) => passes(r, f))), this.ts.sort, this.ts.dir);
    this.total = rows.length;
    const sel = this.selected(), at = sel && (changed || sel !== this.shown) ? rows.findIndex((r) => r.object_key === sel) : -1;
    if (at >= 0) this.offset = Math.floor(at / PAGE_SIZE) * PAGE_SIZE;
    this.rows = rows.slice(this.offset, this.offset + PAGE_SIZE);
    this.renderHead();
    this.renderRows();
    if (at >= 0) this.reveal('tr.on', true);
    this.shown = sel;
  }

  /** @param {import('./sensor_state_model.js').Filter[]} filters */
  async fetchPage(filters) {
    if (this.ctl) this.ctl.abort();
    const ctl = (this.ctl = new AbortController());
    this.state = 'loading';
    this.error = '';
    const cols = [...new Set([...this.columns().map((c) => c.name), 'lane_rel', 'path_beyond_m'])].filter((c) => this.o.env().cols.columns.some((/** @type {any} */ x) => x.name === c));
    try {
      const d = await this.o.api.rows(rowsQuery({ cols, filters, sort: this.ts.sort, dir: this.ts.dir, offset: this.offset }), ctl.signal)      // all recordings: never a sensor set, the values are as built;
      if (ctl.signal.aborted) return;
      this.rows = d.rows.map((/** @type {any[]} */ r) => rowObject(d.columns, r));
      this.total = d.total;
      this.state = 'ok';
      this.renderHead();
      this.renderRows();
    } catch (err) {
      if (isAbortError(err) || ctl.signal.aborted) return;
      this.rows = [];
      this.total = 0;
      this.state = 'error';
      this.error = errorText(err);
      this.renderHead();
      this.renderRows();
    }
  }

  // ------------------------------------------------------------------ head: scope, filters, pages
  renderHead() {
    const { st } = this.o, e = this.o.env(), modes = this.o.modes();
    const f = st.filters;
    const facet = (/** @type {string} */ id, /** @type {string} */ label, /** @type {{value: string, label: string}[]} */ opts) => {
      const s = /** @type {HTMLSelectElement} */ (h('select', { class: `select ss-facet${f.facets[id] ? ' set' : ''}`, 'aria-label': `Filter: ${label}`, onchange: () => { f.facets[id] = s.value; this.o.filtersChanged(); } },
        h('option', { value: '' }, label), opts.map((o) => h('option', { value: o.value }, o.label))));
      s.value = f.facets[id] || '';
      return s;
    };
    const classes = [...new Set(e.facts.rows.map((/** @type {Row} */ r) => r.class).filter(Boolean))].sort();
    if (f.facets.class && !classes.includes(f.facets.class)) classes.push(f.facets.class);
    const numbers = e.cols.columns.filter((/** @type {any} */ c) => (c.type === 'real' || c.type === 'int') && (c.name === f.range.column || e.facts.columns.has(c.name)) && !/^(x|y|z)_m$/.test(c.name));
    const range = /** @type {HTMLSelectElement} */ (h('select', { class: 'select ss-facet', 'aria-label': 'Filter by a number', onchange: () => { f.range = { column: range.value, min: '', max: '' }; this.o.filtersChanged(); } },
      numbers.map((/** @type {any} */ c) => h('option', { value: c.name }, `${fullName(c.name, c.group)}${c.unit ? ` (${c.unit})` : ''}`))));
    range.value = f.range.column;
    const num = (/** @type {'min' | 'max'} */ k) => {
      const i = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num ss-num', step: 'any', placeholder: k, value: f.range[k], 'aria-label': `${f.range.column} ${k}` }));
      i.addEventListener('input', () => { f.range[k] = i.value; this.later(); });
      i.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { this.later.flush(); i.blur(); } });
      return i;
    };
    this.pages = h('span', { class: 'ss-pages' });
    const kids = [
      segmented([{ value: 'frame', label: 'This frame' }, { value: 'recording', label: 'This recording' }, { value: 'all', label: 'All recordings', title: 'Every recording of the store, with the same filters' }], this.ts.scope,
        (v) => { this.ts.scope = v; this.rows = []; this.shown = ''; this.render(); }, 'Objects of'),
      scopeNote(this.ts.scope, e.sensorSet) ? h('span', { class: 'dim ss-scopenote', role: 'status' }, scopeNote(this.ts.scope, e.sensorSet)) : null,
      h('span', { class: 'spacer' }), this.pages,
      h('button', { class: 'btn btn-icon', type: 'button', title: 'Close the table (key o)', 'aria-label': 'Close the table', onclick: () => this.o.close() }, '✕'),
      h('span', { class: 'ss-filters' }, facet('class', 'any class', classes.map((c) => ({ value: c, label: c }))),
        MODES.filter((m) => modes.includes(m)).map((m) => facet(m.id, m.label.toLowerCase(), [...(m.cats || []).filter((c) => !c.legacy || e.facts.rows.some((/** @type {Row} */ r) => m.cat && m.cat(r) === c.id)).map((c) => ({ value: c.id, label: c.label })), { value: UNKNOWN_ID, label: 'unknown' }])), range, num('min'), num('max'))];
    this.renderPages();
    // the elements stay while the options of the menus are the same (the header is drawn again on every frame step): an open menu and the focus survive
    const sig = [this.ts.scope, scopeNote(this.ts.scope, e.sensorSet), ...kids.filter(Boolean).flatMap((k) => Array.from(k.querySelectorAll ? k.querySelectorAll('select') : [])).map((x) => Array.from(/** @type {HTMLSelectElement} */ (x).options).map((o) => o.value).join(','))].join('|');
    patchRegion(this.head, kids.filter(Boolean), sig);
    this.pages = /** @type {HTMLElement} */ (this.head.querySelector('.ss-pages'));
  }

  renderPages() {
    if (!this.pages) return;
    clear(this.pages);
    const last = Math.min(this.total, this.offset + PAGE_SIZE);
    if (this.ts.scope === 'all' && this.state !== 'ok') { this.pages.append(h('span', { class: 'mono' }, this.state === 'loading' ? 'loading' : '—')); return; }
    this.pages.append(h('span', { class: 'mono' }, this.total ? (this.total > PAGE_SIZE ? `${this.offset + 1}–${last} of ${this.total}` : `${this.total} ${this.total === 1 ? 'object' : 'objects'}`) : 'no objects'));
    if (this.total <= PAGE_SIZE) return;
    const go = (/** @type {number} */ d) => { this.offset = Math.max(0, this.offset + d * PAGE_SIZE); this.cursor = -1; if (this.ts.scope === 'all') this.fetchPage(activeFilters(this.o.st.filters, this.o.modes())); else this.render(); };
    this.pages.append(h('button', { class: 'btn btn-icon', type: 'button', disabled: this.offset === 0, 'aria-label': 'Previous page', onclick: () => go(-1) }, '‹'),
      h('button', { class: 'btn btn-icon', type: 'button', disabled: last >= this.total, 'aria-label': 'Next page', onclick: () => go(1) }, '›'));
  }

  // ------------------------------------------------------------------ rows
  renderRows() {
    const e = this.o.env(), th = this.o.theme(), cols = this.columns(), all = this.ts.scope === 'all';
    const doc = new Map(e.cols.columns.map((/** @type {any} */ c) => [c.name, c]));
    const right = (/** @type {{name: string}} */ c) => ['int', 'real'].includes(/** @type {any} */ (doc.get(c.name)).type);
    const top = this.scroll.scrollTop;
    clear(this.scroll);
    if (all && this.state === 'error') {
      this.scroll.append(h('div', { class: 'ss-hint ss-retry', role: 'alert' }, h('span', null, this.error),
        h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { this.state = 'idle'; this.render(); } }, 'Try again')));
      return;
    }
    if (all && this.state === 'loading') { this.scroll.append(h('p', { class: 'ss-hint', role: 'status' }, 'Loading …')); return; }
    if (!this.rows.length) { this.scroll.append(h('p', { class: 'ss-hint' }, 'No object passes the filters.')); return; }
    const sel = this.selected();
    this.scroll.append(h('table', { class: 'ss-table' },
      h('thead', null, h('tr', null, all ? h('th', null, 'recording') : null, cols.map((c) => h('th', { class: right(c) ? 'r' : '', title: factMeaning(c.name, /** @type {any} */ (doc.get(c.name)).meaning), 'aria-sort': this.ts.sort === c.name ? (this.ts.dir === 'desc' ? 'descending' : 'ascending') : 'none',
        onclick: () => { Object.assign(this.ts, nextSort(this.ts, c.name)); this.render(); } }, c.head || fullName(c.name, /** @type {any} */ (doc.get(c.name)).group), h('span', { class: 'ss-sort' }, this.ts.sort === c.name ? (this.ts.dir === 'desc' ? '▾' : '▴') : ''))))),
      h('tbody', null, this.rows.map((r, i) => h('tr', { class: `${r.object_key === sel ? 'on' : ''}${i === this.cursor ? ' cursor' : ''}`, onclick: () => { this.cursor = i; this.choose(r); } },
        all ? h('td', { class: 'mono dim', title: r.recording_key }, String(r.recording_key).slice(0, 8)) : null,
        cols.map((c) => this.cell(c, r, /** @type {any} */ (doc.get(c.name)), right(c), th)))))));
    this.scroll.scrollTop = top;
  }

  /** @param {{name: string, mode?: string, digits?: number}} c @param {Row} r @param {any} doc @param {boolean} right @param {'dark' | 'light'} th */
  cell(c, r, doc, right, th) {
    const v = r[c.name];
    if (v === null || v === undefined) return h('td', { class: `ss-unknown${right ? ' r' : ''}`, title: unknownReason(doc, r) }, 'unknown');
    const text = c.name === 'track_id' ? `…${String(v).slice(-5)}` : c.name === 'road_place' && v === 'lane' ? laneText(r.lane_rel) : c.digits !== undefined ? Number(v).toFixed(c.digits) : String(plainValue(formatCell(v, doc)));
    const m = c.mode ? MODES.find((x) => x.id === c.mode) : null;
    const look = m ? boxLook(m, r, th) : null;
    return h('td', { class: right ? 'r' : '', title: c.name === 'track_id' ? String(v) : m && m.onPath && onExtension(r) ? `on the extension, ${r.path_beyond_m.toFixed(1)} m past the path we drove: a weaker estimate` : undefined }, look ? h('span', { class: `ss-swatch${look.dash ? ' dashed' : ''}`, style: `--c:${look.unknown ? UNKNOWN_COLOR[th] : look.color || PALETTE[th][0]}` }) : null, text);
  }

  selected() {
    const e = this.o.env(), s = this.o.ctx.store.getState();
    const r = e.cur && s.selectedGt !== null ? e.cur.rowOf.get(s.selectedGt) : null;
    return r ? r.object_key : '';
  }

  /** Bring a row into view inside the table only: scrollIntoView would also move the page under the views. @param {string} selector @param {boolean} middle */
  reveal(selector, middle) {
    const tr = /** @type {HTMLElement | null} */ (this.scroll.querySelector(selector));
    if (!tr) return;
    const top = tr.offsetTop, bottom = top + tr.offsetHeight, view = this.scroll.clientHeight, at = this.scroll.scrollTop;
    if (middle) this.scroll.scrollTop = top - (view - tr.offsetHeight) / 2;
    else if (top < at) this.scroll.scrollTop = top;
    else if (bottom > at + view) this.scroll.scrollTop = bottom - view;
  }

  /** @param {Row} r */
  choose(r) {
    if (this.ts.scope === 'all') this.o.open(r);
    else this.o.seek(r.frame_index, r.object_key);
  }

  /** @param {KeyboardEvent} e */
  onKey(e) {
    if (e.key === 'Enter' && this.rows[this.cursor]) { e.preventDefault(); e.stopPropagation(); this.choose(this.rows[this.cursor]); return; }
    const d = e.key.length > 1 ? keyStep(e.key) : 0;
    if (!d) return;
    e.preventDefault();
    e.stopPropagation();
    this.cursor = moveIndex(this.cursor, d, this.rows.length);
    this.renderRows();
    this.reveal('tr.cursor', false);
  }
}
