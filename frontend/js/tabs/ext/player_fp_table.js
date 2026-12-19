// @ts-check
/**
 * Sensor Player: "Point statistics per box" card with a detection / GT toggle, a status column (TP / FP / below; GT:
 * matched / FN), sortable columns (FP first by default), a status filter, row click = select, and a compare row (the
 * selected detection against the median of the TP boxes of its class in the frame). Notes say why a column is empty
 * (GT without velocity, lidar without resolution in the manifest). Backend: .../frames/{seq}/{i}/boxes?kind=gt|det.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, segmented, selectEl, errorBox } from '../../components/ui.js';
import { DataTable } from '../../components/DataTable.js';
import { applyPick } from '../_shared.js';
import { fmtField } from './player_logic.js';
import { tableKind, tableRows, isLabelled, filterByStatus, compareRow, emptyColumnNotes } from './player_fp_logic.js';

const API = '/api/x/player';
const enc = encodeURIComponent;

/** @param {any} v @param {any} [d] */
const num = (v, d) => (v === null || v === undefined ? '—' : fmtField(v, d));

export class BoxesTable {
  /**
   * @param {{ctx: import('../registry.js').AppContext, ts: any, host: HTMLElement, bundle: () => any, sensors: () => any[], onPick: (kind: 'gt' | 'det') => void}} o
   */
  constructor(o) {
    this.o = o;
    o.ts.fpTable = o.ts.fpTable || { kind: null, status: 'all' };
    /** @type {AbortController | null} */
    this.ctl = null;
    /** @type {DataTable<any> | null} */
    this.table = null;
    this.key = '';
    /** @type {{rows: any[], kind: 'gt' | 'det', raw: any} | null} */
    this.data = null;
  }

  destroy() {
    if (this.ctl) this.ctl.abort();
    if (this.table) this.table.destroy();
  }

  /** The kind on screen (user's toggle, else by selection). @returns {'gt' | 'det'} */
  kind() {
    const b = this.o.bundle();
    return tableKind(this.o.ts.fpTable.kind, this.o.ctx.store.getState(), b ? (b.frame.gt || []).length : 0, this.o.ts.lastPick);
  }

  /** Reload when the frame / kind / thresholds changed, else only move the row highlight and the compare row. */
  refresh() {
    const b = this.o.bundle();
    const { host } = this.o;
    if (!b) { clear(host); return; }
    const s = this.o.ctx.store.getState();
    const kind = this.kind();
    const key = `${b.run}|${b.seq}|${b.index}|${kind}|${s.filters.scoreThr}|${s.filters.distThr}`;
    if (key === this.key && this.data) { this.render(); return; }
    this.key = key;
    if (this.ctl) this.ctl.abort();
    const ctl = this.ctl = new AbortController();
    this.o.ctx.client.get(`${API}/runs/${enc(b.run)}/frames/${enc(b.seq)}/${b.index}/boxes`, { kind, min_score: s.filters.scoreThr }, { signal: ctl.signal, as: 'json', cache: true })
      .then((raw) => {
        if (this.o.bundle() !== b) return;
        this.data = { rows: tableRows(raw.rows, b.fi, kind, isLabelled(b)), kind, raw };
        this.render();
      })
      .catch((err) => {
        if (isAbortError(err)) return;
        this.key = '';
        clear(host);
        host.append(errorBox(err, () => this.refresh()));
      });
  }

  render() {
    const { host, ts, ctx } = this.o;
    const d = this.data;
    const b = this.o.bundle();
    if (!d || !b) return;
    const s = ctx.store.getState();
    const selId = d.kind === 'det' ? s.selectedDet : s.selectedGt;
    if (this.table) { this.table.destroy(); this.table = null; }
    clear(host);
    const labelled = isLabelled(b);        // no GT in the run: no TP / FP status, no status column, rows by score
    const statuses = d.kind === 'det' ? ['all', 'FP', 'TP', 'BELOW'] : ['all', 'FN', 'TP', 'IGNORED'];
    if (!statuses.includes(ts.fpTable.status)) ts.fpTable.status = 'all';
    const hasGt = (b.frame.gt || []).length > 0;
    const toggle = segmented([{ value: 'det', label: 'detections' }, { value: 'gt', label: 'GT', title: hasGt ? 'ground-truth boxes' : 'no GT in this frame' }], d.kind,
      (v) => { ts.fpTable.kind = v; this.refresh(); }, 'Boxes table kind');
    const statusSel = !labelled ? null : selectEl(statuses.map((x) => ({ value: x, label: x === 'all' ? 'all statuses' : x })), ts.fpTable.status, (v) => { ts.fpTable.status = v; this.render(); }, { title: 'status filter', 'aria-label': 'status filter' });
    const rows = labelled ? filterByStatus(d.rows, ts.fpTable.status) : d.rows;
    const wrap = h('div', { class: 'player-fp-table', style: `height:${Math.min(320, 64 + 24 * Math.max(3, rows.length))}px` });
    const col = (/** @type {string} */ key, /** @type {string} */ label, /** @type {number} */ width, /** @type {any} */ x = {}) => ({ key, label, width, align: /** @type {'right'} */ ('right'), format: (/** @type {any} */ v) => num(v), ...x });
    /** @type {DataTable<any>} */
    const table = new DataTable(wrap, {
      columns: [
        col('id', 'id', 44),
        { key: 'class_name', label: 'class', width: 104 },
        ...(!labelled ? [] : [{ key: 'status', label: 'status', width: 70, value: (/** @type {any} */ r) => r.rank, title: d.kind === 'det' ? 'TP / FP / BELOW (score threshold); sorted FP first' : 'matched (TP) / FN',
          render: (/** @type {any} */ r) => h('span', { class: `st st-${String(r.status).toLowerCase()}` }, r.status) }]),
        col('score', 'score', 54, { format: (/** @type {any} */ v) => (v === null || v === undefined ? '' : fmtField(v)) }),
        col('range_m', 'range m', 62),
        col('speed_mps', 'speed', 54, { title: 'needs a velocity on the box (GT of real runs has none)' }),
        col('radar_points', 'radar', 50), col('radar_points_raw_gate', 'raw gate', 70),
        col('radar_used_pts', 'used', 50, { title: "radar points that pass the model's scan / validity filter (grid crop and voxel caps not replicated)" }),
        col('used_share', 'used %', 62, { format: (/** @type {any} */ v) => (v === null || v === undefined ? '—' : `${Math.round(v * 100)}%`), title: 'share of the box radar points that pass the model scan filter' }),
        col('lidar_points', 'lidar', 50),
        col('lidar_points_expected', 'expected', 72, { title: 'needs the lidar resolution in the manifest' }),
        col('lidar_observed_ratio', 'obs/exp', 58),
        col('rcs_max', 'RCS max', 62),
        col('doppler_consistent_frac', 'Doppler ok', 88, { format: (/** @type {any} */ v) => (v === null || v === undefined ? '—' : `${Math.round(v * 100)}%`), title: 'needs a box velocity' }),
        { key: 'nHints', label: 'hints', width: 'minmax(80px, 1fr)', align: /** @type {'left'} */ ('left'), render: (/** @type {any} */ r) => h('span', { title: (r.hints || []).join('\n') }, r.nHints ? `${r.nHints}: ${r.hints.slice(0, 2).join(', ')}${r.nHints > 2 ? '…' : ''}` : '') },
      ],
      getId: (/** @type {any} */ r) => r.id,
      sort: labelled ? { key: 'status', dir: 1 } : { key: 'score', dir: -1 },
      searchPlaceholder: 'class / id…',
      toolbar: statusSel ? [toggle, statusSel] : [toggle],
      ariaLabel: `Point statistics per ${d.kind === 'det' ? 'detection' : 'GT box'}`,
      emptyText: 'No boxes with this status',
      onSelect: (/** @type {any} */ r) => { this.o.onPick(d.kind); applyPick(ctx, b, { type: d.kind, id: r.id }); },
    });
    table.setRows(rows);
    table.setSelected(selId, { scroll: true });
    this.table = table;
    const notes = emptyColumnNotes(d.rows, d.kind, this.o.sensors());
    const cmp = labelled && d.kind === 'det' && selId !== null ? this.compare(d.rows, selId) : null;
    host.append(card(d.kind === 'gt' ? 'Point statistics per GT box' : `Point statistics per detection${hasGt ? '' : ' (no GT in this frame)'}`,
      h('div', null, cmp, wrap, ...notes.map((n) => h('div', { class: 'dim player-fp-note' }, n))),
      { kind: 'observation', subtitle: `${rows.length} of ${d.rows.length} boxes · hints are hypotheses` }));
  }

  /** Compare row of the selected detection (null when it is not in the table). @param {any[]} rows @param {number} id */
  compare(rows, id) {
    const c = compareRow(rows, id);
    if (!c) return null;
    if (!c.n) return h('div', { class: 'dim player-fp-note' }, `Compare: no TP ${c.class_name ?? ''} box in this frame to compare with.`);
    const show = (/** @type {any} */ x, /** @type {string} */ k) => (x === null ? '—' : k === 'doppler_consistent_frac' || k === 'used_share' ? `${Math.round(x * 100)}%` : fmtField(x));
    return h('table', { class: 'tbl compact num-right player-fp-compare', 'aria-label': 'Selected detection against the TP median' },
      h('thead', null, h('tr', null, h('th', null, `det ${c.id} (${c.status}) vs median of ${c.n} TP ${c.class_name ?? ''}`), ...c.cells.map((x) => h('th', null, x.label)))),
      h('tbody', null,
        h('tr', null, h('td', null, 'selected'), ...c.cells.map((x) => h('td', { class: x.flag ? 'player-fp-low' : '', title: x.flag ? 'clearly lower than the TP median' : '' }, show(x.selected, x.key)))),
        h('tr', null, h('td', null, 'TP median'), ...c.cells.map((x) => h('td', null, show(x.median, x.key))))));
  }
}
