// @ts-check
/** Sensor Player box card: the scan table (used / unused points per scan age and radar role). Pure logic: player_scans_logic.js. */
import { h } from '../../core/util.js';
import { scanAgeRows, SCAN_LABEL } from './player_scans_logic.js';

/** @param {any} support box `scan_support` of one radar sensor @returns {HTMLElement | null} */
export function scanTable(support) {
  const t = scanAgeRows(support);
  if (!t.rows.length) return null;
  const sc = (/** @type {any} */ x) => (x === undefined ? '' : String(x));
  const head = h('tr', null, h('th', { title: '0 = newest scan of the sensor (delta_t rank, latency ignored)' }, 'scan age'),
    ...t.roles.map((r) => h('th', { title: `scans available: ${sc(t.available[String(r)])}, eligible after the latency cut: ${sc(t.eligible[String(r)])}` }, `role ${r}`)));
  const body = t.rows.map((r) => h('tr', null, h('td', null, String(r.age)),
    ...r.cells.map((c) => h('td', { title: c ? `${c.used} used / ${c.unused} not used` : '' }, c ? `${c.used} / ${c.unused}` : ''))));
  return h('div', null, h('table', { class: 'tbl compact num-right player-scan-table', 'aria-label': 'Radar points per scan age and sensor' },
    h('thead', null, head), h('tbody', null, ...body)),
    h('div', { class: 'dim player-fp-note' }, `cells: used / not used (${SCAN_LABEL})`));
}
