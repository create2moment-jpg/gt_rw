// @ts-check
/**
 * Sensor Player, radar scan columns: pure logic (no DOM). Backend: the derived radar fields `scan_age` and `model_used` and the
 * box statistics `sensors.<radar>.scan_support` (backend/gtdebug_backend/radar_scans). Tested in tests/frontend/test_player_scans.js.
 *
 * `model_used` = the point passes the model's radar scan / validity filter (SCAN_LABEL); the grid crop and the voxel point caps
 * of the voxelizer are not replicated, so a point marked used can still be dropped later.
 */

export const MODEL_USED = 'model_used';
export const SCAN_AGE = 'scan_age';
export const SCAN_LABEL = "passes the model's radar scan / validity filter (grid crop and voxel caps are not replicated)";

/** @typedef {{field: string, min: number | null, max: number | null}} RangeFilter */

/** Whether the tab filters already hide the points the model does not use. @param {RangeFilter[]} filters */
export function isHidingUnused(filters) {
  return (filters || []).some((f) => f.field === MODEL_USED && f.min === 1 && (f.max === 1 || f.max === null || f.max === undefined));
}

/**
 * The filter list with the "hide points the model does not use" filter (`model_used:1:1` in the where parameter) added or removed.
 * Other filters are kept as they are; a user-edited model_used filter is replaced by the standard one when hiding is switched on.
 * @param {RangeFilter[]} filters @param {boolean} hide
 * @returns {RangeFilter[]}
 */
export function hideUnusedWhere(filters, hide) {
  const rest = (filters || []).filter((f) => f.field !== MODEL_USED);
  return hide ? [...rest, { field: MODEL_USED, min: 1, max: 1 }] : rest;
}

/** Whether any sensor offers the column (the toggle is shown only then). @param {Array<{available?: string[], columns?: string[]}>} headers */
export function offersModelUsed(headers) {
  return (headers || []).some((h) => ((h && (h.available || h.columns)) || []).includes(MODEL_USED));
}

/**
 * State of the "hide points the model does not use" toggle: shown when a sensor offers the column, disabled (with the reason)
 * when the filter could not be evaluated there (`scan_status` of the points header), because model_used is NaN then.
 * @param {Array<{available?: string[], columns?: string[], scan_status?: string | null}>} headers
 * @returns {{show: boolean, disabled: boolean, reason: string}}
 */
export function scanToggleState(headers) {
  const hs = (headers || []).filter((h) => ((h && (h.available || h.columns)) || []).includes(MODEL_USED));
  const bad = hs.find((h) => h.scan_status);
  const evaluated = hs.some((h) => !h.scan_status);
  return { show: hs.length > 0, disabled: !!bad && !evaluated, reason: bad && bad.scan_status ? String(bad.scan_status) : '' };
}

/**
 * Where k comes from, as one line: "k = 6 (assumed (model default)), newest scans per sensor kept by the voxelizer".
 * @param {{k?: number, k_source?: string, k_note?: string | null} | null | undefined} s
 */
export function kLabel(s) {
  if (!s || typeof s.k !== 'number') return 'k unknown';
  return `k = ${s.k} (${s.k_source || 'unknown source'}), newest scans per sensor kept by the voxelizer${s.k_note ? `; ${s.k_note}` : ''}`;
}

/**
 * Rows of the scan table: one per scan age (0 = newest), one cell per sensor role with used / unused counts.
 * @param {any} s box `scan_support`
 * @returns {{roles: number[], rows: Array<{age: number, cells: Array<{role: number, used: number, unused: number} | null>, used: number, unused: number}>,
 *   available: Record<string, number>, eligible: Record<string, number>}}
 */
export function scanAgeRows(s) {
  const src = (s && s.available && Array.isArray(s.rows)) ? s.rows : [];
  const roles = [...new Set(src.map((/** @type {any} */ r) => Number(r.role)))].sort((a, b) => a - b);
  const ages = [...new Set(src.map((/** @type {any} */ r) => Number(r.scan_age)))].sort((a, b) => a - b);
  const rows = ages.map((age) => {
    const cells = roles.map((role) => {
      const hit = src.find((/** @type {any} */ r) => Number(r.scan_age) === age && Number(r.role) === role);
      return hit ? { role, used: Number(hit.used) || 0, unused: Number(hit.unused) || 0 } : null;
    });
    return { age, cells, used: cells.reduce((a, c) => a + (c ? c.used : 0), 0), unused: cells.reduce((a, c) => a + (c ? c.unused : 0), 0) };
  });
  return { roles, rows, available: (s && s.scans_per_role) || {}, eligible: (s && s.eligible_per_role) || {} };
}

/** @param {number | null | undefined} v */
const pct = (v) => (typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(0)}%` : '—');

/**
 * Summary lines of the box card (label, value) for one radar sensor; an unavailable analysis says why instead of showing zeros.
 * @param {any} s box `scan_support` (null / undefined when the analysis is switched off)
 * @returns {Array<[string, string]>}
 */
export function scanSummaryRows(s) {
  if (!s) return [['model scan filter', 'off (setting radar_scans.enabled)']];
  /** @type {Array<[string, string]>} */
  const rows = [];
  if (s.used === null || s.used === undefined) rows.push(['model scan filter', `unavailable${s.status ? `: ${s.status}` : ''}`]);
  else rows.push(['model uses', `${s.used} of ${s.used + s.unused} points (${pct(s.used_share)}) — ${SCAN_LABEL}`]);
  if (s.status && s.used !== null && s.used !== undefined) rows.push(['scan filter note', String(s.status)]);
  if (s.fresh_share !== null && s.fresh_share !== undefined) rows.push([`fresh (age ≤ ${s.fresh_max_age}) / old (age ≥ ${s.old_min_age})`, `${pct(s.fresh_share)} / ${pct(s.old_share)}`]);
  rows.push(['accumulation', kLabel(s)]);
  if (s.gen !== null && s.gen !== undefined) rows.push(['generation / latency', `${s.gen} / ${typeof s.latency_s === 'number' ? s.latency_s.toFixed(3) : '—'} s`]);
  return rows;
}
