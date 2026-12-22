// @ts-check
/**
 * Sensor state: requests, cells and checks against the backend (pure, no DOM; tests/frontend/test_sensor_state.js; the colours, filters and
 * the ego path are in sensor_state_model.js).
 *  - requests: filters, sorting, paging as the backend's bound-parameter query text
 *  - cells: a missing value is "unknown" with its reason, never 0
 *  - which cameras see a box (best first), points inside a box
 *  - the claim check: stored point count against what is drawn, with the known reasons for a difference
 */
import { boxCorners3d } from '../../core/geometry.js';
import { projectCylindrical } from '../../core/geometry.js';

export const UNKNOWN = 'unknown';
export const PAGE_SIZE = 100;
/** How the store counts the points of a sensor: inside the enlarged box; lidar also in height and above the ground. */
export const COUNT_RULES = /** @type {Record<string, {column: string, z: boolean, clearance: boolean}>} */ ({
  lidar: { column: 'lidar_points', z: true, clearance: true },
  radar: { column: 'radar_points', z: false, clearance: false },
});

// ---------------------------------------------------------------------------------------------- requests

/** @typedef {{column: string, op: string, value?: string}} Filter */

/** @param {Filter} f the text the backend parses: column:op:value */
export function filterText(f) {
  return f.op === 'unknown' || f.op === 'known' ? `${f.column}:${f.op}` : `${f.column}:${f.op}:${f.value ?? ''}`;
}

/** Query entries (repeated keys allowed) of a rows request. @param {{version?: string, cols?: string[], filters?: Filter[], sort?: string, dir?: string, offset?: number, limit?: number, sensorSet?: string}} r @returns {Array<[string, string]>} */
export function rowsQuery(r) {
  /** @type {Array<[string, string]>} */ const q = [];
  if (r.version) q.push(['version', r.version]);
  if (r.cols && r.cols.length) q.push(['cols', r.cols.join(',')]);
  for (const f of r.filters || []) q.push(['f', filterText(f)]);
  if (r.sort) { q.push(['sort', r.sort]); q.push(['dir', r.dir === 'desc' ? 'desc' : 'asc']); }
  if (r.sensorSet) q.push(['sensor_set', r.sensorSet]);
  q.push(['offset', String(r.offset || 0)]);
  q.push(['limit', String(r.limit || PAGE_SIZE)]);
  return q;
}

/** Next sort state when a header is clicked: new column ascending, same column flips, a third click clears. @param {{sort?: string, dir?: string}} cur @param {string} col */
export function nextSort(cur, col) {
  if (cur.sort !== col) return { sort: col, dir: 'asc' };
  if (cur.dir === 'asc') return { sort: col, dir: 'desc' };
  return { sort: '', dir: 'asc' };
}

// ---------------------------------------------------------------------------------------------- cells

/** @typedef {{name: string, type: string, group: string, level: string, unit: string, meaning: string, unknown_share: number | null, not_computed: boolean, reason_column: string | null, default?: boolean, hidden?: boolean}} ColumnDoc */

/** @param {any} v @param {ColumnDoc | undefined} col @returns {string} */
export function formatCell(v, col) {
  if (v === null || v === undefined) return UNKNOWN;
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return UNKNOWN;
    if (col && col.type === 'int') return String(Math.round(v));
    const a = Math.abs(v);
    return a >= 1000 ? v.toFixed(0) : a >= 100 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
  }
  const s = String(v);
  return s.length > 28 && /^[0-9a-f]{16,}$/.test(s) ? `${s.slice(0, 8)}…` : s;
}

/**
 * Why a value is unknown, in a plain sentence: the group's status column (when the row has it), else the store's own notes.
 * @param {ColumnDoc} col @param {Record<string, any>} row row by column name
 */
export function unknownReason(col, row) {
  if (col.not_computed) return 'this store version does not compute it yet';
  if (col.reason_column && row[col.reason_column] === 'ok') return 'empty in the store; select the object, its facts card says why';
  if (col.reason_column && row[col.reason_column] !== null && row[col.reason_column] !== undefined) return `${col.reason_column} is ${row[col.reason_column]}`;
  if (col.unknown_share === 1) return 'unknown in every row of this store (the source does not give it)';
  return 'not recorded for this object';
}

/** A row array as an object. @param {string[]} names @param {any[]} row */
export function rowObject(names, row) {
  /** @type {Record<string, any>} */ const o = {};
  names.forEach((n, i) => { o[n] = row[i]; });
  return o;
}

/** The step of an arrow key in the table (-1, 0, 1), page keys step 10. @param {string} key */
export function keyStep(key) {
  return ({ ArrowDown: 1, ArrowUp: -1, PageDown: 10, PageUp: -10, j: 1, k: -1 })[/** @type {'j'} */ (key)] || 0;
}

/** @param {number} i @param {number} step @param {number} n */
export function moveIndex(i, step, n) {
  if (!n) return -1;
  if (i < 0) return step >= 0 ? 0 : n - 1;
  return Math.max(0, Math.min(n - 1, i + step));
}

// ---------------------------------------------------------------------------------------------- the scene

/**
 * How well a camera sees a box: the share of its 8 corners in front of the camera and inside the image, and (as a tie
 * break) the share of the image the box covers. 0 = not visible.
 * @param {{center: number[], size: number[], yaw: number}} box @param {any} cam
 */
export function cameraScore(box, cam) {
  const corners = boxCorners3d(box.center, box.size, box.yaw);
  let inside = 0;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const c of corners) {
    const p = projectCylindrical(c, cam);
    if (p.valid) inside++;
    if (p.front) { u0 = Math.min(u0, p.u); u1 = Math.max(u1, p.u); v0 = Math.min(v0, p.v); v1 = Math.max(v1, p.v); }
  }
  if (!inside) return 0;
  const [W, H] = cam.image_size;
  const w = Math.max(0, Math.min(W, u1) - Math.max(0, u0)), hh = Math.max(0, Math.min(H, v1) - Math.max(0, v0));
  return inside / 8 + Math.min(0.99, (w * hh) / (W * H)) / 100;
}

/** Cameras that see the box, best first; the others follow in their own order with score 0. @param {{center: number[], size: number[], yaw: number} | null} box @param {any[]} cams */
export function rankCameras(box, cams) {
  const rows = cams.map((c, i) => ({ id: c.id, score: box ? cameraScore(box, c) : 0, i }));
  rows.sort((a, b) => b.score - a.score || a.i - b.i);
  return rows.map(({ id, score }) => ({ id, score, sees: score > 0 }));
}

/**
 * Which points are inside a box. Returns a mask (1 = inside the box as drawn), and the count with the store's
 * rule (box enlarged by `margin` on every side; for 3D counts also above the ground clearance).
 * @param {{x: ArrayLike<number>, y: ArrayLike<number>, z?: ArrayLike<number>}} pts
 * @param {{center: number[], size: number[], yaw: number}} box
 * @param {{margin?: number, clearance?: number, z?: boolean}} [rule] omit for the exact box only
 * @returns {{inside: Uint8Array, count: number, ruleMask: Uint8Array | null, ruleCount: number | null}}
 */
export function pointsInBox(pts, box, rule) {
  const n = pts.x.length;
  const inside = new Uint8Array(n);
  const ruleMask = rule ? new Uint8Array(n) : null;
  const [cx, cy, cz] = box.center;
  const [L, W, H] = box.size;
  const c = Math.cos(box.yaw), s = Math.sin(box.yaw);
  const m = rule && Number.isFinite(rule.margin) ? /** @type {number} */ (rule.margin) : 0;
  const reach = Math.hypot(L, W) / 2 + 2 * m;
  const useZ = !!(pts.z && (!rule || rule.z !== false));
  const clearance = rule && Number.isFinite(rule.clearance) ? /** @type {number} */ (rule.clearance) : 0;
  let count = 0, ruleCount = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts.x[i] - cx, dy = pts.y[i] - cy;
    if (!(Math.abs(dx) < reach && Math.abs(dy) < reach)) continue;
    const u = c * dx + s * dy, v = -s * dx + c * dy;
    const dz = pts.z ? pts.z[i] - cz : 0;
    if (Math.abs(u) <= L / 2 && Math.abs(v) <= W / 2 && (!useZ || Math.abs(dz) <= H / 2)) { inside[i] = 1; count++; }
    if (ruleMask && Math.abs(u) <= L / 2 + m && Math.abs(v) <= W / 2 + m
      && (!useZ || (Math.abs(dz) <= H / 2 + m && (!(clearance > 0) || dz > -H / 2 + clearance)))) {
      ruleMask[i] = 1; ruleCount++;
    }
  }
  return { inside, count, ruleMask, ruleCount: rule ? ruleCount : null };
}

/**
 * The claim check of one sensor: the stored count, what is drawn inside the box, and the known reasons for a difference.
 * @param {string} sensor lidar | radar
 * @param {number | null | undefined} stored the stored count (null / undefined: unknown)
 * @param {{count: number, ruleCount: number | null} | null} drawn null while the points are loading or missing
 * @param {{margin?: number, clearance?: number} | null} params the settings the store computed the count with
 * @param {{shown: number, total: number}} [thin] points drawn / points in the sample
 */
export function claimCheck(sensor, stored, drawn, params, thin) {
  const known = typeof stored === 'number' && Number.isFinite(stored);
  /** @type {string[]} */ const reasons = [];
  if (!drawn) return { sensor, stored: known ? stored : null, drawn: null, ruleCount: null, match: null, reasons, text: known ? `stored ${stored}; points not loaded` : `stored count ${UNKNOWN}` };
  const rule = COUNT_RULES[sensor];
  const m = params && Number.isFinite(params.margin) ? params.margin : null;
  const cl = params && Number.isFinite(params.clearance) ? params.clearance : null;
  if (known && drawn.count !== stored) {
    reasons.push(m !== null ? `The store counts points inside the box enlarged by ${m} m on every side${rule && rule.z ? '' : ' (in the ground plane)'}; the drawn box is not enlarged.`
      : 'The store counts with an enlarged box margin that this store does not state.');
    if (rule && rule.clearance) reasons.push(cl !== null ? `Lidar points lower than ${cl} m above the box bottom count as ground and are left out of the stored count.` : 'Lidar points close to the ground may be left out of the stored count.');
    if (thin && thin.shown < thin.total) reasons.push(`This view draws ${thin.shown} of ${thin.total} points (thinned to stay fast), so fewer can be seen inside.`);
    else reasons.push('Points of the frame time offset or a different sample than the one the store used can also differ.');
  }
  const match = known ? drawn.count === stored : null;
  let text = known ? `stored ${stored} · drawn inside the box ${drawn.count}` : `stored count ${UNKNOWN} · drawn inside the box ${drawn.count}`;
  if (drawn.ruleCount !== null && known) text += ` · with the store's margin${rule && rule.clearance ? ' and ground clearance' : ''} ${drawn.ruleCount}${drawn.ruleCount === stored ? ' (same as stored)' : ' (differs from stored)'}`;
  return { sensor, stored: known ? stored : null, drawn: drawn.count, ruleCount: drawn.ruleCount, match, reasons, text };
}

/** The settings of the group that holds a claim column. @param {{group: string, params: Record<string, any>, columns?: string[]}[]} groups @param {string} column */
export function ruleParams(groups, column) {
  const g = groups.find((x) => (x.columns || []).includes(column));
  const p = (g && g.params) || {};
  return { margin: typeof p.margin_m === 'number' ? p.margin_m : undefined, clearance: typeof p.ground_clearance_m === 'number' ? p.ground_clearance_m : undefined };
}

// ---------------------------------------------------------------------------------------------- facts, status, errors

/** The detail answer as groups of lines for the facts panel. @param {any} detail */
export function factGroups(detail) {
  return ((detail && detail.groups) || []).map((/** @type {any} */ g) => ({
    group: g.group, level: g.level,
    facts: g.facts.map((/** @type {any} */ f) => ({
      name: f.name, raw: f.value, unit: f.unit || '', meaning: f.meaning || '', unknown: !!f.unknown,
      text: f.unknown ? UNKNOWN : formatCell(f.value, { type: f.type, name: f.name, group: g.group, level: g.level, unit: '', meaning: '', unknown_share: null, not_computed: false, reason_column: null }),
      reason: f.unknown ? (f.reason || '') : '',
    })),
  }));
}

/** @param {any} e */
export function errorText(e) {
  const m = e && e.message ? String(e.message) : String(e);
  if (e && e.status === 404 && /switched off/.test(m)) return 'The Sensor state tab is switched off (setting sensor_state.enabled).';
  return m;
}

