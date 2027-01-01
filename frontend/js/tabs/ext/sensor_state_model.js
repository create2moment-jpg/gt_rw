// @ts-check
/**
 * Sensor state layer of the Sensor Player, the pure part (no DOM, no network; tests/frontend/test_sensor_state.js):
 *  - colour modes: a stored fact -> a category (name, colour, line style) or a value on a ramp; unknown has its own neutral look
 *  - filters shared by the legend, the views and the table, as the backend's column:op:value filters
 *  - the facts of one recording by frame, and the pairing of stored rows with the boxes of a frame
 *  - the ego path in the axes of the frame on screen and the estimated lane band around it
 *  - the time series of one track
 * Facts are shown as stored: nothing here changes or completes one.
 */
import { rampRGB } from '../../core/colors.js';

/** @typedef {{column: string, op: string, value?: string}} Filter */
/** @typedef {{id: string, label: string, color: number, dash?: number[], filters: Filter[], legacy?: boolean}} Category legacy: older stores only, shown when it occurs */
/** @typedef {Record<string, any>} Row */
/**
 * @typedef {Object} Mode
 * @property {string} id @property {string} label
 * @property {string[]} columns the stored columns it reads
 * @property {Category[]} [cats] fixed order; missing = a number on a ramp
 * @property {(row: Row) => string | null} [cat] category id, null = unknown
 * @property {string} [unit]
 * @property {boolean} [onPath] the value comes from the path we drove: dashed while it rests on the estimated extension of the path
 */

/**
 * Category colours on the dark and the light canvas. Found by search and checked in the unit tests: every pair (the unknown grey
 * included) stays apart for normal, protan, deutan and tritan vision. A category names its slot.
 */
export const PALETTE = {
  dark: ['#43e0b2', '#e1cb44', '#e2541e', '#a64fbe', '#78a8fc'],
  light: ['#0e7566', '#a18017', '#773a25', '#46215e', '#0d8eed'],
};
export const UNKNOWN_COLOR = { dark: '#7c8088', light: '#9a9ea6' };
/** Points inside the selected box, by sensor kind. */
export const INSIDE_COLOR = { dark: { lidar: '#ffffff', radar: '#ffb347' }, light: { lidar: '#111418', radar: '#c25400' } };
export const UNKNOWN_ID = '?';
const DASH = [5, 3];
const DOTS = [1, 3];

/** @param {string} column @param {string} value @returns {Filter[]} */
const eq = (column, value) => [{ column, op: 'eq', value }];
/** @param {string} column @returns {(row: Row) => string | null} */
const text = (column) => (row) => (row[column] === null || row[column] === undefined ? null : String(row[column]));

/** Modes with categories, in menu order. A mode is offered when the store has its first column. @type {Mode[]} */
export const MODES = [
  { id: 'visibility', label: 'Visibility', columns: ['camera_visibility'], cat: text('camera_visibility'), cats: [
    { id: 'visible', label: 'visible', color: 0, filters: eq('camera_visibility', 'visible') },
    { id: 'partly_visible', label: 'partly visible', color: 1, filters: eq('camera_visibility', 'partly_visible') },
    { id: 'hidden_by_traffic', label: 'hidden by traffic', color: 2, dash: DASH, filters: eq('camera_visibility', 'hidden_by_traffic') },
    { id: 'hidden_by_other', label: 'hidden by something else', color: 3, dash: DASH, legacy: true, filters: eq('camera_visibility', 'hidden_by_other') },
    { id: 'outside_view', label: 'outside the view', color: 4, filters: eq('camera_visibility', 'outside_view') }] },
  { id: 'road', label: 'Road place / lane', columns: ['road_place', 'lane_rel'], onPath: true,
    cat: (row) => {
      if (row.road_place !== 'lane') return row.road_place === null || row.road_place === undefined ? null : String(row.road_place);
      return row.lane_rel === null || row.lane_rel === undefined ? null : row.lane_rel === 0 ? 'own' : row.lane_rel > 0 ? 'left' : 'right';
    },
    cats: [
      { id: 'own', label: 'our lane', color: 0, filters: [...eq('road_place', 'lane'), ...eq('lane_rel', '0')] },
      { id: 'left', label: 'lane to the left', color: 1, filters: [...eq('road_place', 'lane'), { column: 'lane_rel', op: 'gt', value: '0' }] },
      { id: 'right', label: 'lane to the right', color: 4, filters: [...eq('road_place', 'lane'), { column: 'lane_rel', op: 'lt', value: '0' }] },
      { id: 'across', label: 'across our road', color: 2, filters: eq('road_place', 'across') },
      { id: 'beside', label: 'beside the road', color: 3, filters: eq('road_place', 'beside') }] },
  { id: 'direction', label: 'Direction', columns: ['direction'], cat: text('direction'), cats: [
    { id: 'same', label: 'same direction', color: 0, filters: eq('direction', 'same') },
    { id: 'oncoming', label: 'oncoming', color: 2, filters: eq('direction', 'oncoming') },
    { id: 'crossing', label: 'crossing', color: 1, filters: eq('direction', 'crossing') },
    { id: 'standing', label: 'standing', color: 4, filters: eq('direction', 'standing') }] },
  { id: 'seen_by', label: 'Seen by', columns: ['seen_by'], cat: text('seen_by'), cats: [
    { id: 'radar+lidar', label: 'radar and lidar', color: 0, filters: eq('seen_by', 'radar+lidar') },
    { id: 'radar', label: 'radar only', color: 1, filters: eq('seen_by', 'radar') },
    { id: 'lidar', label: 'lidar only', color: 4, filters: eq('seen_by', 'lidar') },
    { id: 'none', label: 'neither', color: 2, dash: DASH, filters: eq('seen_by', 'none') }] },
  { id: 'in_path', label: 'In our way', columns: ['in_ego_path'], onPath: true, cat: text('in_ego_path'), cats: [
    { id: 'true', label: 'in our way', color: 2, filters: eq('in_ego_path', 'true') },
    { id: 'false', label: 'not in our way', color: 0, filters: eq('in_ego_path', 'false') }] },
];

/** Columns the layer loads for a whole recording (those the store has); numbers chosen for the colours are added on demand. */
export const CORE_COLUMNS = ['frame_index', 'track_id', 'class', 'x_m', 'y_m', 'z_m', 'distance_m', 'speed_m_s', 'camera_visibility', 'hidden_by_traffic_share',
  'hidden_by_object_key', 'road_place', 'lane_rel', 'direction', 'seen_by', 'in_ego_path', 'path_beyond_m', 'radar_points', 'lidar_points', 'best_camera'];
const NOT_A_COLOUR = /^(frame_index|x_m|y_m|z_m|frame_time_ns|start_ns|track_(first|last)_ns|n_frames)$/;

/** Colour modes a store offers: the categorical ones it has, then every number about an object or its track. @param {any[]} columns column docs @returns {Mode[]} */
export function modesFor(columns) {
  const have = new Set(columns.map((c) => c.name));
  const out = MODES.filter((m) => have.has(m.columns[0]));
  for (const c of columns) {
    if ((c.type === 'real' || c.type === 'int') && (c.level === 'object' || c.level === 'track') && !c.hidden && !c.not_computed && !NOT_A_COLOUR.test(c.name)) {
      out.push({ id: `n:${c.name}`, label: c.name, columns: [c.name], unit: c.unit || '' });
    }
  }
  return out;
}

/** The category of a row; a value the mode does not list keeps its own name and gets the neutral look. @param {Mode} mode @param {Row | null} row @returns {{id: string, cat: Category | null}} */
export function categoryOf(mode, row) {
  const id = row && mode.cat ? mode.cat(row) : null;
  if (id === null) return { id: UNKNOWN_ID, cat: null };
  return { id, cat: (mode.cats || []).find((c) => c.id === id) || null };
}

/** Value range of a numeric mode over a recording, so that a colour means the same in every frame. @param {Mode} mode @param {Row[]} rows @returns {[number, number]} */
export function numericRange(mode, rows) {
  const v = rows.map((r) => r[mode.columns[0]]).filter((x) => typeof x === 'number' && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return [0, 1];
  const lo = v[Math.floor(0.02 * (v.length - 1))], hi = v[Math.ceil(0.98 * (v.length - 1))];
  return hi > lo ? [lo, hi] : [lo, lo + 1];
}

/**
 * How a box is drawn.
 * @param {Mode} mode @param {Row | null} row null = the store has no row for this box
 * @param {'dark' | 'light'} theme @param {[number, number]} [range] of a numeric mode
 * @returns {{color: string, dash: number[] | null, id: string, unknown: boolean}}
 */
export function boxLook(mode, row, theme, range = [0, 1]) {
  const unknown = { color: UNKNOWN_COLOR[theme], dash: DOTS, id: UNKNOWN_ID, unknown: true };
  if (mode.cats) {
    const { id, cat } = categoryOf(mode, row);
    return cat ? { color: PALETTE[theme][cat.color], dash: mode.onPath && onExtension(row) ? DASH : cat.dash || null, id, unknown: false } : { ...unknown, id };
  }
  const v = row ? row[mode.columns[0]] : null;
  if (typeof v !== 'number' || !Number.isFinite(v)) return unknown;
  const [r, g, b] = rampRGB(rampPos(v, range, theme));
  return { color: `rgb(${r},${g},${b})`, dash: null, id: 'value', unknown: false };
}

/** The path values of this row rest on the extension of the driven path, not on the path itself. @param {Row | null} row */
export function onExtension(row) {
  return !!row && typeof row.path_beyond_m === 'number' && row.path_beyond_m > 0;
}

/** Position on the ramp; its dark end is left out on the dark canvas, its bright end on the light one. @param {number} v @param {[number, number]} range @param {'dark' | 'light'} theme */
export function rampPos(v, range, theme) {
  const t = Math.max(0, Math.min(1, (v - range[0]) / (range[1] - range[0] || 1)));
  return theme === 'dark' ? 0.25 + 0.75 * t : 0.8 * t;
}

/**
 * Legend entries of a mode for the rows of a frame: fixed order, zero counts included, unknown last (only when there are some).
 * @param {Mode} mode @param {(Row | null)[]} rows
 */
export function legendOf(mode, rows) {
  /** @type {Map<string, number>} */
  const n = new Map();
  for (const r of rows) { const { id } = categoryOf(mode, r); n.set(id, (n.get(id) || 0) + 1); }
  const known = (mode.cats || []).map((c) => ({ id: c.id, label: c.label, cat: /** @type {Category | null} */ (c), count: n.get(c.id) || 0 }));
  const extra = [...n.keys()].filter((k) => k !== UNKNOWN_ID && !known.some((c) => c.id === k)).map((k) => ({ id: k, label: k, cat: null, count: n.get(k) || 0 }));
  const unknown = n.get(UNKNOWN_ID) || 0;
  return [...known.filter((e) => e.count || !(e.cat && e.cat.legacy)), ...extra, ...(unknown ? [{ id: UNKNOWN_ID, label: 'unknown', cat: null, count: unknown }] : [])];
}

// ---------------------------------------------------------------------------------------------- filters

/** Filters of a legend entry or facet choice. @param {Mode} mode @param {string} id @returns {Filter[]} */
export function facetFilters(mode, id) {
  if (id === UNKNOWN_ID) return [{ column: mode.columns[0], op: 'unknown' }];
  const c = (mode.cats || []).find((x) => x.id === id);
  return c ? c.filters : eq(mode.columns[0], id);
}

/** Does a row pass a filter, with the meaning of the backend: an unknown value matches no comparison. @param {Row} row @param {Filter} f */
export function passes(row, f) {
  const v = row[f.column];
  const none = v === null || v === undefined;
  if (f.op === 'unknown') return none;
  if (none) return false;
  if (f.op === 'known') return true;
  const s = f.value ?? '';
  if (f.op === 'contains') return String(v).toLowerCase().includes(s.toLowerCase());
  if (f.op === 'in') return s.split(',').includes(String(v));
  if (typeof v === 'number') {
    const x = Number(s);
    switch (f.op) {
      case 'eq': return v === x;
      case 'ne': return v !== x;
      case 'lt': return v < x;
      case 'le': return v <= x;
      case 'gt': return v > x;
      case 'ge': return v >= x;
      default: return false;
    }
  }
  return f.op === 'ne' ? String(v) !== s : f.op === 'eq' && String(v) === s;
}

/** @typedef {{facets: Record<string, string>, range: {column: string, min: string, max: string}}} FilterState facets: mode id or 'class' -> chosen category */

/** All filters of the shared state. @param {FilterState} s @param {Mode[]} modes @returns {Filter[]} */
export function activeFilters(s, modes) {
  /** @type {Filter[]} */
  const out = [];
  for (const [k, id] of Object.entries(s.facets)) {
    if (!id) continue;
    const m = modes.find((x) => x.id === k);
    if (k === 'class') out.push(...eq('class', id));
    else if (m) out.push(...facetFilters(m, id));
  }
  const num = (/** @type {string} */ v) => v.trim() !== '' && Number.isFinite(Number(v));
  const { column, min, max } = s.range;
  if (column && num(min)) out.push({ column, op: 'ge', value: min.trim() });
  if (column && num(max)) out.push({ column, op: 'le', value: max.trim() });
  return out;
}

/**
 * Columns a recording must be loaded with: the core ones, those of the colour mode, and those the active filters read, so that no filter sees a
 * column that was not loaded as "unknown". Only columns the store has.
 * @param {string[]} core @param {Mode | undefined} mode @param {FilterState} s @param {Mode[]} modes @param {Set<string>} have
 */
export function loadColumns(core, mode, s, modes, have) {
  const want = [...core, ...(mode ? mode.columns : []), ...activeFilters(s, modes).map((f) => f.column)];
  return want.filter((c, i, a) => have.has(c) && a.indexOf(c) === i);
}

/** Rows in the order of a column, unknown values last in both directions (as the backend sorts). @param {Row[]} rows @param {string} col @param {string} dir */
export function sortRows(rows, col, dir) {
  if (!col) return rows;
  const sign = dir === 'desc' ? -1 : 1;
  const none = (/** @type {any} */ v) => v === null || v === undefined;
  return rows.slice().sort((a, b) => {
    const x = a[col], y = b[col];
    if (none(x) || none(y)) return Number(none(x)) - Number(none(y));
    return sign * (typeof x === 'string' ? x.localeCompare(String(y)) : Number(x) - Number(y));
  });
}

// ---------------------------------------------------------------------------------------------- facts of a recording

/** Stored rows by frame index and by key. @param {{columns: string[], rows: any[][]}} doc the bundle answer */
export function indexFacts(doc) {
  const rows = doc.rows.map((r) => {
    /** @type {Row} */
    const o = {};
    doc.columns.forEach((n, i) => { o[n] = r[i]; });
    return o;
  });
  /** @type {Map<number, Row[]>} */
  const byFrame = new Map();
  /** @type {Map<string, Row>} */
  const byKey = new Map();
  for (const r of rows) {
    const l = byFrame.get(r.frame_index);
    if (l) l.push(r); else byFrame.set(r.frame_index, [r]);
    byKey.set(r.object_key, r);
  }
  return { rows, byFrame, byKey, columns: new Set(doc.columns) };
}

/** Same place within this distance (m): the fallback for boxes without a track number. */
const SAME_PLACE_M = 0.05;

/**
 * Which stored row belongs to which box of a frame: by the original track number, else by the same centre (also when several boxes of a frame
 * carry one track number: the store keeps the number for the first of them only).
 * @param {any[]} gts boxes of the frame @param {Row[]} rows stored rows of the frame
 * @returns {{rowOf: Map<number, Row>, gtOf: Map<string, number>}} box id -> row, object key -> box id
 */
export function pairRows(gts, rows) {
  /** @type {Map<number, Row>} */
  const rowOf = new Map();
  /** @type {Map<string, number>} */
  const gtOf = new Map();
  const byTrack = new Map(rows.filter((r) => r.track_id !== null && r.track_id !== undefined).map((r) => [String(r.track_id), r]));
  for (const g of gts) {
    const here = (/** @type {Row} */ x) => Number.isFinite(x.x_m) && Math.hypot(x.x_m - g.center[0], x.y_m - g.center[1]) < SAME_PLACE_M;
    let r = g.source_track_id !== null && g.source_track_id !== undefined ? byTrack.get(String(g.source_track_id)) : undefined;
    if (!r || gtOf.has(r.object_key) || !here(r)) r = rows.find((x) => !gtOf.has(x.object_key) && here(x)) || r;
    if (r && !gtOf.has(r.object_key)) { rowOf.set(g.id, r); gtOf.set(r.object_key, g.id); }
  }
  return { rowOf, gtOf };
}

/** One track over the frames of the recording: a row per frame, null where it has no label. @param {ReturnType<typeof indexFacts>} facts @param {string} track @param {number[]} frames stored frame indices in order */
export function trackSeries(facts, track, frames) {
  return frames.map((f) => (facts.byFrame.get(f) || []).find((r) => String(r.track_id) === track) || null);
}

// ---------------------------------------------------------------------------------------------- ego path

/** @typedef {[number, number]} P2 */
/** @typedef {{ego_x_m: number | null, ego_y_m: number | null, ego_yaw_deg: number | null, frame_time_ns?: number | null}} Pose */
/** @typedef {{min_m?: number | null, max_m?: number | null, time_s?: number | null, turn_deg?: number | null, path_min_m?: number | null}} ExtendParams */

/**
 * The path ego drove (stored poses of the recording) in the axes of one frame: x forward, y left, m.
 * @param {Pose[]} poses in time order @param {number} at position of the frame on screen in `poses`
 * @param {{before: P2[], after: P2[]} | null} [ext] the extension (`extensions`) in the axes of the poses
 * @returns {{points: P2[], here: number, before: P2[], after: P2[]} | null} null when the frame has no pose
 */
export function pathInFrame(poses, at, ext = null) {
  const p0 = poses[at];
  if (!p0 || p0.ego_x_m === null || p0.ego_y_m === null || p0.ego_yaw_deg === null) return null;
  const x0 = p0.ego_x_m, y0 = p0.ego_y_m, a = (p0.ego_yaw_deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const turn = (/** @type {number} */ x, /** @type {number} */ y) => /** @type {P2} */ ([c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)]);
  /** @type {P2[]} */
  const points = [];
  let here = 0;
  poses.forEach((p, i) => {
    if (p.ego_x_m === null || p.ego_y_m === null) return;
    if (i === at) here = points.length;
    points.push(turn(p.ego_x_m, p.ego_y_m));
  });
  const move = (/** @type {P2[]} */ l) => l.map((q) => turn(q[0], q[1]));
  return points.length > 1 ? { points, here, before: ext ? move(ext.before) : [], after: ext ? move(ext.after) : [] } : null;
}

const SLOW_M_S = 0.5;         // slower than this: straight and as short as allowed
const CURVE_BASE_M = 1;       // curvature from the nearest pose at least this far away

/**
 * The short extension of the driven path at both ends, as the store uses it for its lane estimate: from the last (first) pose along its
 * heading with the curvature found there; its length from the speed and the settings of the store. Only for drawing: which objects are on
 * it says the store (`path_beyond_m`). Empty when the store does not extend the path.
 * @param {Pose[]} poses in time order @param {ExtendParams | null | undefined} p
 * @returns {{before: P2[], after: P2[]}} both in the direction away from the path, the first point on its end
 */
export function extensions(poses, p) {
  const l = poses.filter((q) => q.ego_x_m !== null && q.ego_y_m !== null && q.ego_yaw_deg !== null).map((q) => ({ x: Number(q.ego_x_m), y: Number(q.ego_y_m), a: (Number(q.ego_yaw_deg) * Math.PI) / 180, t: Number(q.frame_time_ns || 0) / 1e9 }));
  if (!l.length || !p || !(Number(p.min_m) > 0 || Number(p.max_m) > 0)) return { before: [], after: [] };
  const far = l.some((q) => Math.hypot(q.x - l[0].x, q.y - l[0].y) >= Number(p.path_min_m || 0));
  const one = (/** @type {typeof l} */ from, /** @type {1 | -1} */ sign) => {        // `from`: the poses from the end inwards
    const e = from[0], n = from[1];
    const dt = n ? Math.abs(n.t - e.t) : 0, v = far && n && dt > 0 ? Math.hypot(n.x - e.x, n.y - e.y) / dt : 0;
    let k = 0, len = Number(p.min_m);
    if (v >= SLOW_M_S) {
      const b = from.find((q) => Math.hypot(q.x - e.x, q.y - e.y) >= CURVE_BASE_M);
      if (b) k = (sign * Math.atan2(Math.sin(e.a - b.a), Math.cos(e.a - b.a))) / Math.hypot(b.x - e.x, b.y - e.y);
      len = Math.min(Number(p.max_m), Number(p.time_s) * v);
      if (Math.abs(k) > 1e-9) len = Math.min(len, (Number(p.turn_deg) * Math.PI) / 180 / Math.abs(k));
      len = Math.max(Number(p.min_m), len);
    }
    /** @type {P2[]} */
    const out = [];
    const steps = Math.max(2, Math.ceil(len));
    for (let i = 0; i <= steps; i++) {
      const d = (sign * len * i) / steps;
      out.push(Math.abs(k) < 1e-9 ? [e.x + Math.cos(e.a) * d, e.y + Math.sin(e.a) * d]
        : [e.x + (Math.sin(e.a + k * d) - Math.sin(e.a)) / k, e.y - (Math.cos(e.a + k * d) - Math.cos(e.a)) / k]);
    }
    return out;
  };
  return { before: one(l, -1), after: one(l.slice().reverse(), 1) };
}

/**
 * Left and right edge of a band around a line, in steps of at most `step` m (short pieces survive the near plane of the 3D view).
 * @param {P2[]} points @param {number} half half width (m) @param {number} [step]
 * @returns {{left: P2[], right: P2[], mid: P2[], length: number}}
 */
export function band(points, half, step = 2) {
  /** @type {P2[]} */
  const mid = [];
  let length = 0;
  for (let i = 0; i + 1 < points.length; i++) {
    const a = points[i], b = points[i + 1];
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (d < 1e-3) continue;                                     // standing: the same place again
    const n = Math.max(1, Math.ceil(d / step));
    for (let k = 0; k < n; k++) mid.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
    length += d;
  }
  if (!mid.length) return { left: [], right: [], mid: [], length: 0 };
  mid.push(points[points.length - 1]);
  /** @type {P2[]} */
  const left = [];
  /** @type {P2[]} */
  const right = [];
  mid.forEach((p, i) => {
    const a = mid[Math.max(0, i - 1)], b = mid[Math.min(mid.length - 1, i + 1)];
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / l, ny = (b[0] - a[0]) / l;
    left.push([p[0] + nx * half, p[1] + ny * half]);
    right.push([p[0] - nx * half, p[1] - ny * half]);
  });
  return { left, right, mid, length };
}

// ---------------------------------------------------------------------------------------------- points

/**
 * Quiet grey-blue shades by height, so that the coloured boxes stand out from the points.
 * @param {ArrayLike<number>} zs @param {string} kind lidar | radar @param {'dark' | 'light'} theme @returns {Uint32Array} packed RGBA
 */
export function quietColors(zs, kind, theme) {
  const out = new Uint32Array(zs.length);
  if (kind === 'radar') return out.fill(packRGB(theme === 'dark' ? [128, 104, 84] : [170, 138, 108]));
  const lo = theme === 'dark' ? [46, 55, 70] : [196, 203, 214], hi = theme === 'dark' ? [146, 160, 180] : [92, 104, 124];
  const table = Array.from({ length: 64 }, (_, i) => packRGB(lo.map((v, k) => v + ((hi[k] - v) * i) / 63)));
  for (let i = 0; i < zs.length; i++) out[i] = table[Math.max(0, Math.min(63, Math.round(((zs[i] + 0.6) / 3.6) * 63))) || 0];
  return out;
}

/** The stored points inside a box: "L 37 · R 120"; '' = the store has neither. @param {Row | null} r */
export const countWords = (r) => (r ? [['L', r.lidar_points], ['R', r.radar_points]].filter(([, n]) => n !== null && n !== undefined).map((x) => x.join(' ')).join(' · ') : '');

/**
 * Points farther from the background: lighter on dark, darker on light. @param {Uint32Array} colors packed RGBA @param {number} k 1 = as they are @param {'dark' | 'light'} theme
 * @returns {Uint32Array}
 */
export function brighten(colors, k, theme) {
  if (!(k > 1)) return colors;
  const out = new Uint32Array(colors.length), flip = theme === 'dark' ? 0 : 255;       // flip: on light the distance to white grows
  let last = -1, made = 0;
  for (let i = 0; i < out.length; i++) {
    const v = colors[i];
    if (v !== last) {
      const a = (v & 255) ^ flip, b = ((v >>> 8) & 255) ^ flip, c = ((v >>> 16) & 255) ^ flip, by = Math.min(k, 255 / Math.max(1, a, b, c));   // all three by the same, so radar stays orange
      made = ((v & 0xff000000) | ((Math.round(c * by) ^ flip) << 16) | ((Math.round(b * by) ^ flip) << 8) | (Math.round(a * by) ^ flip)) >>> 0;
      last = v;
    }
    out[i] = made;
  }
  return out;
}

/** @param {number[]} c @returns {number} */
export function packRGB(c) {
  return ((255 << 24) | (Math.round(c[2]) << 16) | (Math.round(c[1]) << 8) | Math.round(c[0])) >>> 0;
}

// ---------------------------------------------------------------------------------------------- one answer, one set

/**
 * Everything on screen that depends on sensors comes from ONE answer of the bundle route: the rows (colours, legend, table, strip, card) and the set
 * they were made with (names, "of ...", which clouds count). Nothing else may be read from another answer, so two sets can never mix.
 * @param {{columns: string[], rows: any[][], sensor_set?: any}} doc answer of `bundle` @param {string} asked the set asked for, '' = as built
 */
export function sceneView(doc, asked) {
  const info = asked && doc.sensor_set && doc.sensor_set.name ? doc.sensor_set : null;
  return { facts: indexFacts(doc), asked: info ? asked : '', info, name: info ? String(info.name) : '' };
}

/** Whether a sensor of the set counts. @param {any} info the set of the answer, null = as built (everything) @param {'camera' | 'radar' | 'lidar'} kind @param {string} id name of the camera / radar */
export function inSet(info, kind, id) {
  if (!info) return true;
  if (kind === 'lidar') return info.lidar !== false;
  const v = kind === 'camera' ? info.cameras : info.radars;
  if (kind === 'radar' && id === COMBINED_RADAR && Array.isArray(v) && v.length) return true;       // one cloud of all radars: it cannot be cut by radar number here, see `partialRadar`
  return v === undefined || v === 'all' || (Array.isArray(v) && v.map(String).includes(String(id)));
}

/** The id of the player's cloud that holds the points of all radars together. */
export const COMBINED_RADAR = 'radar';

/** Whether a radar cloud holds radars the set does not use (the combined cloud under a set with a list of radars): its numbers are of all radars. @param {any} info @param {string} id */
export function partialRadar(info, id) {
  return !!info && id === COMBINED_RADAR && Array.isArray(info.radars);
}

/** The words after "of": the set when there is one, else the cameras the store judged. @param {any} info @param {string[]} judged */
export function ofText(info, judged) {
  return info && info.name ? `of ${info.name}` : judged.length ? `of ${judged.map((c) => String(c).replace(/_/g, ' ')).join(', ')}` : '';
}
