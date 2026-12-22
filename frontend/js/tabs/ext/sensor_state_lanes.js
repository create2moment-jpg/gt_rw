// @ts-check
/**
 * Estimated neighbouring lanes of the sensor state layer, the pure part (no DOM, no network; tests/frontend/test_sensor_state.js).
 *
 * There is no map and no lane detector: a lane border is the path we really drove (and its short extension), moved sideways by
 * (j + 0.5) lane widths along the normals of the path. That is a parallel curve, so it bends with the path; where the radius of
 * the path is smaller than the offset (the inner side of a tight curve) the border would fold over itself and is left out there.
 * The width is the one the store estimated the lanes with (never a constant here). The curves are made once per recording
 * (`laneSheet`); a frame only turns the part around the car into its own axes (`bordersInFrame`).
 *
 * Which lanes are shown is decided from the labelled vehicles around the frame (`chooseLanes`): as many as they occupy, so there
 * are no lanes on a road where nobody drives in one.
 */

/** @typedef {[number, number]} P2 */
/** @typedef {import('./sensor_state_model.js').Pose} Pose */
/** @typedef {{x: Float64Array, y: Float64Array, ok: Uint8Array}} Border one border: its points in the axes of the poses, ok = 0 where it folds over */
/**
 * @typedef {Object} LaneSheet
 * @property {number} width lane width (m)
 * @property {number} count borders on each side: 0..count (border j lies (j + 0.5) widths from the path; border 0 is the edge of our own band)
 * @property {number} step distance between two points (m)
 * @property {number} n number of pieces (points = n + 1)
 * @property {Float64Array} x @property {Float64Array} y the path (smoothed), in the axes of the poses
 * @property {Uint8Array} ext per piece: 1 where it lies on the extension of the path
 * @property {Float64Array} poseArc arc length of each pose along the path (NaN: the pose has none)
 * @property {Border[]} left @property {Border[]} right by j
 * @property {Pose[]} poses
 */

export const STEP_M = 2;                 // distance between two points of a border
const KEEP_M = 0.5;                       // poses closer than this to the last kept one are noise (the store drops them too)
const SMOOTH_PASSES = 2;                  // light smoothing of the path: the offset borders amplify every wobble of the heading
const MIN_SHRINK = 0.15;                  // a border is left out where its curve would be shorter than this part of the path's (radius ~ offset)
export const AHEAD_M = 130;               // along the path ahead of the car ...
export const BEHIND_M = 60;               // ... and behind it
export const NEAR_S = 3;                  // vehicles of this many seconds around the frame decide how many lanes there are
export const ACROSS_S = 1.5;              // a car turning or crossing this close in time: no lanes (an intersection)
export const ACROSS_M = 50;               // ... and this close in distance

/** @param {number} a */
const wrap = (a) => { let x = a % (2 * Math.PI); if (x <= -Math.PI) x += 2 * Math.PI; if (x > Math.PI) x -= 2 * Math.PI; return x; };

/**
 * The borders of up to `count` lanes on each side of the path of a recording, once per recording.
 * @param {Pose[]} poses in time order, as stored
 * @param {{before: P2[], after: P2[]} | null} ext the extension of the path (`extensions`), in the axes of the poses
 * @param {number} width lane width (m) @param {number} count lanes to each side
 * @returns {LaneSheet | null} null when there is no usable path or no valid width
 */
export function laneSheet(poses, ext, width, count) {
  if (!(width > 0) || !(count >= 1)) return null;
  /** @type {{x: number, y: number, e: number, pose: number}[]} */
  const raw = [];
  if (ext) for (let i = ext.before.length - 1; i >= 0; i--) raw.push({ x: ext.before[i][0], y: ext.before[i][1], e: 1, pose: -1 });
  poses.forEach((p, i) => {
    if (p.ego_x_m !== null && p.ego_y_m !== null && p.ego_x_m !== undefined && p.ego_y_m !== undefined) raw.push({ x: p.ego_x_m, y: p.ego_y_m, e: 0, pose: i });
  });
  if (ext) for (const q of ext.after) raw.push({ x: q[0], y: q[1], e: 1, pose: -1 });
  const poseArc = new Float64Array(poses.length).fill(NaN);
  /** @type {typeof raw} */
  const kept = [];
  /** @type {number[]} */
  const arc = [];
  let run = 0;
  for (const r of raw) {
    const last = kept[kept.length - 1];
    if (!last) { kept.push(r); arc.push(0); } else {
      const d = Math.hypot(r.x - last.x, r.y - last.y);
      if (d >= KEEP_M) { run += d; kept.push(r); arc.push(run); }
    }
    if (r.pose >= 0) poseArc[r.pose] = run;
  }
  const end = raw[raw.length - 1], tail = kept[kept.length - 1];
  if (kept.length && end !== tail) {
    const d = Math.hypot(end.x - tail.x, end.y - tail.y);
    if (d > 1e-3) { run += d; kept.push(end); arc.push(run); }
  }
  if (kept.length < 2 || run < STEP_M) return null;
  // the same distance between all points: normals and curvature from points of equal spacing
  const n = Math.max(2, Math.ceil(run / STEP_M)), step = run / n;
  const x = new Float64Array(n + 1), y = new Float64Array(n + 1), ext1 = new Uint8Array(n);
  let k = 0;
  for (let i = 0; i <= n; i++) {
    const a = i * step;
    while (k + 2 < kept.length && arc[k + 1] < a) k++;
    const span = arc[k + 1] - arc[k] || 1, t = Math.min(1, Math.max(0, (a - arc[k]) / span));
    x[i] = kept[k].x + (kept[k + 1].x - kept[k].x) * t;
    y[i] = kept[k].y + (kept[k + 1].y - kept[k].y) * t;
    if (i < n) ext1[i] = kept[k].e || kept[k + 1].e ? 1 : 0;
  }
  for (let pass = 0; pass < SMOOTH_PASSES; pass++) {
    const px = x.slice(), py = y.slice();
    for (let i = 1; i < n; i++) { x[i] = (px[i - 1] + 2 * px[i] + px[i + 1]) / 4; y[i] = (py[i - 1] + 2 * py[i] + py[i + 1]) / 4; }
  }
  // direction and curvature (turn per metre, left positive) of each point
  const tx = new Float64Array(n + 1), ty = new Float64Array(n + 1), curv = new Float64Array(n + 1);
  const dir = new Float64Array(n);
  for (let i = 0; i < n; i++) dir[i] = Math.atan2(y[i + 1] - y[i], x[i + 1] - x[i]);
  for (let i = 0; i <= n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n, i + 1), l = Math.hypot(x[b] - x[a], y[b] - y[a]) || 1;
    tx[i] = (x[b] - x[a]) / l;
    ty[i] = (y[b] - y[a]) / l;
    curv[i] = i > 0 && i < n ? wrap(dir[i] - dir[i - 1]) / step : 0;
  }
  if (n >= 2) { curv[0] = curv[1]; curv[n] = curv[n - 1]; }
  /** @param {number} d signed distance, left positive @returns {Border} */
  const border = (d) => {
    const bx = new Float64Array(n + 1), by = new Float64Array(n + 1), ok = new Uint8Array(n + 1);
    for (let i = 0; i <= n; i++) {
      bx[i] = x[i] - ty[i] * d;
      by[i] = y[i] + tx[i] * d;
      ok[i] = 1 - curv[i] * d > MIN_SHRINK ? 1 : 0;
    }
    for (let i = 0; i < n; i++) {         // a piece that runs against the path has folded over
      if (ok[i] && ok[i + 1] && (bx[i + 1] - bx[i]) * (x[i + 1] - x[i]) + (by[i + 1] - by[i]) * (y[i + 1] - y[i]) <= 0) { ok[i] = 0; ok[i + 1] = 0; }
    }
    return { x: bx, y: by, ok };
  };
  const left = [], right = [];
  for (let j = 0; j <= count; j++) { left.push(border((j + 0.5) * width)); right.push(border(-(j + 0.5) * width)); }
  return { width, count, step, n, x, y, ext: ext1, poseArc, left, right, poses };
}

/** @typedef {{points: P2[], ext: boolean}} Run a piece of a border: on the path we drove (ext false) or on its extension */

/**
 * The part of the sheet around one frame, in the axes of that frame (x forward, y left).
 * @param {LaneSheet} sheet @param {number} at index of the frame's pose in `sheet.poses`
 * @returns {{turn: (x: number, y: number) => P2, from: number, to: number} | null} null when the pose of the frame is unknown
 */
export function frameWindow(sheet, at) {
  const p = sheet.poses[at], s0 = sheet.poseArc[at];
  if (!p || p.ego_x_m === null || p.ego_y_m === null || p.ego_yaw_deg === null || !Number.isFinite(s0)) return null;
  const a = (p.ego_yaw_deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a), x0 = p.ego_x_m, y0 = p.ego_y_m;
  return {
    turn: (x, y) => [c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)],
    from: Math.max(0, Math.ceil((s0 - BEHIND_M) / sheet.step)),
    to: Math.min(sheet.n, Math.floor((s0 + AHEAD_M) / sheet.step)),
  };
}

/**
 * One border around the frame as runs: broken where it folds over and where the path becomes its extension.
 * @param {LaneSheet} sheet @param {-1 | 1} side 1 left, -1 right @param {number} j border (0..count)
 * @param {NonNullable<ReturnType<typeof frameWindow>>} win
 * @returns {Run[]}
 */
export function borderRuns(sheet, side, j, win) {
  const b = (side > 0 ? sheet.left : sheet.right)[j];
  if (!b) return [];
  /** @type {Run[]} */
  const runs = [];
  /** @type {Run | null} */
  let cur = null;
  for (let i = win.from; i < win.to; i++) {
    if (!(b.ok[i] && b.ok[i + 1])) { cur = null; continue; }
    const e = sheet.ext[i] === 1;
    if (!cur || cur.ext !== e) { cur = { points: [win.turn(b.x[i], b.y[i])], ext: e }; runs.push(cur); }
    cur.points.push(win.turn(b.x[i + 1], b.y[i + 1]));
  }
  return runs;
}

/**
 * The strip between two borders of the frame, as polygons (one per piece that both borders have): the lane between border j - 1 and j.
 * @param {LaneSheet} sheet @param {-1 | 1} side @param {number} j outer border (1..count)
 * @param {NonNullable<ReturnType<typeof frameWindow>>} win
 * @returns {{points: P2[], ext: boolean, left: P2[], right: P2[]}[]}
 */
export function laneStrips(sheet, side, j, win) {
  const a = (side > 0 ? sheet.left : sheet.right)[j - 1], b = (side > 0 ? sheet.left : sheet.right)[j];
  if (!a || !b) return [];
  /** @type {{in: P2[], out: P2[], ext: boolean}[]} */
  const parts = [];
  /** @type {{in: P2[], out: P2[], ext: boolean} | null} */
  let cur = null;
  for (let i = win.from; i < win.to; i++) {
    if (!(a.ok[i] && a.ok[i + 1] && b.ok[i] && b.ok[i + 1])) { cur = null; continue; }
    const e = sheet.ext[i] === 1;
    if (!cur || cur.ext !== e) { cur = { in: [win.turn(a.x[i], a.y[i])], out: [win.turn(b.x[i], b.y[i])], ext: e }; parts.push(cur); }
    cur.in.push(win.turn(a.x[i + 1], a.y[i + 1]));
    cur.out.push(win.turn(b.x[i + 1], b.y[i + 1]));
  }
  const out = parts.map((q) => ({ points: [...q.in, ...q.out.slice().reverse()], ext: q.ext, left: side > 0 ? q.out : q.in, right: side > 0 ? q.in : q.out }));
  return out;
}

/**
 * Where the middle of a lane is, `ahead` metres along the path from the frame (for its label), in the axes of the frame.
 * @param {LaneSheet} sheet @param {number} lane lane_rel: 0 our lane, 1 the next to the left, -1 to the right @param {number} at pose index
 * @param {number} ahead m @returns {P2 | null} null where the lane has no border there or the path does not reach that far
 */
export function lanePoint(sheet, lane, at, ahead) {
  const win = frameWindow(sheet, at);
  if (!win) return null;
  const i = Math.round((sheet.poseArc[at] + ahead) / sheet.step);
  if (i < 0 || i > sheet.n || i > win.to || sheet.ext[Math.min(i, sheet.n - 1)] === 1) return null;
  if (lane === 0) return win.turn(sheet.x[i], sheet.y[i]);
  const k = Math.abs(lane), set = lane > 0 ? sheet.left : sheet.right, a = set[k - 1], b = set[k];
  if (!a || !b || !a.ok[i] || !b.ok[i]) return null;
  return win.turn((a.x[i] + b.x[i]) / 2, (a.y[i] + b.y[i]) / 2);
}

// ---------------------------------------------------------------------------------------------- which lanes

/** @typedef {Record<string, any>} Row */

/**
 * The stored rows of the frames within `seconds` of one frame.
 * @param {Map<number, Row[]>} byFrame stored rows by frame index (`indexFacts`)
 * @param {{frame_index: number, frame_time_ns?: number | null}[]} ego the frames of the recording in time order @param {number} at position of the frame in `ego`
 * @param {number} seconds @returns {Row[]}
 */
export function rowsAround(byFrame, ego, at, seconds) {
  const e = ego[at], t0 = e && e.frame_time_ns !== null && e.frame_time_ns !== undefined ? Number(e.frame_time_ns) : NaN;
  if (!e || !Number.isFinite(t0)) return [];
  const span = seconds * 1e9;
  /** @type {Row[]} */
  const out = [];
  for (const dir of [-1, 1]) {
    for (let i = dir < 0 ? at : at + 1; i >= 0 && i < ego.length; i += dir) {
      const tn = ego[i].frame_time_ns, t = tn === null || tn === undefined ? NaN : Number(tn);
      if (!Number.isFinite(t) || Math.abs(t - t0) > span) break;
      const rows = byFrame.get(ego[i].frame_index);
      if (rows) out.push(...rows);
    }
  }
  return out;
}

/**
 * How many lanes to draw to each side: as far as the outermost lane in which a labelled vehicle drives along our road, no more than the
 * store looks for (`maxLanes`) and than the road has (`laneCount` of the recording, when known). Oncoming vehicles do not count: their lane
 * is not parallel to ours by a lane width.
 * @param {Row[]} rows rows around the frame (`rowsAround`) @param {number | null | undefined} maxLanes @param {number | null | undefined} laneCount
 * @returns {{left: number, right: number} | null} null when it cannot be told or there is nothing beside our lane
 */
export function chooseLanes(rows, maxLanes, laneCount) {
  const cap = Number(maxLanes);
  if (!(cap >= 1)) return null;
  let left = 0, right = 0;
  for (const r of rows) {
    if (r.road_place !== 'lane' || !Number.isInteger(r.lane_rel) || r.direction === 'oncoming' || r.direction === 'crossing') continue;
    if (r.lane_rel > 0) left = Math.max(left, r.lane_rel); else if (r.lane_rel < 0) right = Math.max(right, -r.lane_rel);
  }
  left = Math.min(left, cap);
  right = Math.min(right, cap);
  const total = Number(laneCount);
  if (Number.isInteger(total) && total >= 1) {
    left = Math.min(left, total - 1);
    right = Math.min(right, total - 1);
    while (left + right > total - 1) { if (left > right) left--; else right--; }
  }
  return left + right > 0 ? { left, right } : null;
}

/**
 * A car turning or crossing close to ours: an intersection or a turn, where lanes parallel to our path are wrong.
 * @param {Row[]} rows rows around the frame (`rowsAround`, a shorter time) @returns {boolean}
 */
export function acrossNear(rows) {
  return rows.some((r) => r.road_place === 'across' && !(Number(r.distance_m) > ACROSS_M));
}
