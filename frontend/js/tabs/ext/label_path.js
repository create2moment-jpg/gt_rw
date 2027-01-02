// @ts-check
/**
 * The path of one suspicious label, seen from above and fixed in the world (no DOM): which labels are drawn, what made the rule fire, and how it fits a picture.
 * Metres and radians, left and counter-clockwise positive. What is measured here must be the value of the rule (sensor_state/metrics/label_rules.py); when it
 * is not, nothing is marked. Drawing: label_path_view.js.
 */
import { sizeText } from './gt_quality_logic.js';

/** Columns of the stored facts that only this view needs. */
export const PATH_COLUMNS = ['length_m', 'width_m', 'yaw_deg'];
const AROUND = 5;                 // frames before and after
const NEAR_M = 20;
const LONG_ENOUGH_M = 2;          // a path shorter than this has no direction of its own
const ON_AFTER = 2, ON_WITHIN_M = 2;          // a track goes on in another one: label_rules.BROKEN_FRAMES, BROKEN_M
const TOLERANCE = /** @type {Record<string, number>} */ ({ turn_around: 1 });          // degrees; metres for the others
const TOLERANCE_M = 0.05;
const LEAST_PX_M = 9, MOST_PX_M = 16, NEAR_PX_M = 40, EDGE = 8;

/** @typedef {{x: number, y: number}} Point */
/** One label in the world; `yaw` and the size are null when they are not stored.
 * @typedef {Point & {frame: number, time: number, yaw: number | null, length: number | null, width: number | null, cls: string, track: string, key: string}} Spot */
/** What made the rule fire. `line`: where the label was expected; `from`, `to`: the measured distance, or the two ends of a gap.
 * @typedef {{kind: 'offset' | 'gap' | 'heading' | 'box', from?: Point, to?: Point, line?: Point[]}} Mark */
/** `direction`: points to the right in the picture; `second`: the other track of the suspicion; `others`: all other tracks.
 * `models`: a case without a label: the boxes of each model, `slot` its colour; `own` is then one box per frame, only to fit the picture.
 * `withLabel`: the models drawn beside the label of `own`, `missed` the labels a model did not see (page Scenarios). `fit`: the whole path, or what is around `now`; missing: as `fitPath` finds readable.
 * @typedef {{now: Spot, own: Spot[], second: Spot[], others: Spot[][], models?: {slot: number, boxes: Spot[], missed?: Spot[]}[], withLabel?: boolean, fit?: 'whole' | 'near', mark: Mark | null, text: string, alt: string, direction: number}} Path */

const finite = (/** @type {any[]} */ ...v) => v.every((x) => typeof x === 'number' && Number.isFinite(x));
const apart = (/** @type {Point} */ a, /** @type {Point} */ b) => Math.hypot(a.x - b.x, a.y - b.y);
const between = (/** @type {Point} */ a, /** @type {Point} */ b, /** @type {number} */ w) => ({ x: a.x + (b.x - a.x) * w, y: a.y + (b.y - a.y) * w });
const rad = (/** @type {number} */ deg) => (deg * Math.PI) / 180;
const median = (/** @type {number[]} */ v) => { const s = v.slice().sort((a, b) => a - b), i = s.length >> 1; return s.length % 2 ? s[i] : (s[i - 1] + s[i]) / 2; };
const count = (/** @type {number} */ n, /** @type {string} */ one) => `${n} ${one}${n === 1 ? '' : 's'}`;

/** A stored label in the world, null without a position of ours. @param {any} r row @param {any} e our position in its frame @returns {Spot | null} */
function spotOf(r, e) {
  if (!e || !finite(r.x_m, r.y_m, e.ego_x_m, e.ego_y_m, e.ego_yaw_deg)) return null;
  const c = Math.cos(rad(e.ego_yaw_deg)), s = Math.sin(rad(e.ego_yaw_deg)), number = (/** @type {any} */ v) => (finite(v) ? v : null);
  return { x: e.ego_x_m + r.x_m * c - r.y_m * s, y: e.ego_y_m + r.x_m * s + r.y_m * c, frame: r.frame_index, time: e.frame_time_ns / 1e9,
    yaw: finite(r.yaw_deg) ? rad(r.yaw_deg + e.ego_yaw_deg) : null, length: number(r.length_m), width: number(r.width_m), cls: r.class || '', track: r.track_id ? String(r.track_id) : '', key: r.object_key };
}

/**
 * @param {{rows: any[], ego: any[]}} stored every label of the recording with `PATH_COLUMNS`, and our position per frame (route `link`)
 * @param {{object_key: string, value: number | null, rule_note?: string}} c the case @param {string} rule @param {string} unit of the value
 * @returns {Path | {why: string}} `why`: what is missing, for people
 */
export function pathOf(stored, c, rule, unit) {
  const ego = new Map(stored.ego.map((e) => [e.frame_index, e])), row = stored.rows.find((r) => r.object_key === c.object_key);
  if (!row) return { why: 'No path: this label is not in the stored facts.' };
  const now = spotOf(row, ego.get(row.frame_index));
  if (!now) return { why: 'No path: our own position is missing in this frame.' };
  const track = now.track ? stored.rows.filter((r) => String(r.track_id) === now.track).sort((a, b) => a.frame_index - b.frame_index) : [row];
  const frames = [...new Set(stored.rows.map((r) => r.frame_index))].sort((a, b) => a - b), at = frames.indexOf(now.frame), i = track.indexOf(row);
  const first = Math.min(frames[Math.max(0, at - AROUND)], rule === 'hole' && i > 0 ? track[i - 1].frame_index : Infinity), last = frames[Math.min(frames.length - 1, at + AROUND)];
  const tracks = tracksOf(stored.rows, ego, first, last);
  const own = tracks.get(now.track || now.key) || [now], others = [...tracks.values()].filter((l) => l !== own), me = own.findIndex((s) => s.key === now.key);
  const beside = (/** @type {number} */ d) => (own[me + d]?.key === track[i + d]?.object_key ? own[me + d] : undefined);          // a label without our position is not skipped
  const found = RULES[rule]?.({ now: own[me], before: beside(-1), after: beside(1), track, others, frames, at, value: c.value, note: c.rule_note || '' }) || {};
  const second = found.second || [];
  if (own.length < 2 && !second.length) return { why: track.length > 1 ? 'No path: our own position is missing in the frames beside this one.' : 'No path: this object has a label in this frame only.' };
  // the picture must not show another number than the case
  const agrees = found.measured === undefined || (c.value !== null && Math.abs(found.measured - c.value) <= (TOLERANCE[rule] || TOLERANCE_M));
  const mark = agrees ? found.mark || null : null, text = agrees ? found.text?.(sizeText(c.value, unit)) || '' : 'path only, no such value here';
  const near = others.filter((l) => l !== second && l.some((s) => s.frame === now.frame && apart(s, now) < NEAR_M)).length;
  const alt = `The object from above: ${count(me, 'label')} before and ${own.length - 1 - me} after this frame.${text ? ` Marked: ${text}.` : ''} ${near ? `${count(near, 'other object')} within ${NEAR_M} m.` : `No other object within ${NEAR_M} m.`}`;
  return { now: own[me], own, second, others: others.filter((l) => l !== second), mark, text, alt, direction: directionOf(own, me) };
}

/** The labels of some frames by track, in the order of time. @param {any[]} rows @param {Map<number, any>} ego @param {number} first @param {number} last @returns {Map<string, Spot[]>} */
function tracksOf(rows, ego, first, last) {
  /** @type {Map<string, Spot[]>} */ const tracks = new Map();
  for (const r of rows) {
    const s = r.frame_index >= first && r.frame_index <= last ? spotOf(r, ego.get(r.frame_index)) : null;
    if (s) { const id = s.track || s.key, l = tracks.get(id); if (l) l.push(s); else tracks.set(id, [s]); }
  }
  for (const l of tracks.values()) l.sort((a, b) => a.frame - b.frame);
  return tracks;
}

/**
 * A case without a label: what each model sees there, and the labels around it. `boxes`: see `boxesOf`.
 * @param {{rows: any[], ego: any[]}} stored @param {any} c @returns {Path | {why: string}}
 */
export function pathOfBoxes(stored, c) {
  const ego = new Map(stored.ego.map((e) => [e.frame_index, e])), all = boxesOf(c);
  const here = all.find((b) => b.frame_index === c.frame_index), now = here ? spotOf(here, ego.get(c.frame_index)) : null;
  if (!now) return { why: 'No path: our own position is missing in this frame.' };
  const frames = [...new Set([...stored.ego.map((e) => e.frame_index), ...all.map((b) => b.frame_index)])].sort((a, b) => a - b), at = frames.indexOf(c.frame_index);
  const first = frames[Math.max(0, at - AROUND)], last = frames[Math.min(frames.length - 1, at + AROUND)];
  /** @type {Map<number, Spot[]>} */ const by = new Map();
  /** @type {Map<number, Spot>} */ const one = new Map([[now.frame, now]]);
  for (const b of all) {
    const s = b.frame_index >= first && b.frame_index <= last ? spotOf(b, ego.get(b.frame_index)) : null;
    if (!s) continue;
    by.set(b.slot, [...(by.get(b.slot) || []), s]);
    if (!one.has(s.frame)) one.set(s.frame, s);
  }
  const own = [...one.values()].sort((a, b) => a.frame - b.frame), me = own.indexOf(now), others = [...tracksOf(stored.rows, ego, first, last).values()];
  const near = others.filter((l) => l.some((s) => s.frame === now.frame && apart(s, now) < NEAR_M)).length;
  const models = [...by].map(([slot, boxes]) => ({ slot, boxes: boxes.sort((a, b) => a.frame - b.frame) })).sort((a, b) => a.slot - b.slot);
  return { now, own, second: [], others, models, mark: null, text: 'grey: labels',
    alt: `The place from above: the boxes of ${count(models.length, 'model')} in ${count(own.length, 'frame')}, no label. ${near ? `${count(near, 'labelled object')} within ${NEAR_M} m.` : `No labelled object within ${NEAR_M} m.`}`, direction: directionOf(own, me) };
}

/**
 * The boxes of the models of a case without a label, in the axes of our car at each frame: metres, degrees. `slot`: the place of the model in `seen_by`, the same in every view.
 * @param {any} c @returns {{model: string, slot: number, frame_index: number, x_m: number, y_m: number, z_m: number, length_m: number, width_m: number, height_m: number, yaw_deg: number, score: number, object_key: string}[]}
 */
export function boxesOf(c) {
  return (c.boxes || []).map((/** @type {any[]} */ [model, frame_index, x_m, y_m, z_m, length_m, width_m, height_m, yaw_deg, score]) => ({ model, slot: Math.max(0, c.seen_by.indexOf(model)), frame_index, x_m, y_m, z_m, length_m, width_m, height_m, yaw_deg, score, object_key: '' }));
}

/** @param {Spot[]} own @param {number} me @returns {number} */
function directionOf(own, me) {
  const a = own[0], b = own[own.length - 1];
  if (apart(a, b) > LONG_ENOUGH_M) return Math.atan2(b.y - a.y, b.x - a.x);
  return (own[me - 1] || own[me + 1] || own[me]).yaw ?? 0;          // the heading of this label may be the wrong one
}

/** @typedef {{now: Spot, before?: Spot, after?: Spot, track: any[], others: Spot[][], frames: number[], at: number, value: number | null, note: string}} Seen */
/** What each rule marks; `measured`: the value of the rule, found again from what is drawn. A rule that is not here, or finds nothing, gets the plain path.
 * @type {Record<string, (s: Seen) => {measured?: number, mark?: Mark, text?: (size: string) => string, second?: Spot[]}>} */
const RULES = {
  jump({ now, before, after }) {
    if (!before || !after) return { measured: NaN };
    const from = between(before, after, (now.time - before.time) / (after.time - before.time));
    return { measured: apart(from, now), mark: { kind: 'offset', from, to: now, line: [before, after] }, text: (size) => `${size} beside the line` };
  },
  turn_around({ now, before, after, value }) {
    const by = (/** @type {Spot | undefined} */ s) => { if (!s || now.yaw === null || s.yaw === null) return NaN; const d = now.yaw - s.yaw; return (Math.abs(Math.atan2(Math.sin(d), Math.cos(d))) * 180) / Math.PI; };
    const back = by(before), on = by(after);          // a label that is wrong from the start of the track on turns to the one after it
    return { measured: Math.abs(back - (value ?? NaN)) <= TOLERANCE.turn_around ? back : on, mark: { kind: 'heading' }, text: (size) => `turned by ${size}` };
  },
  class_change: ({ now, note }) => ({ mark: { kind: 'box' }, text: () => note || now.cls }),
  size_change({ now, track }) {
    const lengths = track.map((r) => r.length_m).filter((v) => finite(v));
    if (now.length === null || !lengths.length) return { measured: NaN };
    const usual = median(lengths), long = now.length;
    return { measured: Math.abs(long - usual), mark: { kind: 'box' }, text: () => `${long.toFixed(1)} m long, else ${usual.toFixed(1)} m` };
  },
  hole({ now, before, value }) {
    return before ? { mark: { kind: 'gap', from: before, to: now }, text: () => `${count(value || 0, 'frame')} without a label` } : { measured: NaN };
  },
  broken({ now, before, others, frames, at }) {
    if (!before) return { measured: NaN };
    const dt = now.time - before.time, soon = frames.slice(at + 1, at + 1 + ON_AFTER), start = frames[Math.max(0, at - AROUND)];
    /** @type {{off: number, from: Point, to: Spot, second: Spot[]} | null} */ let best = null;
    for (const l of others) {
      const s = l[0];
      if (!soon.includes(s.frame) || s.frame <= start || s.cls !== now.cls) continue;
      const w = (s.time - now.time) / dt, from = { x: now.x + (now.x - before.x) * w, y: now.y + (now.y - before.y) * w }, off = apart(from, s);
      if (off < (best ? best.off : ON_WITHIN_M)) best = { off, from, to: s, second: l };
    }
    return best ? { measured: best.off, mark: { kind: 'offset', from: best.from, to: best.to, line: [now, best.from] }, text: (size) => `new track, ${size} beside`, second: best.second } : { measured: NaN };
  },
  double({ now, others, value }) {
    /** @type {{off: number, to: Spot, second: Spot[]} | null} */ let best = null;
    for (const l of others) {
      const s = l.find((x) => x.frame === now.frame), off = s ? apart(s, now) : Infinity;
      if (s && s.cls !== 'Pedestrian' && (!best || Math.abs(off - (value || 0)) < Math.abs(best.off - (value || 0)))) best = { off, to: s, second: l };
    }
    return best ? { measured: best.off, mark: { kind: 'box' }, text: (size) => `two boxes, ${size} apart`, second: best.second } : { measured: NaN };
  },
};

/** The four corners of a label, [] when its size or heading is not stored. @param {Spot} s @returns {Point[]} */
export function cornersOf(s) {
  if (s.yaw === null || s.length === null || s.width === null) return [];
  const c = Math.cos(s.yaw), n = Math.sin(s.yaw), l = s.length / 2, w = s.width / 2;
  return [[l, w], [l, -w], [-l, -w], [-l, w]].map(([a, b]) => ({ x: s.x + a * c - b * n, y: s.y + a * n + b * c }));
}

/**
 * Where a point of the world is in the picture: the whole path when it stays readable, else what the rule is about and as much path as fits beside it.
 * @param {Path} p @param {number} width px @param {number} height px @returns {{scale: number, to: (q: Point) => [number, number]}} `scale`: px per metre
 */
export function fitPath(p, width, height) {
  const c = Math.cos(p.direction), s = Math.sin(p.direction), turn = (/** @type {Point} */ q) => ({ x: q.x * c + q.y * s, y: -q.x * s + q.y * c });
  const i = p.own.indexOf(p.now), m = p.mark;
  const must = [p.now, p.own[i - 1], p.own[i + 1], p.second.find((x) => x.frame >= p.now.frame)].filter((x) => !!x).flatMap((x) => [x, ...cornersOf(x)]);
  for (const q of [m?.from, m?.to, ...(m?.line || [])]) if (q) must.push(/** @type {any} */ (q));
  const frame = (/** @type {Point[]} */ points) => {
    const t = points.map(turn), x = t.map((q) => q.x), y = t.map((q) => q.y), x0 = Math.min(...x), x1 = Math.max(...x), y0 = Math.min(...y), y1 = Math.max(...y);
    return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, scale: Math.min((width - 2 * EDGE) / (x1 - x0 || 1), (height - 2 * EDGE) / (y1 - y0 || 1)) };
  };
  if (p.fit) {
    const beside = (p.models || []).flatMap((m) => m.boxes).filter((b) => p.fit === 'whole' || Math.abs(b.frame - p.now.frame) <= 1), shown = frame([...(p.fit === 'whole' ? p.own : must), ...beside]);
    return placed(shown, Math.min(shown.scale, p.fit === 'whole' ? MOST_PX_M : NEAR_PX_M));
  }
  const all = frame([...must, ...p.own.flatMap((x) => [x, ...cornersOf(x)]), ...p.second]), part = frame(must), whole = all.scale >= LEAST_PX_M;
  const mid = whole ? all : part, scale = whole ? Math.min(all.scale, p.models ? LEAST_PX_M : MOST_PX_M) : Math.min(part.scale, LEAST_PX_M);
  return placed(mid, scale);

  function placed(/** @type {Point} */ middle, /** @type {number} */ px) {
    return { scale: px, to: (/** @type {Point} */ q) => { const t = turn(q); return /** @type {[number, number]} */ ([width / 2 + (t.x - middle.x) * px, height / 2 - (t.y - middle.y) * px]); } };
  }
}

/** The length of the scale bar in metres, at most `most` px long. @param {number} scale px per metre @param {number} most px @param {boolean} [far] long paths: up to 100 m */
export const barMetres = (scale, most, far = false) => [...(far ? [100, 50] : []), 20, 10, 5, 2, 1].find((m) => m * scale <= most) || 1;
