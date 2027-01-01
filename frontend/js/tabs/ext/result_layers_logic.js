// @ts-check
/**
 * Result layers, pure logic (no DOM): N model results on one sequence. Design and frozen data contract: docs/architecture/RESULT_LAYERS.md
 * (section 3 semantics, section 8 contract, version 1). The backend stores matching; this file only re-labels under a score limit and counts.
 *
 * PUBLIC API (all functions are pure; `sel` is a bit mask of layer indices, bit i = layer i, at most 30 layers):
 *   makeLayerSet(rec, infos?)                    contract JSON -> LayerSet (typed columns, per-frame index). Throws Error on a broken column.
 *   defaultLimits(set)                           Limit[] per layer: its release score (one number or one per class), else its stored floor
 *   evaluate(set, limits, prev?)                 -> Evaluation: status of every box and label per layer under its own limit
 *                                                (pass the previous Evaluation: layers whose limit did not move are reused)
 *   commonGround(set, limits, sel)               -> Ground: frames all selected layers evaluated, labels all support, floor = highest
 *                                                stored floor; `limits` = effective limits (>= floor); `left` = what was left out
 *   frameDraw(set, ev, sel, frame, mode, opts?)  -> FrameDraw: labels with found-by mask + boxes to draw, mode 'normal' | 'solo' | 'diff'
 *   frameSummary(set, ev, sel, dis?)             -> FrameSummary: per layer per frame hit / miss / false counts + disagreement per frame (strip)
 *   disagreements(set, ev, sel)                  -> Disagreements: ordered events (labels found by some, boxes found by some, label-free clusters)
 *   stepDisagreement(dis, frame, dir, from?)     -> event index or -1 (next dir=+1 / previous dir=-1 from a frame, or from an event index)
 *   sequenceCounts(set, limits, sel, scope, prev?) -> Counts: P, R, F1, false boxes, found only / missed only per layer; scope 'common' | 'own'
 *   labelFreeSummary(set, ev, sel)               -> LabelFree: agree / partial / single clusters (no hit or miss wording)
 *   pairFacts(set, ev, frame, ref)               -> PairFacts: distance and yaw difference between models and to the label (card)
 *   clusterFacts(set, ev, frame, cluster, layers) -> what every layer has at a chosen box without a label (card, tooltip)
 *   keepEvent(before, index, after)              the same disagreement in a new list, or -1
 *   nameLayers(infos)                            names and lines that tell two results of one model apart
 *   plainName(info)                              the name of a model, or config and checkpoint for a name like "night"
 *   chooseLayers(all, o)                         which results are loaded when there are more than the player can show
 *   class Latest                                 only the newest of several requests counts
 *   maskOf(indices), popcount(mask), hasBit(mask, i), bitsOf(mask)   mask helpers
 *
 * Status codes (Uint8Array values, names in BOX_NAMES / LABEL_NAMES):
 *   BOX   HIT 0 (paired with a supported label, score >= limit)   FALSE 1 (no label, score >= limit)   BELOW 2 (score < limit)
 *         OUT 3 (not counted: frame not evaluated, box marked unsupported, or paired with an ignored / unsupported label)
 *   LABEL HIT 0   MISS_LOW 1 (a pair exists, score < limit)   MISS_NONE 2 (nothing)   NOT_EVAL 3 (layer did not evaluate the frame: no miss)
 *         UNSUPPORTED 4 (layer does not support this label: range or class, no miss)   IGNORED 5 (ignore label, never counted)
 * Wrong class: a label without a hit that has a false box of ANOTHER class within the match distance was seen, but named wrong. It stays a miss and the box
 * stays a false box (precision and recall do not change); `LayerStatus.other` says which box it is, so that it is told apart from "not detected".
 * A score equal to the limit counts as found (>=). "Box" values are indices into the layer's own box columns; "label" values index set.labels.
 * Distances and yaw differences are BEV (x, y in car coordinates) in metres / radians, yaw wrapped to (-pi, pi].
 * Speed: evaluate is O(boxes) and allocation free per layer; 60 frames x 8 layers x 224 boxes is about 1 ms. Nothing here keeps state.
 */

/** @typedef {{frame_key?: string, index?: number, time_ns?: number}} FrameRec */
/**
 * Contract layer info (section 8, `layers` of the layers route).
 * @typedef {{id: string, run_id?: string, name?: string, model_key?: string, role?: string, slot?: number, line?: string, score_floor?: number,
 *   release_score?: number | Record<string, number> | null, release_base?: number, family?: string, distances?: number[], limits?: any, evaluated_frames?: number, synthetic?: boolean}} LayerInfo
 */
/**
 * Contract recording (section 8, `recording` route), parsed JSON.
 * @typedef {{frames?: FrameRec[], labels?: Record<string, any[]>, layers?: Record<string, {evaluated?: number[], boxes?: Record<string, any[]>, label_state?: {supported?: number[]}}>, truncated?: boolean, distance?: number, recording_key?: string}} RecordingJson
 */
/**
 * @typedef {object} Labels
 * @property {number} n
 * @property {string[]} objectKey
 * @property {Int32Array} frame                     position in frames
 * @property {string[]} cls
 * @property {any[]} track
 * @property {Uint8Array} ignore
 * @property {{x: Float64Array, y: Float64Array, yaw: Float64Array} | null} geom  only when the backend adds x, y, yaw columns (not in contract v1)
 * @property {Int32Array} start                     labels of frame f are order[start[f] .. start[f+1])
 * @property {Int32Array} order
 */
/**
 * @typedef {object} Layer
 * @property {string} id
 * @property {number} index                         bit position in masks
 * @property {LayerInfo} info
 * @property {string} name
 * @property {number} floor                         lowest stored score
 * @property {Limit} release                        the limit the stored rows were made with
 * @property {Region} region                       where the run could have a box: range and classes of its limits
 * @property {number} n                             boxes
 * @property {Uint8Array} evaluated                 per frame
 * @property {Uint8Array} labelSupported            per label
 * @property {Int32Array} labelWhy                   per label, why it is not supported (`label_why` of port.py), 0 = it is, or not told
 * @property {Int32Array} pairBox                   per label: box paired with it (highest score) or -1
 * @property {Int32Array} start                     boxes of frame f are order[start[f] .. start[f+1])
 * @property {Int32Array} order
 * @property {{key: any[], frame: Int32Array, cls: string[], score: Float64Array, x: Float64Array, y: Float64Array, z: Float64Array, l: Float64Array,
 *   w: Float64Array, h: Float64Array, yaw: Float64Array, track: any[], label: Int32Array, cluster: Int32Array, supported: Uint8Array}} box
 */
/**
 * @typedef {object} LayerSet
 * @property {number} nFrames
 * @property {FrameRec[]} frames
 * @property {Labels} labels
 * @property {boolean} labelFree                    no label that counts (none, or all ignored): use labelFreeSummary wording
 * @property {Layer[]} layers
 * @property {boolean} truncated
 * @property {number} distance                      match distance in m, the reach of a box with the wrong class too
 */
/** One score limit for every class, or one per class with `base` for the others. @typedef {number | {base: number, by: Record<string, number>}} Limit */
/** Unknown sides are infinite, unknown classes null. @typedef {{x0: number, x1: number, y0: number, y1: number, classes: Set<string> | null}} Region */
/**
 * other: per label without a hit the box with the wrong class on it, else -1. otherOf: per box the label it names wrong, else -1. One box explains one label.
 * @typedef {{limit: Limit, box: Uint8Array, label: Uint8Array, other: Int32Array, otherOf: Int32Array}} LayerStatus
 */
/** @typedef {{set: LayerSet, limits: Limit[], layers: LayerStatus[]}} Evaluation */
/**
 * @typedef {object} Ground
 * @property {Uint8Array} frames                    1 = every selected layer evaluated it
 * @property {Uint8Array} labels                    1 = in a common frame, not ignored, supported by all selected layers
 * @property {number} floor                         highest of the lowest stored scores of the selected layers
 * @property {Limit[]} limits                       effective limit per layer: max(limit, floor); unselected layers keep theirs
 * @property {number[]} raised                      layers whose limit had to be raised to the floor
 * @property {Region} region                       range and classes every selected layer covers: a false box outside does not count
 * @property {Evaluation} ev                        the statuses under the effective limits
 * @property {{frames: number, framesTotal: number, labels: number, labelsTotal: number,
 *   falseBoxes: number, byLayer: {layer: number, notEvaluated: number, unsupported: number, falseBoxes: number}[]}} left   what was left out (counts)
 */
/**
 * One label to draw. state: 'all' every layer that covers it found it, 'some' partly, 'none' missed by all, 'open' no shown layer
 * evaluated the frame or covers the label: nobody missed it.
 * @typedef {{label: number, objectKey: string, cls: string, mask: number, evalMask: number, missLowMask: number, state: 'all' | 'some' | 'none' | 'open'}} DrawLabel
 */
/**
 * One model box to draw. status is a BOX code. mask = layers holding a false box in the same cluster (false boxes only, else own bit);
 * shared = popcount(mask) (the count tag).
 * @typedef {{layer: number, box: number, status: number, label: number, cluster: number, mask: number, shared: number}} DrawBox
 */
/** @typedef {{frame: number, mode: 'normal' | 'solo' | 'diff', evalMask: number, notEvaluated: boolean, labels: DrawLabel[], boxes: DrawBox[]}} FrameDraw */
/**
 * kind 'label' (ref = label index), 'false' (ref = cluster id, false box not held by all covering layers), 'cluster' (label-free, ref = cluster id).
 * why: 'class' = a model that did not find the label has a box with the wrong class there, 'missed' = no box, 'false' = a box without an object ('cluster' without labels).
 * @typedef {{frame: number, kind: 'label' | 'false' | 'cluster', why: Why, ref: number, mask: number, evalMask: number}} DisagreementEvent
 */
/** @typedef {{events: DisagreementEvent[], perFrame: Int32Array, frames: number[]}} Disagreements  frames = distinct frame numbers with an event, ascending */
/** @typedef {'missed' | 'class' | 'false' | 'cluster'} Why */
/** miss: not detected; other: detected with the wrong class; fals: false boxes without those. @typedef {{layer: number, evaluated: Uint8Array, hit: Int32Array, miss: Int32Array, other: Int32Array, fals: Int32Array}} SummaryRow */
/** @typedef {{rows: SummaryRow[], disagree: Int32Array}} FrameSummary  rows follow the selected layers in index order */
/**
 * @typedef {{layer: number, frames: number, labels: number, tp: number, fn: number, fp: number, missLow: number, missNone: number, wrongClass: number,
 *   precision: number | null, recall: number | null, f1: number | null, falseBoxes: number, onlyHit: number, onlyMiss: number, outside: number}} CountRow
 */
/** @typedef {{scope: 'common' | 'own', rows: CountRow[], ground: Ground | null, ev: Evaluation}} Counts */
/** @typedef {{agree: number, partial: number, single: number, perLayer: {layer: number, boxes: number, agree: number, partial: number, single: number}[]}} LabelFree */
/**
 * ref: {label: index} or {cluster: id}. dLabel / dyawLabel are null unless labels carry geometry (set.labels.geom).
 * @typedef {{kind: 'label' | 'cluster', frame: number, label: number, members: {layer: number, box: number, score: number, status: number, x: number, y: number, z: number, yaw: number,
 *   dLabel: number | null, dyawLabel: number | null}[], pairs: {a: number, b: number, dist: number, dyaw: number}[]}} PairFacts
 */

export const BOX = Object.freeze({ HIT: 0, FALSE: 1, BELOW: 2, OUT: 3 });
export const LABEL = Object.freeze({ HIT: 0, MISS_LOW: 1, MISS_NONE: 2, NOT_EVAL: 3, UNSUPPORTED: 4, IGNORED: 5 });
export const BOX_NAMES = Object.freeze(['hit', 'false', 'below', 'out']);
export const LABEL_NAMES = Object.freeze(['hit', 'score too low', 'nothing', 'not evaluated', 'unsupported', 'ignored']);
export const MAX_LAYERS = 30;

/** @param {number[]} indices @returns {number} */
export function maskOf(indices) { let m = 0; for (const i of indices) m |= 1 << i; return m; }
/** @param {number} m @returns {number} */
export function popcount(m) { let c = 0; while (m) { m &= m - 1; c++; } return c; }
/** @param {number} m @param {number} i */
export function hasBit(m, i) { return (m >> i & 1) === 1; }
/** @param {number} m @returns {number[]} indices set in the mask, ascending */
export function bitsOf(m) { const r = []; for (let i = 0; m; i++, m >>>= 1) if (m & 1) r.push(i); return r; }

/** @param {number} a @returns {number} wrapped to (-pi, pi] */
function wrapPi(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a <= -Math.PI) a += 2 * Math.PI; return a; }

/**
 * @param {any[] | undefined} a column
 * @param {number} n expected length
 * @param {string} what
 * @param {number} fill value when the column is missing
 */
function f64(a, n, what, fill = 0) {
  const o = new Float64Array(n);
  if (!a) { if (fill) o.fill(fill); return o; }
  if (a.length !== n) throw new Error(`result layers: column ${what} has ${a.length} values, expected ${n}`);
  for (let i = 0; i < n; i++) { const v = Number(a[i]); o[i] = Number.isFinite(v) ? v : fill; }
  return o;
}
/** @param {any[] | undefined} a @param {number} n @param {string} what @param {number} fill */
function i32(a, n, what, fill) {
  const o = new Int32Array(n);
  if (!a) { o.fill(fill); return o; }
  if (a.length !== n) throw new Error(`result layers: column ${what} has ${a.length} values, expected ${n}`);
  for (let i = 0; i < n; i++) { const v = Number(a[i]); o[i] = Number.isFinite(v) ? v | 0 : fill; }
  return o;
}
/** @param {any[] | undefined} a @param {number} n @param {string} what @param {number} fill */
function u8(a, n, what, fill) {
  const o = new Uint8Array(n);
  if (!a) { o.fill(fill); return o; }
  if (a.length !== n) throw new Error(`result layers: column ${what} has ${a.length} values, expected ${n}`);
  for (let i = 0; i < n; i++) o[i] = a[i] ? 1 : 0;
  return o;
}
/** @param {any[] | undefined} a @param {number} n @param {string} what @returns {any[]} */
function list(a, n, what) {
  if (!a) return new Array(n).fill(null);
  if (a.length !== n) throw new Error(`result layers: column ${what} has ${a.length} values, expected ${n}`);
  return a;
}

/**
 * Per-frame index (counting sort): items of frame f are order[start[f] .. start[f+1]); items with a frame outside 0..nFrames-1 are left out.
 * @param {Int32Array} frame @param {number} nFrames @returns {{start: Int32Array, order: Int32Array}}
 */
function frameIndex(frame, nFrames) {
  const start = new Int32Array(nFrames + 1);
  for (let i = 0; i < frame.length; i++) { const f = frame[i]; if (f >= 0 && f < nFrames) start[f + 1]++; }
  for (let f = 0; f < nFrames; f++) start[f + 1] += start[f];
  const fill = start.slice(0, nFrames), order = new Int32Array(start[nFrames]);
  for (let i = 0; i < frame.length; i++) { const f = frame[i]; if (f >= 0 && f < nFrames) order[fill[f]++] = i; }
  return { start, order };
}

/**
 * Build the layer set from the contract JSON. Layers follow `infos` order when given (ids missing from the recording become empty
 * layers that evaluated nothing), else the key order of rec.layers.
 * @param {RecordingJson} rec
 * @param {LayerInfo[]} [infos]
 * @returns {LayerSet}
 */
export function makeLayerSet(rec, infos) {
  const frames = rec.frames || [], nF = frames.length;
  const L = rec.labels || {}, nL = (L.frame || []).length;
  const lf = i32(L.frame, nL, 'labels.frame', -1);
  const lidx = frameIndex(lf, nF);
  const geom = L.x && L.y && L.yaw ? { x: f64(L.x, nL, 'labels.x'), y: f64(L.y, nL, 'labels.y'), yaw: f64(L.yaw, nL, 'labels.yaw') } : null;
  /** @type {Labels} */
  const labels = { n: nL, objectKey: list(L.object_key, nL, 'labels.object_key'), frame: lf, cls: list(L.class, nL, 'labels.class'), track: list(L.track, nL, 'labels.track'),
    ignore: u8(L.ignore, nL, 'labels.ignore', 0), geom, start: lidx.start, order: lidx.order };
  let counted = 0;
  for (let l = 0; l < nL; l++) if (!labels.ignore[l] && lf[l] >= 0 && lf[l] < nF) counted++;
  const recLayers = rec.layers || {};
  const metas = infos && infos.length ? infos : Object.keys(recLayers).map((id) => /** @type {LayerInfo} */ ({ id }));
  if (metas.length > MAX_LAYERS) throw new Error(`result layers: at most ${MAX_LAYERS} layers, got ${metas.length}`);
  const layers = metas.map((info, index) => {
    const d = recLayers[info.id] || {}, b = d.boxes || {}, n = (b.frame || []).length;
    const frame = i32(b.frame, n, 'boxes.frame', -1), score = f64(b.score, n, 'boxes.score');
    let floor = Number(info.score_floor);
    if (!Number.isFinite(floor)) { floor = n ? Infinity : 0; for (let i = 0; i < n; i++) if (score[i] < floor) floor = score[i]; }
    const label = i32(b.label, n, 'boxes.label', -1);
    const pairBox = new Int32Array(nL).fill(-1);
    for (let i = 0; i < n; i++) {
      const l = label[i];
      if (l >= 0 && l < nL && (pairBox[l] < 0 || score[i] > score[pairBox[l]])) pairBox[l] = i;
    }
    const ev = d.evaluated ? u8(d.evaluated, nF, `layers.${info.id}.evaluated`, 0) : new Uint8Array(nF);
    const idx = frameIndex(frame, nF), rs = info.release_score;
    /** @type {Limit} */ let release = typeof rs === 'number' && Number.isFinite(rs) ? rs : floor;
    if (rs && typeof rs === 'object') {
      const by = Object.fromEntries(Object.entries(rs).filter(([, v]) => Number.isFinite(v))), v = Object.values(by);
      if (v.length) release = { base: Number.isFinite(info.release_base) ? Number(info.release_base) : Math.min(...v), by };
    }
    return /** @type {Layer} */ ({
      id: info.id, index, info, name: info.name || info.id, floor, release, region: regionOf(info.limits), n, evaluated: ev,
      labelSupported: u8(d.label_state && d.label_state.supported, nL, `layers.${info.id}.label_state.supported`, 1), labelWhy: i32(d.label_state && d.label_state.why, nL, `layers.${info.id}.label_state.why`, 0), pairBox, start: idx.start, order: idx.order,
      box: { key: list(b.key, n, 'boxes.key'), frame, cls: list(b.class, n, 'boxes.class'), score, x: f64(b.x, n, 'boxes.x'), y: f64(b.y, n, 'boxes.y'), z: f64(b.z, n, 'boxes.z'),
        l: f64(b.l, n, 'boxes.l'), w: f64(b.w, n, 'boxes.w'), h: f64(b.h, n, 'boxes.h'), yaw: f64(b.yaw, n, 'boxes.yaw'), track: list(b.track, n, 'boxes.track'),
        label, cluster: i32(b.cluster, n, 'boxes.cluster', -1), supported: u8(b.supported, n, 'boxes.supported', 1) },
    });
  });
  return { nFrames: nF, frames, labels, labelFree: counted === 0, layers, truncated: !!rec.truncated, distance: Number(rec.distance) > 0 ? Number(rec.distance) : 2 };
}

/** @param {any} [limits] the limits of a run (range_x_min_m ..., classes) @returns {Region} */
export function regionOf(limits) {
  const l = limits || {}, n = (/** @type {any} */ v, /** @type {number} */ other) => (typeof v === 'number' && Number.isFinite(v) ? v : other);
  return { x0: n(l.range_x_min_m, -Infinity), x1: n(l.range_x_max_m, Infinity), y0: n(l.range_y_min_m, -Infinity), y1: n(l.range_y_max_m, Infinity),
    classes: Array.isArray(l.classes) ? new Set(l.classes) : null };
}

/** What all of them cover. @param {Region[]} rs @returns {Region} */
export function sharedRegion(rs) {
  const out = regionOf();
  for (const r of rs) {
    out.x0 = Math.max(out.x0, r.x0); out.x1 = Math.min(out.x1, r.x1); out.y0 = Math.max(out.y0, r.y0); out.y1 = Math.min(out.y1, r.y1);
    const have = out.classes, more = r.classes;
    if (more) out.classes = have ? new Set([...have].filter((c) => more.has(c))) : more;
  }
  return out;
}

/** The borders belong to the range, as in the stored results. @param {Region} r @param {number} x @param {number} y @param {string} cls */
export function inRegion(r, x, y, cls) { return x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1 && (!r.classes || r.classes.has(cls)); }

/** @param {LayerSet} set @returns {Limit[]} release score per layer (one per class where the run was matched so), else the stored floor */
export function defaultLimits(set) { return set.layers.map((ly) => ly.release); }

/** The score a box of this class needs. @param {Limit} limit @param {string} cls */
export function limitFor(limit, cls) { return typeof limit === 'number' ? limit : limit.by[cls] ?? limit.base; }

/** @param {Limit} limit @param {number} floor @returns {Limit} the same object when nothing is under the floor */
function atLeast(limit, floor) {
  if (typeof limit === 'number') return Math.max(limit, floor);
  if (limit.base >= floor && Object.values(limit.by).every((v) => v >= floor)) return limit;
  return { base: Math.max(limit.base, floor), by: Object.fromEntries(Object.entries(limit.by).map(([c, v]) => [c, Math.max(v, floor)])) };
}

/** @param {any} v @returns {v is Limit} */
const isLimit = (v) => Number.isFinite(v) || !!(v && typeof v === 'object' && v.by);

/** @param {LayerSet} set @param {Layer} ly @param {Limit} limit @returns {LayerStatus} */
function layerStatus(set, ly, limit) {
  const lab = set.labels, nL = lab.n, bx = ly.box;
  const label = new Uint8Array(nL), box = new Uint8Array(ly.n);
  const need = typeof limit === 'number' ? () => limit : (/** @type {number} */ i) => limitFor(limit, bx.cls[i]);
  for (let l = 0; l < nL; l++) {
    const f = lab.frame[l];
    if (f < 0 || f >= set.nFrames || !ly.evaluated[f]) label[l] = LABEL.NOT_EVAL;
    else if (lab.ignore[l]) label[l] = LABEL.IGNORED;
    else if (!ly.labelSupported[l]) label[l] = LABEL.UNSUPPORTED;
    else {
      const p = ly.pairBox[l];
      label[l] = p < 0 ? LABEL.MISS_NONE : bx.score[p] >= need(p) ? LABEL.HIT : LABEL.MISS_LOW;
    }
  }
  for (let i = 0; i < ly.n; i++) {
    const f = bx.frame[i], l = bx.label[i];
    if (f < 0 || f >= set.nFrames || !ly.evaluated[f]) { box[i] = BOX.OUT; continue; }
    if (l >= 0 && l < nL) {
      const ls = label[l];
      box[i] = ls === LABEL.IGNORED || ls === LABEL.UNSUPPORTED || ls === LABEL.NOT_EVAL ? BOX.OUT : bx.score[i] >= need(i) ? BOX.HIT : BOX.BELOW;
    } else if (!bx.supported[i]) box[i] = BOX.OUT;
    else box[i] = bx.score[i] >= need(i) ? BOX.FALSE : BOX.BELOW;
  }
  return { limit, box, label, ...wrongClass(set, ly, box, label) };
}

/**
 * Pairs every label without a hit with the nearest false box of another class, nearest pairs first, each box and label once.
 * @param {LayerSet} set @param {Layer} ly @param {Uint8Array} box @param {Uint8Array} label @returns {{other: Int32Array, otherOf: Int32Array}}
 */
function wrongClass(set, ly, box, label) {
  const lab = set.labels, g = lab.geom, bx = ly.box, other = new Int32Array(lab.n).fill(-1), otherOf = new Int32Array(ly.n).fill(-1);
  if (!g) return { other, otherOf };
  for (let f = 0; f < set.nFrames; f++) {
    if (!ly.evaluated[f]) continue;
    /** @type {number[]} */ const free = [];
    for (let k = ly.start[f]; k < ly.start[f + 1]; k++) if (box[ly.order[k]] === BOX.FALSE) free.push(ly.order[k]);
    if (!free.length) continue;
    /** @type {[number, number, number][]} */ const near = [];
    for (let k = lab.start[f]; k < lab.start[f + 1]; k++) {
      const l = lab.order[k];
      if (label[l] !== LABEL.MISS_LOW && label[l] !== LABEL.MISS_NONE) continue;
      for (const b of free) { const d = Math.hypot(bx.x[b] - g.x[l], bx.y[b] - g.y[l]); if (d <= set.distance && bx.cls[b] !== lab.cls[l]) near.push([d, l, b]); }
    }
    near.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    for (const [, l, b] of near) if (other[l] < 0 && otherOf[b] < 0) { other[l] = b; otherOf[b] = l; }
  }
  return { other, otherOf };
}

/**
 * Status of every box and label of every layer under its own limit.
 * @param {LayerSet} set @param {ArrayLike<Limit>} limits one per layer @param {Evaluation | null} [prev] reuse layers whose limit did not change
 * @returns {Evaluation}
 */
export function evaluate(set, limits, prev) {
  const lim = set.layers.map((ly, i) => (isLimit(limits[i]) ? limits[i] : ly.floor));
  const reuse = prev && prev.set === set;
  return { set, limits: lim, layers: set.layers.map((ly, i) => (reuse && /** @type {Evaluation} */ (prev).limits[i] === lim[i] ? /** @type {Evaluation} */ (prev).layers[i] : layerStatus(set, ly, lim[i]))) };
}

/**
 * Common ground of the selected layers: frames all evaluated, labels all support, and for false boxes the range and classes all cover (a wider model
 * is not punished for boxes the other could not have). With nothing selected every frame and label is left out.
 * @param {LayerSet} set @param {ArrayLike<Limit>} limits @param {number} sel @param {Evaluation | null} [prev] @returns {Ground}
 */
export function commonGround(set, limits, sel, prev = null) {
  const nF = set.nFrames, nL = set.labels.n, picks = set.layers.filter((ly) => hasBit(sel, ly.index));
  const frames = new Uint8Array(nF), labels = new Uint8Array(nL);
  let floor = 0;
  for (const ly of picks) if (ly.floor > floor) floor = ly.floor;
  let framesN = 0, labelsN = 0, labelsTotal = 0;
  for (let f = 0; f < nF; f++) { if (picks.length && picks.every((ly) => ly.evaluated[f])) { frames[f] = 1; framesN++; } }
  for (let l = 0; l < nL; l++) {
    const f = set.labels.frame[l];
    if (set.labels.ignore[l] || f < 0 || f >= nF) continue;
    labelsTotal++;
    if (frames[f] && picks.every((ly) => ly.labelSupported[l])) { labels[l] = 1; labelsN++; }
  }
  const given = set.layers.map((ly, i) => (isLimit(limits[i]) ? limits[i] : ly.floor));
  const eff = given.map((v, i) => (hasBit(sel, i) ? atLeast(v, floor) : v)), raised = picks.map((ly) => ly.index).filter((i) => eff[i] !== given[i]);
  const ev = evaluate(set, eff, prev), region = sharedRegion(picks.map((ly) => ly.region));
  const byLayer = picks.map((ly) => {
    let ne = 0, un = 0;
    for (let f = 0; f < nF; f++) if (!ly.evaluated[f]) ne++;
    for (let l = 0; l < nL; l++) if (!set.labels.ignore[l] && ly.evaluated[set.labels.frame[l]] && !ly.labelSupported[l]) un++;
    let fb = 0;
    const st = ev.layers[ly.index].box, b = ly.box;
    for (let i = 0; i < ly.n; i++) if (st[i] === BOX.FALSE && frames[b.frame[i]] && !inRegion(region, b.x[i], b.y[i], b.cls[i])) fb++;
    return { layer: ly.index, notEvaluated: ne, unsupported: un, falseBoxes: fb };
  });
  return { frames, labels, floor, limits: eff, raised, region, ev,
    left: { frames: nF - framesN, framesTotal: nF, labels: labelsTotal - labelsN, labelsTotal, falseBoxes: byLayer.reduce((n, b) => n + b.falseBoxes, 0), byLayer } };
}

/** @param {LayerSet} set @param {number} sel @param {number} f @returns {number} selected layers that evaluated frame f */
function evalMaskOf(set, sel, f) {
  let m = 0;
  for (const ly of set.layers) if (hasBit(sel, ly.index) && ly.evaluated[f]) m |= 1 << ly.index;
  return m;
}

/** @param {number} st label status */
const covers = (st) => st === LABEL.HIT || st === LABEL.MISS_LOW || st === LABEL.MISS_NONE;

/**
 * Found-by mask of a label over the selected layers: mask = layers that found it, evalMask = layers that cover it, lowMask = layers that missed it "score too low".
 * @param {Evaluation} ev @param {number} sel @param {number} l
 */
function labelMask(ev, sel, l) {
  let mask = 0, evalMask = 0, lowMask = 0;
  const layers = ev.layers;
  for (let i = 0; i < layers.length; i++) {
    if (!hasBit(sel, i)) continue;
    const st = layers[i].label[l];
    if (!covers(st)) continue;
    evalMask |= 1 << i;
    if (st === LABEL.HIT) mask |= 1 << i;
    else if (st === LABEL.MISS_LOW) lowMask |= 1 << i;
  }
  return { mask, evalMask, lowMask };
}

/**
 * Boxes of one frame with a status in `codes` (bit set of BOX codes) from the selected layers, grouped by cluster (cluster < 0 stays alone).
 * @param {LayerSet} set @param {Evaluation} ev @param {number} sel @param {number} f @param {number} codes
 * @returns {{cluster: number, mask: number, items: {layer: number, box: number}[]}[]}
 */
export function groupBoxes(set, ev, sel, f, codes) {
  /** @type {Map<number, {cluster: number, mask: number, items: {layer: number, box: number}[]}>} */
  const byId = new Map();
  /** @type {{cluster: number, mask: number, items: {layer: number, box: number}[]}[]} */
  const out = [];
  for (const ly of set.layers) {
    if (!hasBit(sel, ly.index) || !ly.evaluated[f]) continue;
    const st = ev.layers[ly.index].box;
    for (let k = ly.start[f]; k < ly.start[f + 1]; k++) {
      const b = ly.order[k];
      if (!(codes >> st[b] & 1)) continue;
      const c = ly.box.cluster[b];
      let g = c >= 0 ? byId.get(c) : undefined;
      if (!g) { g = { cluster: c, mask: 0, items: [] }; out.push(g); if (c >= 0) byId.set(c, g); }
      g.mask |= 1 << ly.index;
      g.items.push({ layer: ly.index, box: b });
    }
  }
  return out;
}
/**
 * Layers that could have the box of a group: they evaluated the frame and cover its place and class. A layer that cannot have it does not differ.
 * @param {LayerSet} set @param {number} em layers that evaluated the frame @param {{mask: number, items: {layer: number, box: number}[]}} g @returns {number}
 */
export function groupCover(set, em, g) {
  const it = g.items[0], b = set.layers[it.layer].box;
  let m = g.mask;
  for (const i of bitsOf(em & ~g.mask)) if (inRegion(set.layers[i].region, b.x[it.box], b.y[it.box], b.cls[it.box])) m |= 1 << i;
  return m;
}
const CODE_FALSE = 1 << BOX.FALSE, CODE_COUNTED = (1 << BOX.FALSE) | (1 << BOX.HIT);

/**
 * What to draw in one frame (section 3). normal: labels with found-by mask; model boxes only for labels found by some, and every false box (one per
 * layer of a shared cluster, `shared` = count tag). solo (opts.solo = layer index): that layer alone, all its hit and false boxes. diff: only what
 * the selected layers do not agree on (labels found by some, false boxes not held by every covering layer). opts.showBelow adds boxes under the limit,
 * opts.showHits (normal) the box of every found label too. With one model 'diff' is the model against the labels: what it did not find and its false boxes.
 * opts.why: 'diff' shows only this kind of difference. opts.only: only these labels and clusters, with the boxes of every model on them.
 * @param {LayerSet} set @param {Evaluation} ev @param {number} sel visible layers @param {number} frame
 * @param {'normal' | 'solo' | 'diff'} [mode] @param {{solo?: number, showBelow?: boolean, showHits?: boolean, why?: Why | '', only?: {labels: Set<number>, clusters: Set<number>} | null}} [opts]
 * @returns {FrameDraw}
 */
export function frameDraw(set, ev, sel, frame, mode = 'normal', opts = {}) {
  const solo = mode === 'solo';
  const s = solo ? (opts.solo !== undefined && opts.solo >= 0 ? 1 << opts.solo : 0) : sel;
  const em = frame >= 0 && frame < set.nFrames ? evalMaskOf(set, s, frame) : 0;
  /** @type {FrameDraw} */
  const out = { frame, mode, evalMask: em, notEvaluated: em === 0, labels: [], boxes: [] };
  const lab = set.labels;
  if (frame < 0 || frame >= set.nFrames) return out;
  /** @type {Map<number, 'all' | 'some' | 'none'>} */
  const states = new Map(), drawn = new Set(), wanted = popcount(s) === 1 && !set.labelFree ? 'none' : 'some';
  for (let k = lab.start[frame]; k < lab.start[frame + 1]; k++) {
    const l = lab.order[k], m = labelMask(ev, s, l);
    if (lab.ignore[l] || (opts.only && !opts.only.labels.has(l))) continue;
    if (!m.evalMask) {                   // nobody could judge it: it stays on screen, but it is no miss
      if (mode !== 'diff') out.labels.push({ label: l, objectKey: lab.objectKey[l], cls: lab.cls[l], mask: 0, evalMask: 0, missLowMask: 0, state: 'open' });
      continue;
    }
    const state = m.mask === m.evalMask ? 'all' : m.mask === 0 ? 'none' : 'some';
    states.set(l, state);
    if (mode === 'diff' && (state !== wanted || (opts.why && opts.why !== whyOf(ev, m.evalMask & ~m.mask, l)))) continue;
    drawn.add(l);
    out.labels.push({ label: l, objectKey: lab.objectKey[l], cls: lab.cls[l], mask: m.mask, evalMask: m.evalMask, missLowMask: m.lowMask, state });
  }
  const several = popcount(em) >= 2;
  if (!em) return out;
  for (const ly of set.layers) {
    if (!hasBit(s, ly.index) || !ly.evaluated[frame]) continue;
    const st = ev.layers[ly.index].box;
    for (let k = ly.start[frame]; k < ly.start[frame + 1]; k++) {
      const b = ly.order[k], c = st[b], l = ly.box.label[b];
      if (c === BOX.HIT) {
        if (solo || (states.get(l) === 'some' && drawn.has(l)) || (opts.showHits && mode === 'normal' && (!opts.only || drawn.has(l)))) out.boxes.push({ layer: ly.index, box: b, status: c, label: l, cluster: ly.box.cluster[b], mask: 1 << ly.index, shared: 1 });
      } else if (c === BOX.BELOW && opts.showBelow) {
        out.boxes.push({ layer: ly.index, box: b, status: c, label: l, cluster: ly.box.cluster[b], mask: 1 << ly.index, shared: 1 });
      }
    }
  }
  for (const g of groupBoxes(set, ev, s, frame, CODE_FALSE)) {
    if (opts.only && !opts.only.clusters.has(g.cluster) && !g.items.some((it) => drawn.has(ev.layers[it.layer].otherOf[it.box]))) continue;
    if (mode === 'diff' && several && g.mask === groupCover(set, em, g)) continue;
    if (mode === 'diff' && !set.labelFree && opts.why && !(g.items.some((it) => drawn.has(ev.layers[it.layer].otherOf[it.box])) || (opts.why === 'false' && !g.items.every((it) => ev.layers[it.layer].otherOf[it.box] >= 0)))) continue;
    const shared = popcount(g.mask);
    for (const it of g.items) out.boxes.push({ layer: it.layer, box: it.box, status: BOX.FALSE, label: -1, cluster: g.cluster, mask: g.mask, shared });
  }
  out.boxes.sort((a, b) => a.layer - b.layer || a.box - b.box);
  return out;
}

/** Why a label counts as a difference: 'class' when one of the layers that did not find it has a box with the wrong class there. @param {Evaluation} ev @param {number} missed mask @param {number} l @returns {Why} */
export function whyOf(ev, missed, l) { return bitsOf(missed).some((i) => ev.layers[i].other[l] >= 0) ? 'class' : 'missed'; }

/** How many differences of each kind. @param {Disagreements | null} dis */
export function whyCounts(dis) {
  const n = { missed: 0, class: 0, false: 0, cluster: 0 };
  for (const e of dis ? dis.events : []) n[e.why]++;
  return n;
}

/** Only one kind of difference ('' = all). @param {Disagreements} dis @param {string} why @returns {Disagreements} */
export function onlyWhy(dis, why) {
  if (!why) return dis;
  const events = dis.events.filter((e) => e.why === why), perFrame = new Int32Array(dis.perFrame.length);
  for (const e of events) perFrame[e.frame]++;
  return { events, perFrame, frames: [...new Set(events.map((e) => e.frame))] };
}

/**
 * Ordered disagreements of the selected layers. Frames where fewer than two selected layers evaluated give none.
 * One selected layer and labels: the model against the labels, so every label it did not find and every false box.
 * A false box with the wrong class on a label that is listed is not listed again.
 * With labels: labels found by some but not all covering layers, false boxes not held by every layer that evaluated the frame.
 * Label-free sequences: clusters that are partial or single (section 3, "agree" / "differ").
 * @param {LayerSet} set @param {Evaluation} ev @param {number} sel @returns {Disagreements}
 */
export function disagreements(set, ev, sel) {
  /** @type {DisagreementEvent[]} */
  const events = [];
  const perFrame = new Int32Array(set.nFrames), frames = [];
  const lab = set.labels, alone = popcount(sel) === 1 && !set.labelFree, least = alone ? 1 : 2;
  for (let f = 0; f < set.nFrames; f++) {
    const em = evalMaskOf(set, sel, f), before = events.length;
    if (popcount(em) < least) continue;
    /** @type {Set<number>} */ const told = new Set();
    if (set.labelFree) {
      for (const g of groupBoxes(set, ev, sel, f, CODE_COUNTED)) { const c = groupCover(set, em, g); if (g.mask !== c) events.push({ frame: f, kind: 'cluster', why: 'cluster', ref: g.cluster, mask: g.mask, evalMask: c }); }
    } else {
      for (let k = lab.start[f]; k < lab.start[f + 1]; k++) {
        const l = lab.order[k], m = labelMask(ev, sel, l);
        if (popcount(m.evalMask) >= least && (alone || m.mask !== 0) && m.mask !== m.evalMask) { told.add(l); events.push({ frame: f, kind: 'label', why: whyOf(ev, m.evalMask & ~m.mask, l), ref: l, mask: m.mask, evalMask: m.evalMask }); }
      }
      for (const g of groupBoxes(set, ev, sel, f, CODE_FALSE)) {
        const c = groupCover(set, em, g);
        if ((alone || g.mask !== c) && !g.items.every((it) => told.has(ev.layers[it.layer].otherOf[it.box]))) events.push({ frame: f, kind: 'false', why: 'false', ref: g.cluster, mask: g.mask, evalMask: c });
      }
    }
    perFrame[f] = events.length - before;
    if (perFrame[f]) frames.push(f);
  }
  return { events, perFrame, frames };
}

/**
 * Next / previous disagreement. From a frame: first event in a later (dir +1) or earlier (dir -1) frame. From an event index (`from` >= 0): the
 * event after / before it, so several events in one frame can be stepped one by one. No wrap-around.
 * @param {Disagreements} dis @param {number} frame @param {1 | -1} dir @param {number} [from] event index or -1
 * @returns {number} event index, -1 when there is none
 */
export function stepDisagreement(dis, frame, dir, from = -1) {
  const ev = dis.events;
  if (from >= 0) { const j = from + dir; return j >= 0 && j < ev.length ? j : -1; }
  if (dir > 0) { for (let i = 0; i < ev.length; i++) if (ev[i].frame > frame) return i; return -1; }
  for (let i = ev.length - 1; i >= 0; i--) if (ev[i].frame < frame) { let j = i; while (j > 0 && ev[j - 1].frame === ev[i].frame) j--; return j; }
  return -1;
}

/**
 * Per layer per frame counts for the strip under the timeline (hit / miss / false, gaps where not evaluated) and disagreements per frame.
 * @param {LayerSet} set @param {Evaluation} ev @param {number} sel @param {Disagreements} [dis] reuse a computed one
 * @returns {FrameSummary}
 */
export function frameSummary(set, ev, sel, dis) {
  const nF = set.nFrames, lab = set.labels;
  const rows = set.layers.filter((ly) => hasBit(sel, ly.index)).map((ly) => {
    const hit = new Int32Array(nF), miss = new Int32Array(nF), fals = new Int32Array(nF), other = new Int32Array(nF), st = ev.layers[ly.index];
    for (let l = 0; l < lab.n; l++) {
      const f = lab.frame[l], s = st.label[l];
      if (f < 0 || f >= nF) continue;
      if (s === LABEL.HIT) hit[f]++; else if (s === LABEL.MISS_LOW || s === LABEL.MISS_NONE) (st.other[l] >= 0 ? other : miss)[f]++;
    }
    for (let i = 0; i < ly.n; i++) { const f = ly.box.frame[i]; if (st.box[i] === BOX.FALSE && st.otherOf[i] < 0 && f >= 0 && f < nF) fals[f]++; }
    return /** @type {SummaryRow} */ ({ layer: ly.index, evaluated: ly.evaluated, hit, miss, other, fals });
  });
  return { rows, disagree: (dis || disagreements(set, ev, sel)).perFrame };
}

/**
 * Counts of the sequence per selected layer. 'common': common ground (frames all evaluated, labels all support, limits raised to the highest floor),
 * the same denominator for every layer. 'own': each layer on the frames it evaluated and the labels it supports, at its own limit.
 * tp = labels found, fn = labels not found, fp = false boxes; precision = tp / (tp + fp), recall = tp / (tp + fn), null when the denominator is 0.
 * onlyHit: found by this layer and missed by every other selected layer that covers the label (needs one); onlyMiss: the reverse.
 * @param {LayerSet} set @param {ArrayLike<Limit>} limits @param {number} sel @param {'common' | 'own'} [scope] @param {Evaluation | null} [prev]
 * @returns {Counts}
 */
export function sequenceCounts(set, limits, sel, scope = 'common', prev = null) {
  const ground = scope === 'common' ? commonGround(set, limits, sel, prev) : null;
  const ev = ground ? ground.ev : evaluate(set, limits, prev);
  const lab = set.labels, picks = set.layers.filter((ly) => hasBit(sel, ly.index));
  const inLabel = (/** @type {number} */ l) => (ground ? ground.labels[l] === 1 : true);
  const inFrame = (/** @type {number} */ f) => (ground ? ground.frames[f] === 1 : true);
  const rows = picks.map((ly) => {
    const st = ev.layers[ly.index];
    let tp = 0, fn = 0, fp = 0, low = 0, none = 0, wrong = 0, oh = 0, om = 0, frames = 0, outside = 0;   // outside: of this layer alone, whatever the scope
    for (let f = 0; f < set.nFrames; f++) if (ly.evaluated[f] && inFrame(f)) frames++;
    for (let l = 0; l < lab.n; l++) {
      const s = st.label[l];
      if (s === LABEL.UNSUPPORTED && outOfRange(ly, l, lab.cls[l])) outside++;
      if (!covers(s) || !inLabel(l) || !inFrame(lab.frame[l])) continue;
      let others = 0, otherHits = 0;
      for (const o of picks) {
        if (o === ly) continue;
        const so = ev.layers[o.index].label[l];
        if (covers(so)) { others++; if (so === LABEL.HIT) otherHits++; }
      }
      if (s === LABEL.HIT) { tp++; if (others > 0 && otherHits === 0) oh++; }
      else { fn++; if (st.other[l] >= 0) wrong++; if (s === LABEL.MISS_LOW) low++; else none++; if (others > 0 && otherHits === others) om++; }
    }
    for (let i = 0; i < ly.n; i++) if (st.box[i] === BOX.FALSE && inFrame(ly.box.frame[i]) && (!ground || inRegion(ground.region, ly.box.x[i], ly.box.y[i], ly.box.cls[i]))) fp++;
    const precision = tp + fp ? tp / (tp + fp) : null, recall = tp + fn ? tp / (tp + fn) : null;
    const f1 = precision !== null && recall !== null && precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : precision !== null && recall !== null ? 0 : null;
    return /** @type {CountRow} */ ({ layer: ly.index, frames, labels: tp + fn, tp, fn, fp, missLow: low, missNone: none, wrongClass: wrong, precision, recall, f1, falseBoxes: fp, onlyHit: oh, onlyMiss: om, outside });
  });
  return { scope, rows, ground, ev };
}

/**
 * Label-free view: boxes at or above each layer's limit are joined by their cluster; per frame a cluster is `agree` when every layer that evaluated the
 * frame holds one (two or more layers), `partial` when two or more but not all do, `single` otherwise. Totals and per layer.
 * @param {LayerSet} set @param {Evaluation} ev @param {number} sel @returns {LabelFree}
 */
export function labelFreeSummary(set, ev, sel) {
  const out = { agree: 0, partial: 0, single: 0, perLayer: set.layers.filter((ly) => hasBit(sel, ly.index)).map((ly) => ({ layer: ly.index, boxes: 0, agree: 0, partial: 0, single: 0 })) };
  const at = new Map(out.perLayer.map((r) => [r.layer, r]));
  for (let f = 0; f < set.nFrames; f++) {
    const em = evalMaskOf(set, sel, f);
    for (const g of groupBoxes(set, ev, sel, f, CODE_COUNTED)) {
      const c = groupCover(set, em, g), k = popcount(g.mask), kind = k >= 2 && g.mask === c ? 'agree' : k >= 2 ? 'partial' : 'single';
      out[kind]++;
      for (const it of g.items) { const r = /** @type {any} */ (at.get(it.layer)); r.boxes++; r[kind]++; }
    }
  }
  return out;
}

/**
 * Facts for the selection card: every model's box of one label (the one with the wrong class where there is one, else its pair, whatever the score, with status) or of one cluster in a frame, pairwise
 * centre distance and yaw difference between the models, and to the label when the labels carry geometry (not in contract v1: then null).
 * @param {LayerSet} set @param {Evaluation} ev @param {number} frame @param {{label: number} | {cluster: number}} ref
 * @returns {PairFacts}
 */
export function pairFacts(set, ev, frame, ref) {
  const byLabel = 'label' in ref, l = byLabel ? ref.label : -1, cl = byLabel ? -1 : /** @type {{cluster: number}} */ (ref).cluster;
  const g = set.labels.geom && l >= 0 ? set.labels.geom : null;
  /** @type {PairFacts['members']} */
  const members = [];
  for (const ly of set.layers) {
    const bx = ly.box;
    /** @param {number} b */
    const add = (b) => members.push({ layer: ly.index, box: b, score: bx.score[b], status: ev.layers[ly.index].box[b], x: bx.x[b], y: bx.y[b], z: bx.z[b], yaw: bx.yaw[b],
      dLabel: g ? Math.hypot(bx.x[b] - g.x[l], bx.y[b] - g.y[l]) : null, dyawLabel: g ? wrapPi(bx.yaw[b] - g.yaw[l]) : null });
    if (byLabel) { const o = l >= 0 && l < set.labels.n ? ev.layers[ly.index].other[l] : -1; if (o >= 0) add(o); else if (l >= 0 && l < set.labels.n && ly.pairBox[l] >= 0) add(ly.pairBox[l]); }
    else if (frame >= 0 && frame < set.nFrames && cl >= 0) {
      for (let k = ly.start[frame]; k < ly.start[frame + 1]; k++) { const b = ly.order[k]; if (bx.cluster[b] === cl) add(b); }
    }
  }
  /** @type {PairFacts['pairs']} */
  const pairs = [];
  for (let i = 0; i < members.length; i++) for (let j = i + 1; j < members.length; j++) {
    const a = members[i], b = members[j];
    if (a.layer === b.layer) continue;
    pairs.push({ a: a.layer, b: b.layer, dist: Math.hypot(a.x - b.x, a.y - b.y), dyaw: wrapPi(b.yaw - a.yaw) });
  }
  return { kind: byLabel ? 'label' : 'cluster', frame, label: l, members, pairs };
}

/**
 * What every layer has at a chosen box without a label. A cluster joins boxes of one place, so it can hold the correct box of one layer next to the
 * false box of another: 'hit' = this layer found the label there, 'false' = its box counts as false (label-free: it has a box), 'low' = its box is under
 * the limit, 'out' = its box does not count, 'none' = no box, 'range' = the layer cannot have one here, 'gap' = it did not evaluate the frame.
 * `shared`: more than one layer has a false box and none found a label, which makes the label worth a look.
 * @param {LayerSet} set @param {Evaluation} ev @param {number} frame @param {number} cluster @param {number[]} layers
 * @returns {{rows: {layer: number, state: 'hit' | 'false' | 'low' | 'out' | 'none' | 'range' | 'gap', box: number, score: number | null}[], falses: number, hits: number, shared: boolean, cls: string, at: [number, number] | null}}
 */
export function clusterFacts(set, ev, frame, cluster, layers) {
  const members = pairFacts(set, ev, frame, { cluster }).members, lead = members.find((m) => m.status === BOX.FALSE && layers.includes(m.layer)) || members[0];
  const cls = lead ? set.layers[lead.layer].box.cls[lead.box] : '';
  const rows = layers.map((i) => {
    const m = members.find((x) => x.layer === i), ly = set.layers[i];
    const state = !ly.evaluated[frame] ? 'gap' : m ? /** @type {const} */ (['hit', 'false', 'low', 'out'])[m.status] : lead && !inRegion(ly.region, lead.x, lead.y, cls) ? 'range' : 'none';
    return { layer: i, state, box: m ? m.box : -1, score: m ? m.score : null };
  });
  const falses = rows.filter((r) => r.state === 'false').length, hits = rows.filter((r) => r.state === 'hit').length;
  return { rows, falses, hits, shared: !set.labelFree && falses > 1 && hits === 0, cls, at: lead ? [lead.x, lead.y] : null };
}

/** Where the event `index` of `before` is in the list `after` (a limit moved), -1 when it is gone. @param {Disagreements | null} before @param {number} index @param {Disagreements} after */
export function keepEvent(before, index, after) {
  const e = before && index >= 0 ? before.events[index] : undefined;
  return e ? after.events.findIndex((x) => x.frame === e.frame && x.kind === e.kind && x.ref === e.ref) : -1;
}

const LINE_ORDER = ['solid', 'dashed', 'dotted', 'dashdot'];
/** @param {any} l limits of a run */
const limitWords = (l) => {
  const r = regionOf(l), f = (/** @type {number} */ v) => (Number.isFinite(v) ? String(v) : '…');
  return { range: `x ${f(r.x0)} to ${f(r.x1)} m, y ${f(r.y0)} to ${f(r.y1)} m`, classes: r.classes ? `${r.classes.size} classes: ${[...r.classes].sort().join(', ')}` : 'classes not known', score: `from ${(l || {}).score_min ?? '?'}`, boxes: `${(l || {}).max_boxes ?? '?'} boxes` };
};

/** Names that say nothing about the model (the same list as `describe.py` of the module). */
const GENERIC_NAMES = new Set(['', 'night', 'run', 'model', 'test', 'default']);

/** The id of a training run as it is shown: without its workspace, a uuid by its first part, another long one cut (as `short_run` of the module). @param {any} id */
export function shortRun(id) {
  const s = String(id || '').split(':').pop() || '';
  if (/^[0-9a-f]{8}-?[0-9a-f-]{20,}$/.test(s)) return s.slice(0, 8);
  return s.length <= 24 ? s : `${s.slice(0, 23)}…`;
}

/**
 * The checkpoint in words: "training 3f9a12c0, last.ckpt (0123456789ab)" when its training is noted, else "checkpoint 0123456789ab"; '' = not known.
 * The hash is always there: two files can have one name. @param {any} meta @param {number} [n] characters of the hash
 */
export function checkpointWords(meta, n = 12) {
  const m = meta || {}, sha = m.checkpoint_sha256 ? String(m.checkpoint_sha256).slice(0, n) : '';
  if (m.training_run) return `training ${shortRun(m.training_run)}, ${m.checkpoint_name || 'checkpoint'}${sha ? ` (${sha})` : ''}`;
  return sha ? `checkpoint ${sha}` : '';
}

/** Said when another checkpoint file with the same training run id and name has results in the same store. @param {any} meta */
export const otherFileWords = (meta) => (meta && meta.other_file ? `another ${meta.checkpoint_name} of this training is in this store` : '');

/** The name of a model: as given, or config and checkpoint when the name says nothing ("night"). @param {any} i */
export function plainName(i) {
  const name = String(i.name || '').trim(), m = i.meta || {};
  if (!GENERIC_NAMES.has(name.toLowerCase())) return name;
  const parts = [m.config_name, checkpointWords(m, 8)].filter(Boolean);
  return parts.length ? parts.join(' + ') : name || i.id;
}

/**
 * What is said under the name of a model: a name can be of any run, its config and checkpoint say what was evaluated. Not again what the name says.
 * @param {any} i @returns {string}
 */
export function modelBeside(i) {
  const m = i.meta || {}, title = String(i.title || plainName(i)), config = String(m.config_name || '');
  return [config && !title.includes(config) ? config : '', plainName(i) === String(i.name || '').trim() ? checkpointWords(m, 8) : ''].filter(Boolean).join(' · ');
}

/** The range a model was judged in, as `EvalRange.words` of the module: "144 m (Pedestrian 60 m), 48 m to each side"; '' = not known. @param {any} i */
export function rangeWords(i) {
  const d = i.judged, far = d && Math.max(d.all_m, ...Object.values(d.by_class || {}).map(Number)), g = d && d.grid;
  if (!d || !Number.isFinite(far)) return '';
  const own = Object.entries(d.by_class || {}).map(([c, v]) => `${c} ${v} m`).join(', '), out = [`${d.all_m} m${own ? ` (${own})` : ''}`];
  if (g && (g.x_min > -far || g.x_max < far)) out.push(`x ${g.x_min} to ${g.x_max} m`);
  if (g && (g.y_min > -far || g.y_max < far)) out.push(g.y_min === -g.y_max ? `${g.y_max} m to each side` : `y ${g.y_min} to ${g.y_max} m`);
  return out.join(', ');
}

/** A label outside the range or the grid the model is judged in (not: ignore area, unknown class, frame not evaluated). @param {Layer} ly @param {number} l @param {string} cls class of the label */
export function outOfRange(ly, l, cls) {
  const why = ly.labelWhy[l], known = ly.region.classes;
  return why === 3 || (why === 1 && !!known && known.has(cls));
}

/** Why a label is not counted for a model, in words. @param {Layer} ly @param {number} l @param {string} cls class of the label @returns {string} */
export function notJudgedWords(ly, l, cls) {
  const why = ly.labelWhy[l], known = ly.region.classes;
  if (why === 3) return 'outside the range it is judged in';
  if (why === 2) return 'in an ignore area of the labels';
  if (why === 1) return known && !known.has(cls) ? 'a class it does not know' : 'outside its stored range';
  return 'not counted';
}

/**
 * The area a model is judged in as a closed line on the ground (m, ego): a circle with the farthest range of its classes, cut by the sides of its grid.
 * `inset` draws it a little smaller, so that the lines of models with one range stay apart. null = not known.
 * @param {any} judged @param {number} [inset] m @returns {[number, number][] | null}
 */
export function rangeOutline(judged, inset = 0) {
  const far = judged ? Math.max(judged.all_m, ...Object.values(judged.by_class || {}).map(Number)) - inset : NaN;
  if (!(far > 0)) return null;
  const g = judged.grid, x0 = g ? g.x_min + inset : -far, x1 = g ? g.x_max - inset : far, y0 = g ? g.y_min + inset : -far, y1 = g ? g.y_max - inset : far;
  if (x0 > 0 || x1 < 0 || y0 > 0 || y1 < 0) return null;            // the car is not in its own area: nothing a line from it can describe
  const turn = Array.from({ length: 180 }, (_, i) => (i * Math.PI) / 90);
  for (const [x, y] of [[x0, y0], [x0, y1], [x1, y0], [x1, y1]]) turn.push((Math.atan2(y, x) + 2 * Math.PI) % (2 * Math.PI));
  for (const x of [x0, x1]) if (Math.abs(x) < far) { const a = Math.acos(x / far); turn.push(a, 2 * Math.PI - a); }
  for (const y of [y0, y1]) if (Math.abs(y) < far) { const a = Math.asin(y / far); turn.push((a + 2 * Math.PI) % (2 * Math.PI), Math.PI - a); }
  const out = turn.sort((a, b) => a - b).map((a) => {
    const c = Math.cos(a), s = Math.sin(a), to = (/** @type {number} */ k, /** @type {number} */ lo, /** @type {number} */ hi) => (Math.abs(k) < 1e-9 ? Infinity : (k > 0 ? hi : lo) / k);
    const r = Math.max(0, Math.min(far, to(c, x0, x1), to(s, y0, y1)));
    return /** @type {[number, number]} */ ([r * c, r * s]);
  });
  return [...out, out[0]];
}

/** The classes a model knows, [] = not known. @param {any} i @returns {string[]} */
export const classesOf = (i) => (Array.isArray((i.limits || {}).classes) ? i.limits.classes.map(String).sort() : []);

/**
 * Name and line to show per result. Name, colour and line belong to the model; two results of one model (imported with other limits) get what differs
 * between them, else their number, behind the name, and different lines. @param {LayerInfo[]} infos @returns {{name: string, line: string}[]}
 */
export function nameLayers(infos) {
  return infos.map((i) => {
    const name = plainName(i), line = i.line || 'solid', twins = i.model_key ? infos.filter((x) => x.model_key === i.model_key) : [i];
    if (twins.length < 2) return { name, line };
    const nth = twins.indexOf(i), mine = limitWords(i.limits), words = twins.map((t) => limitWords(t.limits));
    const part = /** @type {const} */ (['range', 'score', 'boxes', 'classes']).find((k) => new Set(words.map((w) => w[k])).size === twins.length);
    return { name: `${name} (${part ? mine[part] : `import ${nth + 1}`})`, line: LINE_ORDER[(LINE_ORDER.indexOf(line) + nth) % LINE_ORDER.length] };
  });
}

/**
 * The results the player loads when a recording has more than it can show: first the ones chosen in the picker, then the ones shown before, then the
 * newest. The order of the list stays. @template {{id: string, family?: string}} T
 * @param {T[]} all oldest first @param {{wanted?: string[] | null, shown?: Record<string, boolean>, max: number}} o
 * @returns {{list: T[], left: number, missing: number}} left = not loaded, missing = chosen but not in the list or over the limit
 */
export function chooseLayers(all, { wanted = null, shown = {}, max }) {
  const want = new Set(wanted || []), rank = (/** @type {T} */ i) => (want.has(i.id) ? 0 : !wanted && shown[i.family || i.id] ? 1 : 2);
  const take = new Set(all.map((i, n) => ({ i, n, r: rank(i) })).sort((a, b) => a.r - b.r || b.n - a.n).slice(0, max).map((x) => x.i));
  const list = all.filter((i) => take.has(i));
  return { list, left: all.length - list.length, missing: want.size - list.filter((i) => want.has(i.id)).length };
}

/** Several requests may be on their way (the distance changed twice): only the answer to the newest one counts, in whatever order they come. */
export class Latest {
  constructor() { this.n = 0; }
  /** @returns {() => boolean} whether this request is still the newest */
  start() { const mine = ++this.n; return () => mine === this.n; }
}

/**
 * What the sensor state draws, with the boxes of the models in the place of its own. What belongs to no box stays: the road (our path and the lanes, under the
 * boxes) and the box the metrics view asked for. @param {any} base `scene` of sensor_state_layer.js @param {{bev: any[], boxes: any[], cam: any[]}} drawn `buildScene`
 */
export function replaceBoxes(base, drawn) {
  const asked = (/** @type {any[]} */ xs) => xs.filter((x) => x.tag && !x.pick);
  const road = base.road || { bev: [], bands: [], lines: [], ground: [] };
  return { bev: [...road.bev, ...drawn.bev, ...asked(base.bev)], boxes: [...drawn.boxes, ...asked(base.boxes)], cam: [...drawn.cam, ...asked(base.cam)], bands: road.bands, lines: road.lines, ground: road.ground, road };
}
