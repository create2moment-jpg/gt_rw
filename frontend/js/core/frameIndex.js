// @ts-check
/**
 * Lookup structures over one frame JSON (with `analysis`) and manifest helpers.
 * Pure; results are memoised per frame object.
 */
import { resolveProfile, slotKind as slotKindOf } from './profile.js';

/**
 * @typedef {Object} FrameIndex
 * @property {any} frame
 * @property {Map<number, any>} detById
 * @property {Map<number, any>} gtById
 * @property {Map<number, any>} detAna
 * @property {Map<number, any>} gtAna
 * @property {Map<number, any>} detBySlot
 * @property {Map<number, any[]>} detByTrack
 * @property {Map<number, Array<{other: number, dist: number}>>} dupPartners
 * @property {{tp: number, fp: number, below: number, fn: number, ignored: number}} counts
 */

/** @type {WeakMap<object, FrameIndex>} */
const memo = new WeakMap();

/**
 * @param {any} frame
 * @returns {FrameIndex}
 */
export function indexFrame(frame) {
  const hit = memo.get(frame);
  if (hit) return hit;
  const dets = frame.detections || [];
  const gts = frame.gt || [];
  const ana = frame.analysis || {};
  /** @type {FrameIndex} */
  const fi = {
    frame,
    detById: new Map(),
    gtById: new Map(),
    detAna: new Map(),
    gtAna: new Map(),
    detBySlot: new Map(),
    detByTrack: new Map(),
    dupPartners: new Map(),
    counts: { tp: 0, fp: 0, below: 0, fn: 0, ignored: 0 },
  };
  for (const d of dets) {
    fi.detById.set(d.id, d);
    if (d.query !== null && d.query !== undefined) fi.detBySlot.set(d.query, d);
    if (d.track_id !== null && d.track_id !== undefined && d.track_id >= 0) {
      const arr = fi.detByTrack.get(d.track_id) || [];
      arr.push(d);
      fi.detByTrack.set(d.track_id, arr);
    }
  }
  for (const g of gts) fi.gtById.set(g.id, g);
  for (const a of ana.det || []) {
    fi.detAna.set(a.id, a);
    if (a.status === 'TP') fi.counts.tp++;
    else if (a.status === 'FP') fi.counts.fp++;
    else if (a.status === 'BELOW') fi.counts.below++;
  }
  for (const a of ana.gt || []) {
    fi.gtAna.set(a.id, a);
    if (a.status === 'FN') fi.counts.fn++;
    else if (a.status === 'IGNORED') fi.counts.ignored++;
  }
  for (const pair of ana.duplicates || []) {
    const [a, b, dist] = pair;
    for (const [x, y] of [[a, b], [b, a]]) {
      const arr = fi.dupPartners.get(x) || [];
      arr.push({ other: y, dist });
      fi.dupPartners.set(x, arr);
    }
  }
  memo.set(frame, fi);
  return fi;
}

/**
 * Model facts for the UI, resolved through the profile (schema 1.0 defaults applied, nothing
 * config-specific hard-coded). `profile` carries slot groups, capabilities and notes.
 * @param {any} manifest
 * @param {{server?: any, hasAttention?: boolean | null, numSlots?: number | null}} [opts] see resolveProfile
 */
export function modelInfo(manifest, opts) {
  const m = (manifest && manifest.model) || {};
  const profile = resolveProfile(manifest, opts);
  return {
    profile,
    numLearned: profile.numLearned,
    numMemory: profile.numMemory,
    numSlots: profile.numSlots,
    memoryStart: profile.memoryStart,
    slotGroups: profile.slotGroups,
    caps: profile.capabilities,
    notes: profile.notes,
    numLayers: /** @type {number} */ (m.num_layers ?? 4),
    classes: /** @type {string[]} */ (m.classes || []),
    bevRange: m.bev_range || { x: [-96, 192], y: [-48, 48], z: [-5, 5] },
    cameras: /** @type {any[]} */ (m.cameras || []),
    featureMaps: /** @type {any[]} */ (m.feature_maps || []),
    /** @type {number | null} */
    embedDim: m.embed_dim ?? null,
    /** @param {number | null | undefined} slot */
    kindOf: (slot) => slotKindOf(profile, slot),
  };
}

/**
 * Frame indices of a sequence in manifest order.
 * @param {any} manifest
 * @param {string | null} seq
 * @returns {number[]}
 */
export function frameList(manifest, seq) {
  if (!manifest || !seq) return [];
  const s = (manifest.sequences || []).find((/** @type {any} */ x) => x.id === seq);
  if (!s) return [];
  return (s.frames || []).map((/** @type {any} */ f) => f.index);
}

/**
 * Step through a frame list. Returns the frame index `delta` positions away (clamped).
 * @param {number[]} frames
 * @param {number} current
 * @param {number} delta
 */
export function stepFrame(frames, current, delta) {
  if (!frames.length) return current;
  let pos = frames.indexOf(current);
  if (pos < 0) {
    // nearest
    pos = 0;
    let best = Infinity;
    for (let i = 0; i < frames.length; i++) {
      const d = Math.abs(frames[i] - current);
      if (d < best) { best = d; pos = i; }
    }
  }
  const np = Math.max(0, Math.min(frames.length - 1, pos + delta));
  return frames[np];
}

/**
 * The frame of `frames` to show for a requested index: the index itself when the sequence has it, the first frame when the request is before
 * the range (a capture that starts mid-sequence), else the nearest one. `frame` is returned unchanged when the list is empty.
 * @param {number[]} frames @param {number} frame
 */
export function snapFrame(frames, frame) {
  return frames.length ? stepFrame(frames, frame, 0) : frame;
}

/**
 * What a navigation state (run, seq, frame) must be corrected to so that it names a frame that exists in the run's manifest: an unknown or
 * missing sequence becomes the first one, a frame that is not in the sequence becomes the nearest one. null when nothing has to change or
 * there is no manifest to check against.
 * @param {any} manifest @param {{run?: string | null, seq: string | null, frame: number}} nav
 * @returns {{seq?: string | null, frame?: number} | null}
 */
export function normalizeNav(manifest, nav) {
  if (!manifest || !nav || !nav.run) return null;
  const ids = (manifest.sequences || []).map((/** @type {any} */ x) => x.id);
  /** @type {{seq?: string | null, frame?: number}} */
  const patch = {};
  let seq = nav.seq;
  if (ids.length && (!seq || !ids.includes(seq))) {
    seq = ids[0];
    patch.seq = seq;
  }
  const fl = frameList(manifest, seq);
  if (fl.length) {
    const f = snapFrame(fl, nav.frame);
    if (f !== nav.frame) patch.frame = f;
  }
  return Object.keys(patch).length ? patch : null;
}

/**
 * Kind of a slot. `layout` is a Profile or a legacy `numLearned` number.
 * @param {number} slot @param {import('./profile.js').LayoutLike} layout
 */
export function slotKind(slot, layout) {
  return slotKindOf(layout, slot);
}

/** @param {string[]} classes @param {number} cls */
export function className(classes, cls) {
  return classes[cls] ?? `cls${cls}`;
}
