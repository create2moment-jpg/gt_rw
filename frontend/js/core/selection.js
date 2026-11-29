// @ts-check
/**
 * Linked-selection rules (pure). Selecting one object fills in the related ones:
 *   detection -> its query slot and track
 *   query     -> the detection decoded from it (if any) and its track
 *   track     -> the detection carrying it in this frame
 *   gt        -> the matched detection (if TP)
 * and how selections follow when the frame changes.
 */
import { indexFrame } from './frameIndex.js';
import { isPersistentSlot, memoryIndex, memorySlot } from './profile.js';

/** @typedef {{selectedDet: number|null, selectedQuery: number|null, selectedTrack: number|null, selectedGt: number|null}} SelectionPatch */

/**
 * @param {any} frame
 * @param {number} detId
 * @returns {SelectionPatch}
 */
export function linkFromDetection(frame, detId) {
  const fi = indexFrame(frame);
  const d = fi.detById.get(detId);
  const a = fi.detAna.get(detId);
  return {
    selectedDet: detId,
    selectedQuery: d && d.query !== undefined ? d.query : null,
    selectedTrack: d && d.track_id !== undefined && d.track_id >= 0 ? d.track_id : null,
    selectedGt: a && a.gt_id !== undefined && a.gt_id !== null && a.status === 'TP' ? a.gt_id : null,
  };
}

/**
 * @param {any} frame
 * @param {number} slot
 * @param {import('./tensors.js').TensorBundle | null} [tensors]
 * @returns {SelectionPatch}
 */
export function linkFromQuery(frame, slot, tensors) {
  const fi = indexFrame(frame);
  const d = fi.detBySlot.get(slot);
  if (d) return { ...linkFromDetection(frame, d.id), selectedQuery: slot };
  let track = null;
  const tid = tensors ? tensors.at('q.track_id', slot) : null;
  if (tid !== null && tid >= 0) track = tid;
  return { selectedDet: null, selectedQuery: slot, selectedTrack: track, selectedGt: null };
}

/**
 * @param {any} frame
 * @param {number} trackId
 * @returns {SelectionPatch}
 */
export function linkFromTrack(frame, trackId) {
  const fi = indexFrame(frame);
  const ds = fi.detByTrack.get(trackId);
  if (ds && ds.length) {
    const best = ds.reduce((a, b) => (b.score > a.score ? b : a));
    return { ...linkFromDetection(frame, best.id), selectedTrack: trackId };
  }
  return { selectedDet: null, selectedQuery: null, selectedTrack: trackId, selectedGt: null };
}

/**
 * @param {any} frame
 * @param {number} gtId
 * @returns {SelectionPatch}
 */
export function linkFromGt(frame, gtId) {
  const fi = indexFrame(frame);
  const a = fi.gtAna.get(gtId);
  if (a && a.status === 'TP' && a.det_id !== null && a.det_id !== undefined) {
    return { ...linkFromDetection(frame, a.det_id), selectedGt: gtId };
  }
  return { selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: gtId };
}

/**
 * Follow a query slot across a one-frame step using memory_selected_slots:
 *   forward  (new = old + 1): slot s selected into memory at position j -> memory slot memory.start + j;
 *                             a learned slot that was not kept stays the same learned slot; else null.
 *   backward (new = old - 1): memory slot memory.start + j came from newFrame.memory_selected_slots[j];
 *                             learned slots stay; radar / other slots (per-frame queries) are dropped.
 * For larger jumps only learned slots are kept.
 * @param {number} slot
 * @param {any} oldFrame frame JSON the slot belongs to
 * @param {any} newFrame target frame JSON
 * @param {import('./profile.js').LayoutLike} layout Profile, or legacy numLearned (memory starts there)
 * @param {number} [step] newFrame.index - oldFrame.index in sequence positions (default from indices)
 * @returns {number | null}
 */
export function followSlot(slot, oldFrame, newFrame, layout, step) {
  const d = step ?? newFrame.index - oldFrame.index;
  if (d === 0) return slot;
  const keep = isPersistentSlot(layout, slot) ? slot : null;
  if (d === 1) {
    const sel = oldFrame.memory_selected_slots || [];
    const j = sel.indexOf(slot);
    if (j >= 0) return memorySlot(layout, j);
    return keep;
  }
  if (d === -1) {
    const j = memoryIndex(layout, slot);
    if (j >= 0) {
      const sel = newFrame.memory_selected_slots || [];
      const v = sel[j];
      return v === undefined ? null : v;
    }
    return keep;
  }
  return keep;
}

/**
 * Re-resolve the selection after a frame change.
 * Priority: track (follows the object) > query lineage > keep GT id if it still exists.
 * @param {SelectionPatch} sel previous selection
 * @param {any | null} oldFrame
 * @param {any} newFrame
 * @param {import('./profile.js').LayoutLike} layout
 * @param {number} [step]
 * @returns {SelectionPatch}
 */
export function carrySelection(sel, oldFrame, newFrame, layout, step) {
  if (sel.selectedTrack !== null) {
    const p = linkFromTrack(newFrame, sel.selectedTrack);
    return p;
  }
  if (sel.selectedQuery !== null) {
    const slot = oldFrame ? followSlot(sel.selectedQuery, oldFrame, newFrame, layout, step) : sel.selectedQuery;
    if (slot === null) return { selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null };
    return linkFromQuery(newFrame, slot);
  }
  if (sel.selectedGt !== null) {
    const fi = indexFrame(newFrame);
    // GT ids are per frame; follow by GT track id when possible.
    const oldGt = oldFrame ? indexFrame(oldFrame).gtById.get(sel.selectedGt) : null;
    if (oldGt && oldGt.track_id !== undefined && oldGt.track_id !== null) {
      const ng = (newFrame.gt || []).find((/** @type {any} */ g) => g.track_id === oldGt.track_id);
      if (ng) return linkFromGt(newFrame, ng.id);
      return { selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null };
    }
    if (fi.gtById.has(sel.selectedGt)) return linkFromGt(newFrame, sel.selectedGt);
  }
  return { selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null };
}
