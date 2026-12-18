// @ts-check
/**
 * Queries tab: which slots are shown (pure; unit-tested). One filter drives the BEV and the table, so both always show
 * the same set: slot groups (several at once: learned, memory, radar, ...), a slot state (decoded, TP / FP, kept in
 * memory for the next frame, tracked, not decoded) and a minimum score at the current layer.
 */

/**
 * @typedef {{slot: number, group: string, type: string, score: number | null, det: number | null, status: string,
 *   track: number | null, kept: boolean}} SlotRow
 */

import { className } from '../core/frameIndex.js';
import { groupOfSlot } from '../core/profile.js';

/**
 * One row per slot of a frame with tensors (Queries table; the Sensor Player's query overlay filters the same rows).
 * @param {any} b frame bundle with tensors @param {number} layer @param {'ref' | 'center'} [position]
 * @returns {any[]}
 */
export function buildSlotRows(b, layer, position = 'ref') {
  const T = b.tensors;
  if (!T) return [];
  const L = b.model.numLayers;
  const lay = Math.max(0, Math.min(layer, L - 1));
  const N = b.model.numSlots;
  const score = T.get('q.layer.score');
  const cls = T.get('q.layer.cls');
  const center = T.get('q.layer.center');
  const ref = T.get('q.ref_point');
  const track = T.get('q.track_id');
  const misses = T.get('q.num_misses');
  const kept = new Set(b.frame.memory_selected_slots || []);
  const last = L - 1;
  const rows = new Array(N);
  for (let i = 0; i < N; i++) {
    const det = b.fi.detBySlot.get(i);
    const a = det ? b.fi.detAna.get(det.id) : null;
    const ci = (lay * N + i) * 3;
    let best = null, bestV = -Infinity;
    if (score) for (let l = 0; l < L; l++) { const v = score[l * N + i]; if (v > bestV) { bestV = v; best = l; } }
    const pos = position === 'center' && center ? [center[ci], center[ci + 1]] : ref ? [ref[i * 3], ref[i * 3 + 1]] : [null, null];
    rows[i] = {
      slot: i, type: b.model.kindOf(i), group: (groupOfSlot(b.model, i) || { id: b.model.kindOf(i) }).id, kept: kept.has(i),
      score: score ? score[lay * N + i] : null,
      clsName: cls ? className(b.model.classes, cls[lay * N + i]) : '—',
      track: track ? track[i] : null, misses: misses ? misses[i] : null,
      refRange: ref ? Math.hypot(ref[i * 3], ref[i * 3 + 1]) : null,
      shift: ref && center ? Math.hypot(center[ci] - ref[i * 3], center[ci + 1] - ref[i * 3 + 1]) : null,
      det: det ? det.id : null, status: a ? a.status : det ? '?' : '—',
      final: score ? score[last * N + i] : null, best,
      finalCls: cls ? className(b.model.classes, cls[last * N + i]) : '—',
      conf: det && typeof det.score === 'number' ? det.score : null,
      gt: a && a.gt_id !== null && a.gt_id !== undefined ? a.gt_id : null,
      dist: a && typeof a.dist === 'number' ? a.dist : null, iou: a && typeof a.iou_bev === 'number' ? a.iou_bev : null,
      x: pos[0], y: pos[1],
    };
  }
  return rows;
}

/** Slot states: id, label, tooltip, test. */
export const SLOT_STATES = [
  { id: 'any', label: 'any', title: 'every slot', test: () => true },
  { id: 'decoded', label: 'decoded', title: 'the slot became a detection (top-K output)', test: (/** @type {SlotRow} */ r) => r.det !== null },
  { id: 'tp', label: 'TP', title: 'decoded into a true positive', test: (/** @type {SlotRow} */ r) => r.status === 'TP' },
  { id: 'fp', label: 'FP', title: 'decoded into a false positive', test: (/** @type {SlotRow} */ r) => r.status === 'FP' },
  { id: 'kept', label: 'kept in memory', title: 'selected into the memory for the next frame (memory_selected_slots)', test: (/** @type {SlotRow} */ r) => r.kept },
  { id: 'tracked', label: 'tracked', title: 'carries a track id (>= 0)', test: (/** @type {SlotRow} */ r) => r.track !== null && r.track >= 0 },
  { id: 'silent', label: 'not decoded', title: 'did not become a detection', test: (/** @type {SlotRow} */ r) => r.det === null },
];

/**
 * Groups selected in the toolbar: [] = all. Older tab state kept one group in ``range`` ('all' or a group id).
 * @param {{groups?: string[], range?: string}} ts @param {string[]} known group ids of this model
 * @returns {string[]}
 */
export function selectedGroups(ts, known) {
  const raw = Array.isArray(ts.groups) ? ts.groups : (ts.range && ts.range !== 'all' ? [ts.range] : []);
  const sel = raw.filter((g) => known.includes(g));
  return sel.length === known.length ? [] : sel;
}

/**
 * Toggle one group chip. Selecting every group is the same as "all" ([]).
 * @param {string[]} sel @param {string} g @param {string[]} known @returns {string[]}
 */
export function toggleGroup(sel, g, known) {
  const next = sel.includes(g) ? sel.filter((x) => x !== g) : [...sel, g];
  const order = known.filter((k) => next.includes(k));
  return order.length === known.length ? [] : order;
}

/**
 * @param {SlotRow[]} rows
 * @param {{groups?: string[], state?: string, minScore?: number}} f
 * @returns {SlotRow[]}
 */
export function filterSlots(rows, f) {
  const groups = f.groups && f.groups.length ? new Set(f.groups) : null;
  const st = SLOT_STATES.find((s) => s.id === (f.state || 'any')) || SLOT_STATES[0];
  const min = f.minScore || 0;
  return (rows || []).filter((r) => (!groups || groups.has(r.group)) && st.test(r)
    && (min <= 0 || (r.score !== null && r.score >= min)));
}

/**
 * Counts for the chips: per group (with the state + score filter applied) and per state (with the group + score
 * filter applied), so each chip says how many slots clicking it would show.
 * @param {SlotRow[]} rows @param {{groups?: string[], state?: string, minScore?: number}} f
 * @returns {{groups: Record<string, number>, states: Record<string, number>}}
 */
export function slotCounts(rows, f) {
  /** @type {Record<string, number>} */ const groups = {};
  for (const r of filterSlots(rows, { state: f.state, minScore: f.minScore })) groups[r.group] = (groups[r.group] || 0) + 1;
  /** @type {Record<string, number>} */ const states = {};
  const base = filterSlots(rows, { groups: f.groups, minScore: f.minScore });
  for (const s of SLOT_STATES) states[s.id] = base.filter((r) => s.test(r)).length;
  return { groups, states };
}

/** Query overlay modes of the Sensor Player (queries on the sensor data). */
export const OVERLAY_MODES = [
  { value: 'off', label: 'off', title: 'no queries on the views' },
  { value: 'decoded', label: 'decoded', title: 'the slots that became detections' },
  { value: 'filter', label: 'Queries filter', title: 'the slots the Queries tab filter shows (groups, state, min score)' },
  { value: 'all', label: 'all', title: 'every slot' },
];

/**
 * Slots drawn by the overlay.
 * @param {SlotRow[]} rows @param {string} mode off | decoded | filter | all
 * @param {{groups?: string[], state?: string, minScore?: number}} [spec] the Queries tab filter (mode filter)
 * @returns {number[]}
 */
export function overlaySlots(rows, mode, spec = {}) {
  if (mode === 'off' || !rows || !rows.length) return [];
  if (mode === 'all') return rows.map((r) => r.slot);
  if (mode === 'decoded') return filterSlots(rows, { state: 'decoded' }).map((r) => r.slot);
  return filterSlots(rows, spec).map((r) => r.slot);
}

/**
 * 3-D positions of slots: reference point, or the predicted centre at ``layer``.
 * @param {{get: (name: string) => any}} T tensor bundle @param {number} N slots @param {number[]} slots
 * @param {'ref' | 'center'} position @param {number} layer
 * @returns {{xs: Float32Array, ys: Float32Array, zs: Float32Array} | null}
 */
export function slotPositions(T, N, slots, position, layer) {
  const src = position === 'center' ? T.get('q.layer.center') : T.get('q.ref_point');
  if (!src) return null;
  const off = position === 'center' ? layer * N * 3 : 0;
  const xs = new Float32Array(slots.length), ys = new Float32Array(slots.length), zs = new Float32Array(slots.length);
  slots.forEach((i, k) => { xs[k] = src[off + i * 3]; ys[k] = src[off + i * 3 + 1]; zs[k] = src[off + i * 3 + 2]; });
  return { xs, ys, zs };
}

/** CSS colour (#rgb, #rrggbb, rgb()/rgba()) -> [r, g, b]; grey when unknown. @param {string} css @returns {[number, number, number]} */
export function cssRGB(css) {
  const s = String(css || '').trim();
  let m = /^#([0-9a-f]{3})$/i.exec(s);
  if (m) return /** @type {[number, number, number]} */ (m[1].split('').map((c) => parseInt(c + c, 16)));
  m = /^#([0-9a-f]{6})/i.exec(s);
  if (m) return [parseInt(m[1].slice(0, 2), 16), parseInt(m[1].slice(2, 4), 16), parseInt(m[1].slice(4, 6), 16)];
  m = /^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i.exec(s);
  if (m) return [Math.round(Number(m[1])), Math.round(Number(m[2])), Math.round(Number(m[3]))];
  return [160, 160, 160];
}

/**
 * Radar heatmap proposal of a radar query slot (W38 B7; tensors r.prop.*, schema 1.5): the proposal score and centre
 * BEFORE the reference parks weak ones at the origin, whether the slot was parked, and the slot's final score.
 * Null when the slot is not a radar slot or the frame has no proposals.
 * @param {any} b frame bundle with tensors @param {number} slot
 * @returns {{index: number, proposal: number, center: number[], parked: boolean, refErr: number | null, final: number | null, threshold: number | null} | null}
 */
export function radarProposal(b, slot) {
  const T = b && b.tensors;
  if (!T || !T.has('r.prop.score') || !T.has('r.prop.parked')) return null;
  const g = groupOfSlot(b.model, slot);
  if (!g || g.kind !== 'radar') return null;
  const index = slot - g.start;
  const n = T.shape('r.prop.score')[0];
  if (index < 0 || index >= n) return null;
  const c = T.sub('r.prop.center', index);
  const err = T.has('r.prop.ref_err') ? T.at('r.prop.ref_err', index) : null;
  const L = b.model.numLayers;
  const N = b.model.numSlots;
  const sc = T.get('q.layer.score');
  const rp = b.model.radarProposals || null;
  return {
    index, proposal: T.at('r.prop.score', index), center: c ? [c[0], c[1], c[2]] : [NaN, NaN, NaN],
    parked: T.at('r.prop.parked', index) === 1, refErr: err,
    final: sc ? sc[(L - 1) * N + slot] : null, threshold: rp && Number.isFinite(rp.scoreThreshold) ? rp.scoreThreshold : null,
  };
}

/** One line for the radar-slot card. @param {NonNullable<ReturnType<typeof radarProposal>>} r */
export function radarProposalText(r) {
  const thr = r.threshold === null ? '' : ` (parking threshold ${r.threshold})`;
  return r.parked
    ? `Parked at the ego origin: proposal score ${r.proposal.toFixed(4)} is below the threshold${thr}; the slot starts with no radar position.`
    : `Starts at the radar peak: proposal score ${r.proposal.toFixed(3)}${thr}.`;
}
