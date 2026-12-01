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
