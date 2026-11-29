// @ts-check
/**
 * What-if tab: pure logic (unit-tested in tests/frontend/test_whatif.js). Intervention builders matching the
 * backend protocol gtdebug.live/1 (adapters/live/gtdebug_live/protocol.py), presets, diff table rows, BEV plan,
 * per-layer series, history selection for compare, export naming.
 */

export const API_VERSION = 'gtdebug.live/1';
export const GROUP_TARGETS = [
  { value: 'camera_all', label: 'all cameras', group: 'camera' },
  { value: 'lidar', label: 'lidar', group: 'lidar' },
  { value: 'radar', label: 'radar', group: 'radar' },
];

/**
 * Sensor targets available for a model: groups that exist, then the individual feature maps.
 * @param {{feature_maps: Array<{id: string, group: string}>} | null | undefined} model
 * @returns {Array<{value: string, label: string, group: string, kind: string}>}
 */
export function sensorTargets(model) {
  const fms = (model && model.feature_maps) || [];
  const groups = new Set(fms.map((f) => f.group));
  const out = GROUP_TARGETS.filter((g) => groups.has(g.group)).map((g) => ({ ...g, kind: 'group' }));
  const taken = new Set(out.map((g) => g.value));
  // a map whose id equals a group name (e.g. the single "radar" map) resolves to the group on the backend
  for (const f of fms) if (!taken.has(f.id)) out.push({ value: f.id, label: `map ${f.id}`, group: f.group, kind: 'map' });
  return out;
}

/** @param {any} frame @param {number | null | undefined} detId @returns {number | null} */
export function slotOfDet(frame, detId) {
  if (detId === null || detId === undefined || !frame) return null;
  const d = (frame.detections || []).find((/** @type {any} */ x) => x.id === detId);
  return d ? d.query : null;
}

// ---- intervention builders (field names = protocol)
/** @param {string} target @param {number[] | null} slots @param {number} [scale] */
export const scaleInput = (target, slots, scale = 0) => (scale === 0
  ? { op: 'drop_input', target, slots: slots && slots.length ? slots : null }
  : { op: 'scale_input', target, scale, slots: slots && slots.length ? slots : null });
export const clearMemory = () => ({ op: 'clear_memory' });
/** @param {number[]} slots */
export const resetMemorySlot = (slots) => ({ op: 'reset_memory_slot', slots });
/** @param {number} slot @param {number[]} xyz */
export const moveRef = (slot, xyz) => ({ op: 'move_ref', slot, xyz: xyz.map((v) => round(v, 2)) });
/** @param {number[]} xyz @param {number | null} [cls] */
export const injectQuery = (xyz, cls = null) => ({ op: 'inject_query', xyz: xyz.map((v) => round(v, 2)), cls });
/** @param {number} value */
export const scoreThreshold = (value) => ({ op: 'score_threshold', value: clamp(value, 0, 1) });
/** @param {number} value */
export const topK = (value) => ({ op: 'top_k', value: Math.max(1, Math.round(value)) });
/** @param {{size?: number | null, boost?: boolean | null}} o */
export function memoryOp(o) {
  /** @type {any} */ const iv = { op: 'memory' };
  if (o.size !== null && o.size !== undefined) iv.size = Math.max(0, Math.round(o.size));
  if (o.boost !== null && o.boost !== undefined) iv.boost = !!o.boost;
  return iv;
}
/** @param {number} value */
export const stride = (value) => ({ op: 'stride', value: Math.max(1, Math.round(value)) });
/** @param {number[]} translation @param {number} yawDeg */
export const egoPerturb = (translation, yawDeg) => ({ op: 'ego_perturb', translation, yaw_deg: yawDeg });
/** @param {string} target @param {number[]} translation @param {number[]} rotationDeg */
export const calibPerturb = (target, translation, rotationDeg) => ({ op: 'calib_perturb', target, translation, rotation_deg: rotationDeg });
/** @param {Array<[number, number]>} pairs @param {boolean} [symmetric] */
export const blockAttention = (pairs, symmetric = true) => ({ op: 'block_attention', pairs, symmetric });

/** @param {number} v @param {number} d */
function round(v, d) { const k = 10 ** d; return Math.round(v * k) / k; }
/** @param {number} v @param {number} lo @param {number} hi */
export function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

/**
 * Preset "drop each sensor for this detection": one variant per existing sensor group (and per map when asked).
 * @param {any} model @param {number} slot @param {{maps?: boolean}} [o]
 */
export function sweepVariants(model, slot, o = {}) {
  const t = sensorTargets(model).filter((x) => o.maps || x.kind === 'group');
  return [{ label: 'baseline', interventions: [] },
    ...t.map((x) => ({ label: `drop ${x.label}`, interventions: [scaleInput(x.value, [slot], 0)] }))];
}

/** Single-instance ops: adding one replaces the previous one of the same op. */
const SINGLE = new Set(['score_threshold', 'top_k', 'memory', 'stride', 'clear_memory', 'ego_perturb']);

/**
 * Add an intervention to the pending list (single-instance ops replace, moves of the same slot replace).
 * @param {any[]} list @param {any} iv @returns {any[]}
 */
export function addPending(list, iv) {
  const keep = list.filter((x) => !(SINGLE.has(iv.op) && x.op === iv.op) && !(iv.op === 'move_ref' && x.op === 'move_ref' && x.slot === iv.slot));
  return [...keep, iv];
}

/**
 * Pending interventions that still make sense on another frame / session: slot- or location-specific ones
 * (moves, injections, memory-slot resets, attention blocks, per-slot drops) are dropped.
 * @param {any[]} list @returns {any[]}
 */
export function portablePending(list) {
  return list.filter((iv) => !['move_ref', 'inject_query', 'reset_memory_slot', 'block_attention'].includes(iv.op) &&
    !((iv.op === 'drop_input' || iv.op === 'scale_input') && iv.slots && iv.slots.length));
}

/** Short label of an intervention (mirrors protocol.describe). @param {any} iv */
export function describe(iv) {
  const sl = (/** @type {number[] | null} */ s) => (s && s.length ? `slot${s.length > 1 ? 's' : ''} ${s.slice(0, 4).join(',')}${s.length > 4 ? '…' : ''}` : 'all slots');
  switch (iv.op) {
    case 'drop_input': return `drop ${iv.target} (${sl(iv.slots)})`;
    case 'scale_input': return `scale ${iv.target} ×${iv.scale} (${sl(iv.slots)})`;
    case 'clear_memory': return 'clear memory';
    case 'reset_memory_slot': return `reset memory ${sl(iv.slots)}`;
    case 'move_ref': return `move slot ${iv.slot} → (${iv.xyz[0].toFixed(1)}, ${iv.xyz[1].toFixed(1)})`;
    case 'inject_query': return `inject query @ (${iv.xyz[0].toFixed(1)}, ${iv.xyz[1].toFixed(1)})`;
    case 'score_threshold': return `score threshold ${iv.value}`;
    case 'top_k': return `top-k ${iv.value}`;
    case 'memory': return `memory${iv.size !== undefined ? ' size ' + iv.size : ''}${iv.boost !== undefined ? ' boost ' + (iv.boost ? 'on' : 'off') : ''}`;
    case 'stride': return `stride ${iv.value}`;
    case 'ego_perturb': return `ego +(${iv.translation.join(', ')}) m, yaw ${iv.yaw_deg}°`;
    case 'calib_perturb': return `calib ${iv.target} +(${iv.translation.join(', ')}) m, (${iv.rotation_deg.join(', ')})°`;
    case 'block_attention': return `block attention ${iv.pairs.map((/** @type {number[]} */ p) => p.join(iv.symmetric ? '↔' : '→')).join('; ')}`;
    default: return String(iv.op);
  }
}

/**
 * Session frame range for a focus frame: [focus - preroll, focus] clipped to the sequence's frames.
 * @param {number[]} frames @param {number} focus @param {number} preroll
 * @returns {{frames: [number, number], focus: number} | {frame: number}}
 */
export function sessionRange(frames, focus, preroll) {
  if (!preroll || preroll <= 0) return { frame: focus };
  const idx = frames.indexOf(focus);
  if (idx < 0) return { frame: focus };
  const a = frames[Math.max(0, idx - Math.round(preroll))];
  return a === focus ? { frame: focus } : { frames: [a, focus], focus };
}

const DIFF_KINDS = /** @type {const} */ (['appeared', 'vanished', 'matching_changed', 'moved', 'score_changed']);

/**
 * Diff table rows: one row per slot (first category wins in the order appeared, vanished, matching, moved, score).
 * @param {any} diff
 * @returns {Array<{kind: string, slot: number, cls: number, scoreBase: number | null, scoreNew: number | null, delta: number,
 *   shift: number | null, statusBase: string | null, statusNew: string | null, gtBase: number | null, gtNew: number | null, kinds: string[]}>}
 */
export function diffRows(diff) {
  if (!diff) return [];
  /** @type {Map<number, any>} */
  const by = new Map();
  for (const k of DIFF_KINDS) {
    for (const e of diff[k] || []) {
      const r = by.get(e.slot);
      if (r) { if (!r.kinds.includes(k)) r.kinds.push(k); continue; }
      by.set(e.slot, { kind: k, slot: e.slot, cls: e.cls, scoreBase: e.score_base, scoreNew: e.score_new, delta: e.delta,
        shift: e.shift_m, statusBase: e.status_base, statusNew: e.status_new, gtBase: e.gt_base, gtNew: e.gt_new, kinds: [k] });
    }
  }
  const order = Object.fromEntries(DIFF_KINDS.map((k, i) => [k, i]));
  return Array.from(by.values()).sort((a, b) => (order[a.kind] - order[b.kind]) || (Math.abs(b.delta) - Math.abs(a.delta)) || (a.slot - b.slot));
}

/** Human summary of the counts diff. @param {any} diff */
export function diffSummary(diff) {
  if (!diff) return '';
  const c = diff.counts || {};
  const part = (/** @type {string} */ k) => (c[k] ? `${k.toUpperCase()} ${c[k].base}→${c[k].new}${c[k].delta ? ` (${c[k].delta > 0 ? '+' : ''}${c[k].delta})` : ''}` : '');
  const n = diff.n || {};
  return [['tp', 'fp', 'fn'].map(part).filter(Boolean).join(' · '),
    `${n.appeared || 0} appeared, ${n.vanished || 0} vanished, ${n.moved || 0} moved, ${n.score_changed || 0} score Δ, ${n.matching_changed || 0} matching changes`].join(' | ');
}

/**
 * BEV plan of a result: baseline boxes (dashed), intervened boxes (status colours), GT, shift arrows, markers for
 * moved / injected queries. Pure data; the tab maps roles to colours.
 * @param {any} result @param {{selectedSlot?: number | null, showBaseline?: boolean, gt?: any[]}} [o]
 */
export function bevPlan(result, o = {}) {
  /** @type {any[]} */ const boxes = [];
  /** @type {any[]} */ const arrows = [];
  /** @type {any[]} */ const markers = [];
  if (!result) return { boxes, arrows, markers };
  const base = new Map((result.baseline?.detections || []).map((/** @type {any} */ d) => [d.slot, d]));
  const now = new Map((result.detections || []).map((/** @type {any} */ d) => [d.slot, d]));
  for (const g of o.gt || []) boxes.push({ role: 'gt', center: g.center, size: g.size, yaw: g.yaw, id: g.id, ignore: !!g.ignore });
  if (o.showBaseline !== false) {
    for (const d of base.values()) boxes.push({ role: now.has(d.slot) ? 'base' : 'vanished', slot: d.slot, center: d.center, size: d.size, yaw: d.yaw, status: d.status, score: d.score, det_id: d.det_id });
  }
  for (const d of now.values()) {
    const b = base.get(d.slot);
    boxes.push({ role: b ? 'new' : 'appeared', slot: d.slot, center: d.center, size: d.size, yaw: d.yaw, status: d.status, score: d.score, det_id: d.det_id, selected: d.slot === o.selectedSlot });
    if (b && Math.hypot(d.center[0] - b.center[0], d.center[1] - b.center[1]) > 0.3) arrows.push({ from: b.center, to: d.center, slot: d.slot });
  }
  for (const r of result.records || []) {
    if ((r.op === 'move_ref' || r.op === 'inject_query') && r.xyz) markers.push({ kind: r.op, x: r.xyz[0], y: r.xyz[1], slot: r.slot });
  }
  return { boxes, arrows, markers };
}

/**
 * Per-layer score series of one slot from a result's ``slots`` entry.
 * @param {any} entry @returns {{labels: string[], base: Array<number | null>, now: Array<number | null>} | null}
 */
export function layerSeries(entry) {
  if (!entry) return null;
  const b = entry.base || [], n = entry.new || [];
  const L = Math.max(b.length, n.length);
  if (!L) return null;
  const labels = Array.from({ length: L }, (_, i) => `L${i}`);
  return { labels, base: labels.map((_, i) => (b[i] ? b[i].score : null)), now: labels.map((_, i) => (n[i] ? n[i].score : null)) };
}

/**
 * Toggle a history entry in the compare selection (max two; the oldest selection drops out).
 * @param {string[]} sel @param {string} id @returns {string[]}
 */
export function toggleCompare(sel, id) {
  if (sel.includes(id)) return sel.filter((x) => x !== id);
  return [...sel, id].slice(-2);
}

/** @param {{run: string, seq: string, focus?: number, frame?: number, id: string}} s */
export function exportName(s) {
  const safe = (/** @type {string} */ x) => String(x).replace(/[^A-Za-z0-9_.-]+/g, '_');
  return `whatif_${safe(s.run)}_${safe(s.seq)}_${s.focus ?? s.frame ?? 0}_${safe(s.id)}.json`;
}

/**
 * Row of a sweep result for the table: Δscore vs the baseline row and the status change.
 * @param {any} sweep @returns {Array<{label: string, score: number | null, delta: number | null, status: string | null, statusBase: string | null}>}
 */
export function sweepRows(sweep) {
  const rows = (sweep && sweep.rows) || [];
  const base = rows.length ? rows[0].slot : null;
  const b = base ? (base.score_new ?? base.score_base) : null;
  return rows.map((/** @type {any} */ r) => {
    const s = r.slot ? (r.slot.score_new ?? null) : null;
    return { label: r.label, score: s, delta: s !== null && b !== null ? Math.round((s - b) * 1e4) / 1e4 : null,
      status: r.slot ? r.slot.status_new : null, statusBase: r.slot ? r.slot.status_base : null };
  });
}

/** Unsupported ops of a session as {op: reason}. @param {any} session */
export function unsupportedOps(session) {
  return (session && session.unsupported) || {};
}

/** Whether the model of a session is temporal (memory ops available). @param {any} session */
export function isTemporal(session) {
  const m = session && session.model;
  return !!(m && m.temporal && m.memory_size > 0);
}
