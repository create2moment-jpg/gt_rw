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
/**
 * Ego motion relative to the recording (protocol op ego_motion; adapters/live/gtdebug_live/ego.py). Modes:
 * as_recorded (no-op), no_compensation, scale (k), zero_yaw, zero_translation, delta (translation m, yaw_deg on top).
 * @param {string} mode @param {{k?: number, translation?: number[], yaw_deg?: number, scope?: 'focus' | 'all'}} [o]
 */
export function egoMotion(mode, o = {}) {
  /** @type {any} */ const iv = { op: 'ego_motion', mode };
  if (mode === 'scale') iv.k = clamp(Number(o.k ?? 1), 0, 4);
  if (mode === 'delta') { iv.translation = (o.translation || [0, 0, 0]).map((v) => round(Number(v) || 0, 3)); iv.yaw_deg = round(Number(o.yaw_deg) || 0, 3); }
  if (o.scope === 'all') iv.scope = 'all';
  return iv;
}
/** Extra ego motion on top of the recording (the old ego_perturb). @param {number[]} translation @param {number} yawDeg */
export const egoPerturb = (translation, yawDeg) => egoMotion('delta', { translation, yaw_deg: yawDeg });
/**
 * Δt the head uses for target-motion prediction (protocol op dt_override).
 * @param {{dt_s?: number, hz?: number, scope?: 'focus' | 'all'}} o
 */
export function dtOverride(o) {
  /** @type {any} */ const iv = { op: 'dt_override' };
  if (o.hz !== undefined && o.hz !== null) iv.hz = o.hz; else iv.dt_s = o.dt_s;
  if (o.scope === 'all') iv.scope = 'all';
  return iv;
}

/**
 * Ego presets of the builder (all relative to the recorded motion; none is the default).
 * `relative`: needs recorded ego motion (no-op on a run without it).
 * @type {Array<{id: string, label: string, title: string, relative: boolean, make: (scope?: 'focus' | 'all') => any}>}
 */
export const EGO_PRESETS = [
  { id: 'nocomp', label: 'No ego compensation', relative: true, title: 'curr←prev = identity: the memory is propagated without ego-motion compensation', make: (scope) => egoMotion('no_compensation', { scope }) },
  { id: 'half', label: 'Ego motion ×0.5', relative: true, title: 'half the recorded translation and yaw', make: (scope) => egoMotion('scale', { k: 0.5, scope }) },
  { id: 'double', label: 'Ego motion ×2', relative: true, title: 'twice the recorded translation and yaw', make: (scope) => egoMotion('scale', { k: 2, scope }) },
  { id: 'noyaw', label: 'Drop yaw', relative: true, title: 'keep the recorded translation, drop the rotation', make: (scope) => egoMotion('zero_yaw', { scope }) },
  { id: 'dt15', label: 'Δt = 1/15 s', relative: false, title: 'the head predicts target motion with Δt = 1/15 s (15 Hz inference) instead of the recorded Δt', make: (scope) => dtOverride({ hz: 15, scope }) },
  { id: 'dt2', label: 'Δt = 1/2 s', relative: false, title: 'the head predicts target motion with Δt = 0.5 s (2 Hz, training rate) instead of the recorded Δt', make: (scope) => dtOverride({ hz: 2, scope }) },
];

/**
 * Whether the ego presets can be used in a session: {ok, reason, relativeOk, relativeReason}.
 * @param {any} session
 */
export function egoAvailability(session) {
  if (!session) return { ok: false, reason: 'no session', relativeOk: false, relativeReason: 'no session' };
  const u = unsupportedOps(session);
  const why = u.ego_motion || (!isTemporal(session) ? 'the model has no temporal memory: ego motion only enters through the memory propagation' : null);
  if (why) return { ok: false, reason: why, relativeOk: false, relativeReason: why };
  const e = session.ego;
  const none = e && e.has_motion === false;
  return { ok: true, reason: null, relativeOk: !none, relativeReason: none ? 'this run has no recorded ego motion (identity ego poses): use the advanced delta' : null };
}

/**
 * Readout rows of one recorded (or applied) ego motion: [label, value, title?].
 * @param {any} ro ego.readout() dict @returns {Array<[string, string, string?]>}
 */
export function egoReadoutRows(ro) {
  if (!ro) return [];
  const f = (/** @type {number | null | undefined} */ v, /** @type {number} */ d) => (v === null || v === undefined ? '—' : Number(v).toFixed(d));
  const sgn = (/** @type {number | null | undefined} */ v, /** @type {number} */ d) => (v === null || v === undefined ? '—' : `${v > 0 ? '+' : ''}${Number(v).toFixed(d)}`);
  if (ro.first) return [['ego motion', 'first frame of the sequence: no previous frame (memory starts empty)', ro.source]];
  /** @type {Array<[string, string, string?]>} */ const rows = [
    ['ego moved (prev → curr)', `${sgn(ro.ego_dx, 2)} m fwd, ${sgn(ro.ego_dy, 2)} m left, yaw ${sgn(ro.ego_dyaw_deg, 2)}°`, 'the ego\'s own motion in the previous frame\'s axes'],
    ['curr←prev (model input)', `Δx ${sgn(ro.dx, 3)}, Δy ${sgn(ro.dy, 3)} m, Δyaw ${sgn(ro.dyaw_deg, 3)}°`, 'translation and yaw of curr_T_prev = inv(T_curr)·T_prev, which maps the memory into the current frame'],
    ['Δt', ro.dt_s === null || ro.dt_s === undefined ? '—' : `${f(ro.dt_s, 3)} s (${f(ro.hz, 1)} Hz)`],
    ['speed / yaw rate', `${f(ro.speed_mps, 2)} m/s (${ro.speed_mps === null || ro.speed_mps === undefined ? '—' : (ro.speed_mps * 3.6).toFixed(0)} km/h) · ${sgn(ro.yaw_rate_dps, 2)} °/s`, `rates: ${ro.rates_source || ''}`],
    ['source', ro.identity ? `${ro.source} (identity: no ego motion)` : ro.source],
  ];
  return rows;
}

/**
 * Per-sequence ego strip: series for a line chart + the frames with the fastest rotation (to pick interesting ones).
 * @param {any[] | null | undefined} strip rows {index, dt_s, speed_mps, yaw_rate_dps, first, identity}
 * @param {number} [focus] @param {number} [top]
 */
export function egoStrip(strip, focus, top = 5) {
  const rows = (strip || []).filter((r) => !r.first);
  const labels = rows.map((r) => String(r.index));
  const speed = rows.map((r) => (r.speed_mps ?? null));
  const yawRate = rows.map((r) => (r.yaw_rate_dps ?? null));
  const dt = rows.map((r) => (r.dt_s ?? null));
  const fastest = rows.filter((r) => r.yaw_rate_dps !== null && r.yaw_rate_dps !== undefined)
    .sort((a, b) => Math.abs(b.yaw_rate_dps) - Math.abs(a.yaw_rate_dps) || a.index - b.index).slice(0, top)
    .map((r) => ({ index: r.index, yaw_rate_dps: r.yaw_rate_dps }));
  const dts = dt.filter((v) => v !== null).map(Number);
  const med = dts.length ? dts.slice().sort((a, b) => a - b)[Math.floor(dts.length / 2)] : null;
  const gaps = med ? rows.filter((r) => r.dt_s && r.dt_s > 1.5 * med).map((r) => r.index) : [];
  const fi = focus === undefined ? -1 : rows.findIndex((r) => r.index === focus);
  return { labels, speed, yawRate, dt, focusIdx: fi, fastest, gaps, medianDt: med, n: rows.length };
}

/**
 * Memory-slot reference point shifts of a result (largest effect first, capped).
 * @param {any} ms result.memory_shift @param {number} [limit]
 */
export function memoryShiftRows(ms, limit = 12) {
  if (!ms || !ms.slots) return [];
  return ms.slots.slice(0, limit).map((/** @type {any} */ r) => ({ slot: r.slot, from: r.ref_base, to: r.ref_new, shift: r.shift_m, score: r.score_base ?? null }));
}
/** @param {string} target @param {number[]} translation @param {number[]} rotationDeg */
export const calibPerturb = (target, translation, rotationDeg) => ({ op: 'calib_perturb', target, translation, rotation_deg: rotationDeg });
/** @param {Array<[number, number]>} pairs @param {boolean} [symmetric] */
export const blockAttention = (pairs, symmetric = true) => ({ op: 'block_attention', pairs, symmetric });
/** Fewer queries: keep the first ``keep`` slots of a slot group (the rest are switched off for the head run).
 * @param {string} group @param {number} keep */
export const fewerQueries = (group, keep) => ({ op: 'disable_slots', group, keep });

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
const SINGLE = new Set(['score_threshold', 'top_k', 'memory', 'stride', 'clear_memory', 'ego_motion', 'dt_override']);
/** @param {string} op */
const canonOp = (op) => (op === 'ego_perturb' ? 'ego_motion' : op);

/**
 * Add an intervention to the pending list (single-instance ops replace, moves of the same slot replace; an
 * ``ego_motion`` mode "as_recorded" just removes a pending ego change).
 * @param {any[]} list @param {any} iv @returns {any[]}
 */
export function addPending(list, iv) {
  const op = canonOp(iv.op);
  const keep = list.filter((x) => !(SINGLE.has(op) && canonOp(x.op) === op) && !(iv.op === 'move_ref' && x.op === 'move_ref' && x.slot === iv.slot));
  if (op === 'ego_motion' && iv.mode === 'as_recorded') return keep;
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
    case 'ego_perturb': return `ego motion +(${(iv.translation || [0, 0]).slice(0, 2).join(', ')}) m, yaw ${iv.yaw_deg || 0}°`;
    case 'ego_motion': {
      const all = iv.scope === 'all' ? ' (all frames)' : '';
      switch (iv.mode) {
        case 'no_compensation': return `no ego compensation${all}`;
        case 'scale': return `ego motion ×${iv.k}${all}`;
        case 'zero_yaw': return `ego motion without yaw${all}`;
        case 'zero_translation': return `ego motion without translation${all}`;
        case 'delta': return `ego motion +(${(iv.translation || [0, 0]).slice(0, 2).join(', ')}) m, yaw ${iv.yaw_deg || 0}°${all}`;
        default: return `ego motion as recorded${all}`;
      }
    }
    case 'dt_override': {
      const dt = iv.hz ? 1 / iv.hz : iv.dt_s;
      return `Δt = ${iv.hz ? `1/${iv.hz}` : String(iv.dt_s)} s (${(1 / dt).toFixed(dt < 0.1 ? 0 : 1)} Hz)${iv.scope === 'all' ? ' (all frames)' : ''}`;
    }
    case 'calib_perturb': return `calib ${iv.target} +(${iv.translation.join(', ')}) m, (${iv.rotation_deg.join(', ')})°`;
    case 'disable_slots': return iv.group !== undefined ? `fewer queries: ${iv.group} keeps ${iv.keep}` : `disable ${sl(iv.slots)}`;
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
 * @param {any} result @param {{selectedSlot?: number | null, showBaseline?: boolean, gt?: any[], maxRefShifts?: number}} [o]
 */
export function bevPlan(result, o = {}) {
  /** @type {any[]} */ const boxes = [];
  /** @type {any[]} */ const arrows = [];
  /** @type {any[]} */ const markers = [];
  /** @type {any[]} */ const refShifts = [];
  if (!result) return { boxes, arrows, markers, refShifts };
  // memory slots whose propagated reference point an ego / Δt intervention moved (the ones that matter: listed first)
  for (const r of ((result.memory_shift && result.memory_shift.slots) || []).slice(0, o.maxRefShifts ?? 24)) {
    if (r.shift_m > 0.05 && r.ref_base && r.ref_new) refShifts.push({ from: r.ref_base, to: r.ref_new, slot: r.slot, shift: r.shift_m });
  }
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
  return { boxes, arrows, markers, refShifts };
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

/**
 * Keeps a what-if session alive while the What-if tab is not shown (owner request 2026-12-04: leaving the tab used
 * to cancel the model recompute and close the session, so coming back recomputed the whole window). One session
 * per page: `key` = [engine, run, seq, range]. While the tab is away the open keeps running; its result, the history
 * and the shown result are restored on return. A different key closes the kept session. `storage` (sessionStorage)
 * remembers {key, sid} so a page reload can pick the server session up again.
 */
export class SessionKeeper {
  /** @param {(sid: string) => any} closeFn @param {{getItem: Function, setItem: Function, removeItem: Function} | null} [storage] */
  constructor(closeFn, storage = null) {
    this.closeFn = closeFn;
    this.storage = storage;
    this.key = '';
    /** @type {Promise<any> | null} */ this.opening = null;
    /** @type {any} */ this.state = null;
  }

  /** The kept state for `key` (and forget it: the tab owns it again), or null. @param {string} key */
  take(key) {
    if (this.key !== key || !this.state) return null;
    const st = this.state;
    this.state = null;
    return st;
  }

  /** An open still running for `key`, or null. @param {string} key */
  pending(key) { return this.key === key ? this.opening : null; }

  /**
   * Start keeping `key`: a kept session of another key is closed (now, or when its open finishes).
   * `open()` resolves to {session, result}; its state is kept until the tab takes it.
   * @param {string} key @param {() => Promise<{session: any, result: any}>} open
   */
  start(key, open) {
    this.release(key);
    this.key = key;
    this.state = null;
    const p = open().then((r) => {
      if (this.key === key && this.opening === p) {
        this.state = { session: r.session, result: r.result, history: [], sweep: null, compareSel: [] };
        this.remember(key, r.session.id);
      } else if (r && r.session) {
        this.closeQuietly(r.session.id);
      }
      return r;
    }).finally(() => { if (this.opening === p) this.opening = null; });
    this.opening = p;
    return p;
  }

  /** The tab leaves: keep what it shows. @param {string} key @param {any} state {session, result, history, sweep, compareSel} */
  keep(key, state) {
    if (!state || !state.session) return;
    if (this.key !== key) this.release(key);
    this.key = key;
    this.state = state;
    this.remember(key, state.session.id);
  }

  /** Close what is kept for a key other than `key`. @param {string} key */
  release(key) {
    if (this.key === key) return;
    if (this.state && this.state.session) this.closeQuietly(this.state.session.id);
    this.state = null;
    this.opening = null;   // its .then closes the session when it finishes (key no longer matches)
    this.key = '';
    this.forget();
  }

  /** The tab closed this session itself. @param {string} sid */
  closed(sid) {
    if (this.state && this.state.session && this.state.session.id === sid) this.state = null;
    const r = this.recalled();
    if (r && r.sid === sid) this.forget();
  }

  /** @param {string} sid */
  closeQuietly(sid) {
    try { Promise.resolve(this.closeFn(sid)).catch(() => {}); } catch { /* best effort */ }
  }

  /** {key, sid} remembered across a page reload, or null. */
  recalled() {
    try {
      const v = this.storage ? JSON.parse(this.storage.getItem('gtwb.whatif.session') || 'null') : null;
      return v && typeof v.key === 'string' && typeof v.sid === 'string' ? v : null;
    } catch { return null; }
  }

  /** @param {string} key @param {string} sid */
  remember(key, sid) {
    try { if (this.storage) this.storage.setItem('gtwb.whatif.session', JSON.stringify({ key, sid })); } catch { /* storage off */ }
  }

  forget() {
    try { if (this.storage) this.storage.removeItem('gtwb.whatif.session'); } catch { /* storage off */ }
  }
}
