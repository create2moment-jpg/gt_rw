// @ts-check
/**
 * Model profile (schema 1.1, docs/decisions/0002-config-agnostic-workbench.md).
 *
 * One function, `resolveProfile`, turns a manifest (1.0 or 1.1) into everything the UI needs to
 * stay config-agnostic: slot groups, capabilities, model notes, config/task names. Missing 1.1
 * fields get the 1.0 defaults of schemas/README.md ("Schema 1.1"). The backend's optional
 * GET /api/runs/{run}/profile response can be passed as `opts.server`; it only fills fields the
 * manifest does not carry (the manifest stays the source of truth).
 *
 * Also here (all pure, unit-tested in tests/frontend/test_profile.js):
 *  - slot lookup helpers (kind of a slot, memory slot j, legacy "numLearned" numbers),
 *  - tensor rank rules for P sampling points per query,
 *  - capability gating of tabs and views,
 *  - the view -> note-id mapping for contextual note badges.
 */

/** @typedef {{solution: string | null, plugins: Record<string, string>, values: Record<string, any>, hash: string}} RunConfig */

/** @typedef {'learned' | 'memory' | 'radar' | 'other'} SlotKind */

/** q.slot_type codes (schemas/README.md). */
export const SLOT_TYPE_CODE = /** @type {const} */ ({ learned: 0, memory: 1, radar: 2, other: 3 });
/** @type {SlotKind[]} */
export const SLOT_KINDS = ['learned', 'memory', 'radar', 'other'];

/** @param {number | null | undefined} code @returns {SlotKind} */
export function slotKindFromCode(code) {
  return SLOT_KINDS[code ?? 3] ?? 'other';
}

/** @param {any} k @returns {SlotKind} */
function normKind(k) {
  return SLOT_KINDS.includes(k) ? k : 'other';
}

/**
 * @typedef {Object} SlotGroup
 * @property {string} id
 * @property {SlotKind} kind
 * @property {number} start
 * @property {number} count
 * @property {number} end      start + count (exclusive)
 * @property {number} code     q.slot_type code of the kind
 * @property {string} label    display name ("Learned", "Radar", ...)
 */

/**
 * @typedef {Object} Capabilities
 * @property {boolean} temporal_memory
 * @property {number} memory_size
 * @property {boolean} cross_attn_weights
 * @property {number} num_sampling_points
 * @property {boolean} radar_queries
 * @property {boolean} camera_heads
 * @property {boolean} subclasses
 * @property {boolean | null} self_attention  null = unknown (1.0 bundle and no frame tensors seen yet)
 */

/** @typedef {{id: string, level: string, text: string, ref: string | null}} ModelNote */

/**
 * @typedef {Object} Profile
 * @property {string} schemaVersion
 * @property {boolean} explicit       true when the manifest carried 1.1 slot_groups/capabilities
 * @property {string | null} configName
 * @property {string | null} taskId
 * @property {string | null} headType
 * @property {string | null} profileName  manifest.source.profile (capture profile that supplied notes)
 * @property {SlotGroup[]} slotGroups
 * @property {number} numSlots
 * @property {number} numLearned     total slots of kind "learned"
 * @property {number} numMemory      total slots of kind "memory"
 * @property {number} memoryStart    start of the (first) memory group; numSlots when there is none
 * @property {Capabilities} capabilities
 * @property {ModelNote[]} notes
 * @property {FovSector[]} fovSectors  metric FOV sectors (manifest.model.fov_metric_ranges_deg, schema 1.5), [] when none
 * @property {string | null} labelStream  GT stream the run was evaluated against (manifest.model.label_stream)
 * @property {number[][] | null} radarDetectionRange  [[xMin, xMax], [yMin, yMax]] of the radar detection range, or null
 * @property {{numQueries: number, scoreThreshold: number, heatmapHw: number[] | null} | null} radarProposals  manifest.model.radar_proposals (r.prop.* captured), or null
 * @property {RunConfig | null} [runConfig]  manifest.source.config: the workbench configuration the run was started with, or null
 * @property {string | null} [radarFilter]  manifest.source.radar_point_filter.spec (experimental radar point filter, decision 0012), or null
 * @property {RadarAccumulation | null} radarAccumulation  manifest.source.radar_accumulation (radar scans per sensor the voxelizer kept), or null
 * @property {string[]} warnings     layout problems found while resolving
 */

/** @typedef {{k: number, modelDefault: number | null, overridden: boolean}} RadarAccumulation */

/** @typedef {{name: string, from: number, to: number, radarOnly: boolean}} FovSector  counter-clockwise from..to, degrees */

/**
 * Valid sectors of a fov_metric_ranges_deg object (finite, within [-180, 180], not the full circle).
 * @param {any} raw @returns {FovSector[]}
 */
export function parseFovSectors(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return [];
  /** @type {FovSector[]} */
  const out = [];
  for (const [name, v] of Object.entries(raw)) {
    if (!Array.isArray(v) || v.length !== 2) continue;
    const a = num(v[0]);
    const b = num(v[1]);
    if (a === null || b === null || Math.abs(a) > 180 || Math.abs(b) > 180) continue;
    if (Math.abs((((b - a) % 360) + 360) % 360) < 1e-9) continue;
    out.push({ name, from: a, to: b, radarOnly: name.toLowerCase().startsWith('radar') });
  }
  return out;
}

/**
 * Sector name of an azimuth (degrees, atan2(y, x)); 'outside' when no declared sector contains it.
 * @param {FovSector[]} sectors @param {number} azDeg
 */
export function fovSectorOf(sectors, azDeg) {
  for (const s of sectors) {
    if ((((azDeg - s.from) % 360) + 360) % 360 <= (((s.to - s.from) % 360) + 360) % 360 + 1e-9) return s.name;
  }
  return 'outside';
}

/** @param {string} id */
function labelOf(id) {
  return id ? id.charAt(0).toUpperCase() + id.slice(1).replace(/_/g, ' ') : 'Group';
}

/** @param {any} v @returns {number | null} */
function num(v) {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/**
 * Resolve the model profile of a run.
 * @param {any} manifest
 * @param {{server?: any, hasAttention?: boolean | null, numSlots?: number | null}} [opts]
 *   server: optional /profile response; hasAttention: whether a frame's tensors contain
 *   q.layer.attn_topk_idx (1.0 default of self_attention); numSlots: N from tensor shapes,
 *   used only when the manifest has no slot layout at all.
 * @returns {Profile}
 */
export function resolveProfile(manifest, opts = {}) {
  const m = (manifest && manifest.model) || {};
  const src = (manifest && manifest.source) || {};
  const srv = opts.server && typeof opts.server === 'object' ? opts.server : {};
  /** @type {string[]} */
  const warnings = [];

  // ---- slot groups ----
  const rawGroups = Array.isArray(m.slot_groups) ? m.slot_groups : Array.isArray(srv.slot_groups) ? srv.slot_groups : null;
  /** @type {SlotGroup[]} */
  let groups = [];
  if (rawGroups && rawGroups.length) {
    groups = rawGroups
      .map((/** @type {any} */ g, /** @type {number} */ i) => {
        const kind = normKind(g && g.kind);
        const start = num(g && g.start) ?? 0;
        const count = Math.max(0, num(g && g.count) ?? 0);
        const id = String((g && g.id) || kind || `group${i}`);
        return { id, kind, start, count, end: start + count, code: SLOT_TYPE_CODE[kind], label: labelOf(id) };
      })
      .sort((/** @type {SlotGroup} */ a, /** @type {SlotGroup} */ b) => a.start - b.start);
    let expect = 0;
    for (const g of groups) {
      if (g.start !== expect) warnings.push(`slot group ${g.id} starts at ${g.start}, expected ${expect} (groups must be contiguous from 0)`);
      expect = g.end;
    }
  } else {
    const nl = num(m.num_learned_queries);
    const nm = num(m.num_memory_tokens);
    if (nl !== null || nm !== null) {
      const L = Math.max(0, nl ?? 0);
      const M = Math.max(0, nm ?? 0);
      if (L > 0) groups.push({ id: 'learned', kind: 'learned', start: 0, count: L, end: L, code: 0, label: 'Learned' });
      if (M > 0) groups.push({ id: 'memory', kind: 'memory', start: L, count: M, end: L + M, code: 1, label: 'Memory' });
    } else if (opts.numSlots) {
      warnings.push('manifest has no slot layout; all slots shown as one group');
      groups.push({ id: 'slots', kind: 'other', start: 0, count: opts.numSlots, end: opts.numSlots, code: 3, label: 'Slots' });
    } else {
      warnings.push('manifest has no slot layout (num_learned_queries / slot_groups)');
    }
  }
  const numSlots = groups.reduce((acc, g) => Math.max(acc, g.end), 0);
  const sumKind = (/** @type {SlotKind} */ k) => groups.filter((g) => g.kind === k).reduce((a, g) => a + g.count, 0);
  const numLearned = sumKind('learned');
  const numMemory = sumKind('memory');
  const memGroup = groups.find((g) => g.kind === 'memory');
  const memoryStart = memGroup ? memGroup.start : numSlots;

  // ---- capabilities ----
  const mc = m.capabilities && typeof m.capabilities === 'object' ? m.capabilities : null;
  const sc = srv.capabilities && typeof srv.capabilities === 'object' ? srv.capabilities : {};
  const raw = { ...sc, ...(mc || {}) };
  /** @param {string} k @param {boolean} d */
  const bool = (k, d) => (typeof raw[k] === 'boolean' ? raw[k] : d);
  const memorySize = num(raw.memory_size) ?? numMemory;
  /** @type {Capabilities} */
  const capabilities = {
    temporal_memory: bool('temporal_memory', numMemory > 0),
    memory_size: memorySize,
    cross_attn_weights: bool('cross_attn_weights', false),
    num_sampling_points: Math.max(1, num(raw.num_sampling_points) ?? 1),
    radar_queries: bool('radar_queries', groups.some((g) => g.kind === 'radar')),
    camera_heads: bool('camera_heads', false),
    subclasses: bool('subclasses', false),
    self_attention: typeof raw.self_attention === 'boolean' ? raw.self_attention : opts.hasAttention ?? null,
  };

  // ---- notes ----
  const rawNotes = Array.isArray(m.notes) ? m.notes : Array.isArray(srv.notes) ? srv.notes : [];
  /** @type {ModelNote[]} */
  const notes = rawNotes
    .filter((/** @type {any} */ n) => n && (n.id || n.text))
    .map((/** @type {any} */ n) => ({ id: String(n.id ?? ''), level: String(n.level ?? 'info'), text: String(n.text ?? ''), ref: n.ref ? String(n.ref) : null }));

  /** @param {...any} xs */
  const first = (...xs) => {
    for (const x of xs) if (x !== undefined && x !== null && x !== '') return String(x);
    return null;
  };
  return {
    schemaVersion: String((manifest && manifest.schema_version) || '1.0.0'),
    explicit: !!(m.slot_groups || mc),
    configName: first(m.config_name, src.config_name, srv.config_name),
    taskId: first(m.task_id, src.task_id, srv.task_id),
    headType: first(m.head_type, srv.head_type),
    profileName: first(src.profile, srv.profile),
    slotGroups: groups,
    numSlots,
    numLearned,
    numMemory,
    memoryStart,
    capabilities,
    notes,
    fovSectors: parseFovSectors(m.fov_metric_ranges_deg ?? srv.fov_metric_ranges_deg),
    labelStream: first(m.label_stream, srv.label_stream),
    radarDetectionRange: Array.isArray(m.radar_detection_range) && m.radar_detection_range.length === 2 ? m.radar_detection_range : null,
    radarProposals: parseRadarProposals(m.radar_proposals),
    radarAccumulation: parseRadarAccumulation(src.radar_accumulation),
    runConfig: parseRunConfig(src.config),
    radarFilter: src.radar_point_filter && typeof src.radar_point_filter.spec === 'string' && src.radar_point_filter.spec ? src.radar_point_filter.spec : null,
    warnings,
  };
}

/**
 * manifest.source.config: the workbench configuration the run was started with. null when absent (older runs, runs started in a
 * terminal) or malformed.
 * @param {any} v @returns {RunConfig | null}
 */
export function parseRunConfig(v) {
  const table = (/** @type {any} */ t) => !!t && typeof t === 'object' && !Array.isArray(t);
  if (!table(v) || typeof v.hash !== 'string' || !table(v.values) || !table(v.plugins)) return null;
  return { solution: typeof v.solution === 'string' ? v.solution : null, plugins: v.plugins, values: v.values, hash: v.hash };
}

/**
 * Pure: what differs between two run configurations: setting keys, then `plugin <id>` for a plugin that is missing or has another version.
 * @param {RunConfig | null | undefined} a @param {RunConfig | null | undefined} b @returns {string[]}
 */
export function runConfigDiff(a, b) {
  if (!a || !b || a.hash === b.hash) return [];
  const diff = (/** @type {Record<string, any>} */ x, /** @type {Record<string, any>} */ y) =>
    [...new Set([...Object.keys(x), ...Object.keys(y)])].sort().filter((k) => JSON.stringify(x[k]) !== JSON.stringify(y[k]));
  return [...diff(a.values, b.values), ...diff(a.plugins, b.plugins).map((p) => `plugin ${p}`)];
}

/**
 * manifest.source.radar_accumulation (decision 0008): k = newest scans per sensor kept by the model's radar voxelizer.
 * null when absent or k is not a positive integer (older runs, a model without radar voxelizer).
 * @param {any} v @returns {RadarAccumulation | null}
 */
export function parseRadarAccumulation(v) {
  const k = v && v.voxelizer_frames_per_sensor;
  if (!Number.isInteger(k) || k < 1) return null;
  const d = Number.isInteger(v.model_default) ? v.model_default : null;
  return { k, modelDefault: d, overridden: v.overridden === true || (d !== null && k !== d) };
}

/**
 * Run selector suffix: " · radar k=3" when the run was captured with another scans-per-sensor value than the model default.
 * Also " · radar filter" when the run was captured with the experimental radar point filter.
 * @param {{radar_frames_per_sensor?: number | null, radar_frames_overridden?: boolean | null, radar_point_filter?: string | null}} r run list row
 */
export function radarKLabel(r) {
  if (!r) return '';
  const k = r.radar_frames_overridden && Number.isInteger(r.radar_frames_per_sensor) ? ` · radar k=${r.radar_frames_per_sensor}` : '';
  return k + (r.radar_point_filter ? ' · radar filter' : '');
}

/**
 * Overview row text: "6 (model default)" / "3 (overridden; model default 6)"; null when unknown.
 * @param {RadarAccumulation | null} a
 */
export function radarKText(a) {
  if (!a) return null;
  return a.overridden ? `${a.k} (overridden; model default ${a.modelDefault ?? '?'})` : `${a.k} (model default)`;
}

/** manifest.model.radar_proposals ({num_queries, score_threshold, heatmap_hw}) or null. @param {any} v */
function parseRadarProposals(v) {
  if (!v || typeof v !== 'object') return null;
  const n = Number(v.num_queries);
  const thr = Number(v.score_threshold);
  return {
    numQueries: Number.isFinite(n) ? n : 0, scoreThreshold: Number.isFinite(thr) ? thr : 0,
    heatmapHw: Array.isArray(v.heatmap_hw) && v.heatmap_hw.length === 2 ? v.heatmap_hw.map(Number) : null,
  };
}

// ---------------- slot helpers ----------------

/**
 * Slot layout accepted by the helpers below: a Profile, or a legacy number `numLearned`
 * (1.0 layout: learned [0, n), memory [n, ...)).
 * @typedef {Profile | number} LayoutLike
 */

/**
 * Group containing a slot (null when outside every group).
 * @param {Profile} profile @param {number} slot
 * @returns {SlotGroup | null}
 */
export function groupOfSlot(profile, slot) {
  for (const g of profile.slotGroups) if (slot >= g.start && slot < g.end) return g;
  return null;
}

/**
 * Kind of a slot.
 * @param {LayoutLike} layout @param {number | null | undefined} slot
 * @returns {SlotKind | null}
 */
export function slotKind(layout, slot) {
  if (slot === null || slot === undefined) return null;
  if (typeof layout === 'number') return slot < layout ? 'learned' : 'memory';
  const g = groupOfSlot(layout, slot);
  return g ? g.kind : 'other';
}

/** @param {LayoutLike} layout */
export function memoryStartOf(layout) {
  return typeof layout === 'number' ? layout : layout.memoryStart;
}

/**
 * Index j of a memory slot inside the memory group (-1 when the slot is not a memory slot).
 * @param {LayoutLike} layout @param {number} slot
 */
export function memoryIndex(layout, slot) {
  if (slotKind(layout, slot) !== 'memory') return -1;
  return slot - memoryStartOf(layout);
}

/**
 * Slot of memory entry j in the next frame (memory_selected_slots[j] -> memory.start + j).
 * @param {LayoutLike} layout @param {number} j
 */
export function memorySlot(layout, j) {
  return memoryStartOf(layout) + j;
}

/**
 * True when a slot keeps its identity across frames without memory (learned queries with fixed
 * reference points). Radar / other queries are data-dependent per frame.
 * @param {LayoutLike} layout @param {number} slot
 */
export function isPersistentSlot(layout, slot) {
  return slotKind(layout, slot) === 'learned';
}

/** @param {SlotGroup} g */
export function groupRangeText(g) {
  return `[${g.start}, ${g.end})`;
}

/**
 * One-line slot layout, e.g. "896 learned [0, 896) + 256 memory [896, 1152)".
 * @param {Profile} p
 */
export function slotLayoutText(p) {
  if (!p.slotGroups.length) return 'unknown slot layout';
  return p.slotGroups.map((g) => `${g.count} ${g.id} ${groupRangeText(g)}`).join(' + ');
}

/**
 * Slot-type filter options for the current profile ("all" + one per kind present).
 * @param {Profile | null} p
 * @returns {Array<{value: string, label: string}>}
 */
export function slotTypeOptions(p) {
  const kinds = p ? Array.from(new Set(p.slotGroups.map((g) => g.kind))) : ['learned', 'memory'];
  return [{ value: 'all', label: 'All' }, ...kinds.map((k) => ({ value: k, label: labelOf(k) }))];
}

// ---------------- rank rules (P sampling points) ----------------

/** 1.0 (P = 1) rank of tensors that gain a point axis at dim 2 when P > 1. */
export const BASE_RANK = /** @type {Record<string, number>} */ ({
  'q.layer.sample_point': 3,
  'q.layer.cam_uv': 4,
  'q.layer.cam_valid': 3,
  'q.layer.sensor_norm': 3,
  'q.layer.xattn_w': 3,
});

/**
 * Decide the point axis by rank: rank == base -> 1.0 layout (P = 1), rank == base + 1 -> P = shape[2].
 * @param {string} name @param {number[] | null | undefined} shape
 * @returns {{P: number, hasPointAxis: boolean}}
 */
export function pointAxis(name, shape) {
  const base = BASE_RANK[name];
  if (!shape || base === undefined) return { P: 1, hasPointAxis: false };
  if (shape.length === base + 1) return { P: shape[2], hasPointAxis: true };
  return { P: 1, hasPointAxis: false };
}

/**
 * @typedef {{shape: (name: string) => number[] | null, sub: (name: string, ...lead: number[]) => ArrayLike<number> | null, has?: (name: string) => boolean}} TensorLike
 */

/**
 * Per-point blocks of a per-layer, per-slot tensor: an array with one entry per sampling point
 * (length 1 for 1.0 layouts). Each entry is the trailing block (xyz, C×2 uv, C validity, M norms).
 * @param {TensorLike | null} T @param {string} name @param {number} layer @param {number} slot
 * @returns {ArrayLike<number>[] | null}
 */
export function perPoint(T, name, layer, slot) {
  if (!T) return null;
  const shape = T.shape(name);
  if (!shape) return null;
  const { P, hasPointAxis } = pointAxis(name, shape);
  if (!hasPointAxis) {
    const v = T.sub(name, layer, slot);
    return v ? [v] : null;
  }
  /** @type {ArrayLike<number>[]} */
  const out = [];
  for (let p = 0; p < P; p++) {
    const v = T.sub(name, layer, slot, p);
    if (v) out.push(v);
  }
  return out.length ? out : null;
}

/**
 * Element-wise reduction over points ("sum" for weights, "mean" for norms, "any" for validity).
 * @param {ArrayLike<number>[] | null} blocks @param {'sum' | 'mean' | 'any'} op
 * @returns {number[] | null}
 */
export function reducePoints(blocks, op) {
  if (!blocks || !blocks.length) return null;
  const n = blocks[0].length;
  const out = new Array(n).fill(0);
  for (const b of blocks) for (let i = 0; i < n; i++) out[i] = op === 'any' ? (out[i] || b[i] ? 1 : 0) : out[i] + b[i];
  if (op === 'mean') for (let i = 0; i < n; i++) out[i] /= blocks.length;
  return out;
}

/**
 * Number of sampling points captured in a bundle (rank rule on sample_point, else the profile).
 * @param {TensorLike | null} T @param {Profile | null} [p]
 */
export function samplingPoints(T, p) {
  const shape = T ? T.shape('q.layer.sample_point') : null;
  if (shape) return pointAxis('q.layer.sample_point', shape).P;
  return p ? p.capabilities.num_sampling_points : 1;
}

// ---------------- capability gating ----------------

/** @typedef {{available: boolean, reason: string | null}} Gate */

/** @typedef {'available' | 'missing' | 'unknown'} CapabilityState */

/**
 * Why each capability token ("needs" of a tab) is missing: one table, one text per token. A token
 * without an entry here is not a capability this workbench knows (see capabilityState).
 * @type {Record<string, string>}
 */
export const CAPABILITY_REASONS = {
  temporal_memory: 'This model has no temporal memory (capabilities.temporal_memory is false): there are no tracks, births, evictions or query lineage to show.',
  self_attention: 'Self-attention was not captured for this model (capabilities.self_attention is false).',
  slot_groups: 'This model has a single slot group, so there is nothing to compare side by side.',
};

/**
 * State of one capability token for a profile. 'unknown' = not resolved yet (self_attention null):
 * treated as available, the tab explains if the tensors lack it. An unrecognised token is 'missing'
 * (fail closed, the reason names the token) so a typo or a future plugin token never crashes.
 * @param {Profile} p @param {string} token
 * @returns {CapabilityState}
 */
export function capabilityState(p, token) {
  switch (token) {
    case 'temporal_memory': return p.capabilities.temporal_memory ? 'available' : 'missing';
    case 'self_attention': {
      const v = p.capabilities.self_attention;
      return v === false ? 'missing' : v === true ? 'available' : 'unknown';
    }
    case 'slot_groups': return p.slotGroups.length >= 2 ? 'available' : 'missing';
    default: return 'missing';
  }
}

/**
 * Whether content that needs these capabilities can be shown for the profile, with the explanation
 * otherwise (all missing reasons, joined). No profile = everything available.
 * @param {Profile | null} p @param {readonly string[]} [needs]
 * @returns {Gate}
 */
export function gate(p, needs = []) {
  if (!p) return { available: true, reason: null };
  const reasons = [];
  for (const token of needs) {
    if (capabilityState(p, token) !== 'missing') continue;
    reasons.push(CAPABILITY_REASONS[token] || `Unknown capability "${token}" is required, so it cannot be provided.`);
  }
  return reasons.length ? { available: false, reason: reasons.join(' ') } : { available: true, reason: null };
}

/**
 * Navigation label of a tab for this profile (only the slot-group tab changes).
 * @param {Profile | null} p @param {string} tabId @param {string} fallback
 */
export function tabLabel(p, tabId, fallback) {
  if (tabId !== 'learned-vs-tracked' || !p) return fallback;
  const [a, b] = defaultGroupPair(p);
  if (p.slotGroups.length === 2 && a && b) return `${a.label} vs ${b.label}`;
  return 'Slot groups';
}

/**
 * Default pair of groups for the slot-group comparison: the first learned group and the memory
 * group (or the next group of another kind).
 * @param {Profile} p
 * @returns {[SlotGroup | null, SlotGroup | null]}
 */
export function defaultGroupPair(p) {
  const gs = p.slotGroups;
  if (!gs.length) return [null, null];
  const a = gs.find((g) => g.kind === 'learned') || gs[0];
  const b = gs.find((g) => g !== a && g.kind === 'memory') || gs.find((g) => g !== a) || null;
  return [a, b];
}

/**
 * Which sensor-contribution view applies: model cross-attention weights when the model has them
 * (and they were captured), otherwise per-sensor sampled-vector norms.
 * @param {Profile | null} p @param {TensorLike | null} [T]
 * @returns {'weights' | 'norms'}
 */
export function sensorView(p, T) {
  if (!p || !p.capabilities.cross_attn_weights) return 'norms';
  if (T && T.has && !T.has('q.layer.xattn_w')) return 'norms';
  return 'weights';
}

/** @param {Profile | null} p */
export function hasLineage(p) {
  return !p || p.capabilities.temporal_memory;
}

// ---------------- model notes ----------------

/**
 * View context -> note id. A contextual badge is shown only when the run's manifest carries a note
 * with that id (model knowledge is data, decision 0002). Without notes every view stays neutral.
 */
export const VIEW_NOTES = /** @type {Record<string, string>} */ ({
  'tracking.eviction': 'F-32',
  'investigation.eviction': 'F-32',
  'sampling.points': 'F-12',
  'sensor.contributions': 'F-12',
  'sensor.out_of_view': 'F-10',
  'microscope.validity': 'F-10',
  'decoder.refinement': 'F-13',
});

/**
 * Note relevant to a view, or null.
 * @param {Profile | null} p @param {string} viewKey
 * @param {Record<string, string>} [map]
 * @returns {ModelNote | null}
 */
export function noteFor(p, viewKey, map = VIEW_NOTES) {
  if (!p) return null;
  const id = map[viewKey];
  if (!id) return null;
  return p.notes.find((n) => n.id === id) || null;
}

/**
 * Short config description for the top bar and run selector, e.g. "sparse_detection_x · sparse_detection".
 * @param {{configName?: string | null, taskId?: string | null, config_name?: string | null, task_id?: string | null}} x
 */
export function configLabel(x) {
  const c = x.configName ?? x.config_name ?? null;
  const t = x.taskId ?? x.task_id ?? null;
  return [c, t].filter(Boolean).join(' · ');
}

/**
 * Same config and task? Unknown values compare as equal (nothing to warn about).
 * @param {Profile | null} a @param {Profile | null} b
 */
export function sameConfig(a, b) {
  if (!a || !b) return true;
  const eq = (/** @type {string | null} */ x, /** @type {string | null} */ y) => x === null || y === null || x === y;
  return eq(a.configName, b.configName) && eq(a.taskId, b.taskId);
}
