// @ts-check
/**
 * Config-agnostic profile (schema 1.1, decision 0002): profile resolution with 1.0 defaults and
 * explicit 1.1 fields, slot helpers incl. radar groups, tensor rank rules, capability gating,
 * note mapping, and the mock profiles (gt / legacy / release / nontemporal).
 */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/core/profile.js');
  const REG = await import(base + 'js/tabs/registry.js');
  const fidx = await import(base + 'js/core/frameIndex.js');
  const sel = await import(base + 'js/core/selection.js');
  const filters = await import(base + 'js/core/filters.js');
  const tensors = await import(base + 'js/core/tensors.js');
  const data = await import(base + 'js/api/data.js');
  const tracking = await import(base + 'js/tabs/tracking.js');
  const compare = await import(base + 'js/tabs/compare.js');
  const lvt = await import(base + 'js/tabs/learnedVsTracked.js');
  const { MockBackend, mockRunsFor } = await import(base + 'js/api/mock.js');

  const m10 = { schema_version: '1.0.0', source: { config_name: 'cfg_a' }, model: { num_learned_queries: 512, num_memory_tokens: 128, num_layers: 3 } };
  const m11 = {
    schema_version: '1.1.0',
    source: { config_name: 'src_cfg', task_id: 'src_task', profile: 'gt' },
    model: {
      config_name: 'sparse_detection_x', task_id: 'sparse_detection', head_type: 'sparse_fusion',
      num_learned_queries: 896, num_memory_tokens: 256,
      slot_groups: [
        { id: 'learned', kind: 'learned', start: 0, count: 896 },
        { id: 'radar', kind: 'radar', start: 896, count: 32 },
        { id: 'memory', kind: 'memory', start: 928, count: 256 },
      ],
      capabilities: { temporal_memory: true, memory_size: 256, cross_attn_weights: true, num_sampling_points: 4, radar_queries: true, camera_heads: false, subclasses: false, self_attention: true },
      notes: [{ id: 'F-12', level: 'info', text: 'One sampling point per query.', ref: 'docs/x.md#f-12' }, { id: 'F-32', level: 'warn', text: 'Memory = top-K.' }],
    },
  };

  describe('profile resolution', () => {
    it('1.0 manifest: learned + memory groups and the spec defaults', () => {
      const p = P.resolveProfile(m10);
      expect(p.slotGroups.map((g) => [g.id, g.kind, g.start, g.count])).toEqual([['learned', 'learned', 0, 512], ['memory', 'memory', 512, 128]]);
      expect(p.numSlots).toBe(640);
      expect(p.memoryStart).toBe(512);
      expect(p.explicit).toBe(false);
      expect(p.capabilities).toEqual({
        temporal_memory: true, memory_size: 128, cross_attn_weights: false, num_sampling_points: 1,
        radar_queries: false, camera_heads: false, subclasses: false, self_attention: null,
      });
      expect(p.notes).toEqual([]);
      expect(p.configName).toBe('cfg_a');
      expect(p.taskId).toBeNull();
      expect(p.warnings).toEqual([]);
    });
    it('1.0 defaults: no memory -> no temporal memory; self_attention from frame tensors', () => {
      const p = P.resolveProfile({ model: { num_learned_queries: 300, num_memory_tokens: 0 } }, { hasAttention: false });
      expect(p.slotGroups.length).toBe(1);
      expect(p.capabilities.temporal_memory).toBe(false);
      expect(p.capabilities.memory_size).toBe(0);
      expect(p.capabilities.self_attention).toBe(false);
      expect(P.resolveProfile(m10, { hasAttention: true }).capabilities.self_attention).toBe(true);
    });
    it('1.1 manifest: explicit groups, capabilities, notes, names (model wins over source)', () => {
      const p = P.resolveProfile(m11);
      expect(p.explicit).toBe(true);
      expect(p.slotGroups.map((g) => g.code)).toEqual([0, 2, 1]);
      expect(p.numSlots).toBe(1184);
      expect(p.numLearned).toBe(896);
      expect(p.numMemory).toBe(256);
      expect(p.memoryStart).toBe(928);
      expect(p.capabilities.num_sampling_points).toBe(4);
      expect(p.capabilities.cross_attn_weights).toBe(true);
      expect(p.configName).toBe('sparse_detection_x');
      expect(p.taskId).toBe('sparse_detection');
      expect(p.headType).toBe('sparse_fusion');
      expect(p.profileName).toBe('gt');
      expect(p.notes[1]).toEqual({ id: 'F-32', level: 'warn', text: 'Memory = top-K.', ref: null });
    });
    it('server profile only fills gaps; manifest stays the source of truth', () => {
      const server = { config_name: 'srv', task_id: 'srv_task', head_type: 'h', capabilities: { cross_attn_weights: true, num_sampling_points: 2 }, notes: [{ id: 'S-1', text: 's' }] };
      const p = P.resolveProfile(m10, { server });
      expect(p.configName).toBe('cfg_a');
      expect(p.taskId).toBe('srv_task');
      expect(p.capabilities.cross_attn_weights).toBe(true);
      expect(p.capabilities.num_sampling_points).toBe(2);
      expect(p.notes.map((n) => n.id)).toEqual(['S-1']);
      expect(P.resolveProfile(m11, { server }).capabilities.num_sampling_points).toBe(4);
    });
    it('warns about non-contiguous groups and missing layouts; no GT fallback sizes', () => {
      const bad = P.resolveProfile({ model: { slot_groups: [{ id: 'a', kind: 'learned', start: 0, count: 10 }, { id: 'b', kind: 'memory', start: 12, count: 4 }] } });
      expect(bad.warnings.length).toBe(1);
      const none = P.resolveProfile({ model: {} });
      expect(none.numSlots).toBe(0);
      expect(none.warnings.length).toBe(1);
      expect(P.resolveProfile({ model: {} }, { numSlots: 50 }).slotGroups[0].count).toBe(50);
      expect(fidx.modelInfo({ model: {} }).embedDim).toBeNull();
    });
    it('modelInfo exposes the profile and a kindOf helper', () => {
      const mi = fidx.modelInfo(m11);
      expect(mi.numSlots).toBe(1184);
      expect(mi.kindOf(900)).toBe('radar');
      expect(mi.kindOf(1000)).toBe('memory');
      expect(mi.caps.memory_size).toBe(256);
      expect(fidx.slotKind(10, mi.profile)).toBe('learned');
      expect(fidx.slotKind(10, 5)).toBe('memory');
    });
  });

  describe('slot helpers (radar group)', () => {
    const p = P.resolveProfile(m11);
    it('slot kinds, memory index / slot, persistence', () => {
      expect(P.slotKind(p, 0)).toBe('learned');
      expect(P.slotKind(p, 896)).toBe('radar');
      expect(P.slotKind(p, 928)).toBe('memory');
      expect(P.slotKind(p, 5000)).toBe('other');
      expect(P.slotKind(p, null)).toBeNull();
      expect(P.slotKind(896, 900)).toBe('memory'); // legacy numLearned
      expect(P.memoryIndex(p, 930)).toBe(2);
      expect(P.memoryIndex(p, 900)).toBe(-1);
      expect(P.memorySlot(p, 3)).toBe(931);
      expect(P.memorySlot(896, 3)).toBe(899);
      expect(P.isPersistentSlot(p, 10)).toBe(true);
      expect(P.isPersistentSlot(p, 900)).toBe(false);
      expect(P.slotKindFromCode(2)).toBe('radar');
      expect(P.slotKindFromCode(3)).toBe('other');
      expect(P.slotLayoutText(p)).toBe('896 learned [0, 896) + 32 radar [896, 928) + 256 memory [928, 1184)');
      expect(P.slotTypeOptions(p).map((o) => o.value)).toEqual(['all', 'learned', 'radar', 'memory']);
    });
    it('followSlot / carrySelection use memory.start (radar slots in between)', () => {
      const f0 = { index: 0, memory_selected_slots: [900, 12, 3], detections: [], gt: [], analysis: { det: [], gt: [] } };
      const f1 = { index: 1, memory_selected_slots: [55, 66], detections: [], gt: [], analysis: { det: [], gt: [] } };
      expect(sel.followSlot(12, f0, f1, p)).toBe(929); // kept at j=1 -> memory.start + 1
      expect(sel.followSlot(900, f0, f1, p)).toBe(928);
      expect(sel.followSlot(901, f0, f1, p)).toBeNull(); // radar slot not kept: per-frame query
      expect(sel.followSlot(400, f0, f1, p)).toBe(400); // learned stays
      expect(sel.followSlot(929, f1, f0, p, -1)).toBe(12); // backward through f0's selection
      expect(sel.carrySelection({ selectedDet: null, selectedQuery: 12, selectedTrack: null, selectedGt: null }, f0, f1, p, 1).selectedQuery).toBe(929);
    });
    it('filters use the slot kind', () => {
      const dets = [{ id: 0, query: 10, cls: 0, score: 0.9, center: [1, 0, 0] }, { id: 1, query: 900, cls: 0, score: 0.9, center: [1, 0, 0] }, { id: 2, query: 1000, cls: 0, score: 0.9, center: [1, 0, 0] }];
      const ana = new Map();
      const f = { ...filters.defaultFilters(), statuses: ['TP', 'FP', 'BELOW'], minScore: 0 };
      expect(filters.filterDetections(dets, ana, { ...f, slotType: 'radar' }, ['car'], p).map((d) => d.id)).toEqual([1]);
      expect(filters.filterDetections(dets, ana, { ...f, slotType: 'memory' }, ['car'], p).map((d) => d.id)).toEqual([2]);
      expect(filters.filterDetections(dets, ana, { ...f, search: 'type:radar' }, ['car'], p).map((d) => d.id)).toEqual([1]);
    });
  });

  describe('rank rules (P sampling points)', () => {
    const L = 2, N = 3, C = 2, M = 3;
    const packed = tensors.packTensors([
      { name: 'q.layer.sample_point', dtype: 'f32', shape: [L, N, 4, 3], data: Array.from({ length: L * N * 4 * 3 }, (_, i) => i) },
      { name: 'q.layer.cam_valid', dtype: 'u8', shape: [L, N, 4, C], data: Array.from({ length: L * N * 4 * C }, (_, i) => (i % 3 === 0 ? 1 : 0)) },
      { name: 'q.layer.cam_uv', dtype: 'f32', shape: [L, N, 4, C, 2], data: Array.from({ length: L * N * 4 * C * 2 }, (_, i) => i) },
      { name: 'q.layer.sensor_norm', dtype: 'f32', shape: [L, N, 4, M], data: Array.from({ length: L * N * 4 * M }, () => 2) },
      { name: 'q.layer.xattn_w', dtype: 'f32', shape: [L, N, 4, M], data: Array.from({ length: L * N * 4 * M }, () => 1 / 12) },
      { name: 'q.layer.score', dtype: 'f32', shape: [L, N], data: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] },
    ]);
    const T = new tensors.TensorBundle(packed.idx, packed.buffer);
    const flat = tensors.packTensors([{ name: 'q.layer.sample_point', dtype: 'f32', shape: [L, N, 3], data: Array.from({ length: L * N * 3 }, (_, i) => i) }]);
    const T1 = new tensors.TensorBundle(flat.idx, flat.buffer);
    it('pointAxis decides by rank', () => {
      expect(P.pointAxis('q.layer.sample_point', [4, 10, 3])).toEqual({ P: 1, hasPointAxis: false });
      expect(P.pointAxis('q.layer.sample_point', [4, 10, 4, 3])).toEqual({ P: 4, hasPointAxis: true });
      expect(P.pointAxis('q.layer.cam_uv', [4, 10, 5, 2])).toEqual({ P: 1, hasPointAxis: false });
      expect(P.pointAxis('q.layer.cam_uv', [4, 10, 2, 5, 2])).toEqual({ P: 2, hasPointAxis: true });
      expect(P.pointAxis('q.layer.cam_valid', [4, 10, 5])).toEqual({ P: 1, hasPointAxis: false });
      expect(P.pointAxis('q.layer.xattn_w', [4, 10, 4, 7])).toEqual({ P: 4, hasPointAxis: true });
      expect(P.pointAxis('q.layer.score', [4, 10])).toEqual({ P: 1, hasPointAxis: false });
    });
    it('perPoint returns one block per point (P > 1) or a single block (1.0)', () => {
      const pts = /** @type {any[]} */ (P.perPoint(T, 'q.layer.sample_point', 1, 2));
      expect(pts.length).toBe(4);
      const base = ((1 * N + 2) * 4) * 3;
      expect(Array.from(pts[0])).toEqual([base, base + 1, base + 2]);
      expect(Array.from(pts[3])).toEqual([base + 9, base + 10, base + 11]);
      const one = /** @type {any[]} */ (P.perPoint(T1, 'q.layer.sample_point', 1, 2));
      expect(one.length).toBe(1);
      expect(Array.from(one[0])).toEqual([15, 16, 17]);
      expect(P.perPoint(T, 'q.layer.nope', 0, 0)).toBeNull();
      expect(P.perPoint(null, 'q.layer.sample_point', 0, 0)).toBeNull();
      expect(/** @type {any[]} */ (P.perPoint(T, 'q.layer.cam_uv', 0, 0))[1].length).toBe(C * 2);
    });
    it('reducePoints: sum / mean / any', () => {
      expect(P.reducePoints([[1, 2], [3, 4]], 'sum')).toEqual([4, 6]);
      expect(P.reducePoints([[1, 2], [3, 4]], 'mean')).toEqual([2, 3]);
      expect(P.reducePoints([[0, 1], [0, 0]], 'any')).toEqual([0, 1]);
      expect(P.reducePoints(null, 'sum')).toBeNull();
      const w = /** @type {number[]} */ (P.reducePoints(P.perPoint(T, 'q.layer.xattn_w', 0, 1), 'sum'));
      expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 1e-6);
      expect(P.samplingPoints(T)).toBe(4);
      expect(P.samplingPoints(T1)).toBe(1);
      expect(P.samplingPoints(null, P.resolveProfile(m11))).toBe(4);
    });
    it('queryFromTensors keeps the 1.0 fields and adds per-point arrays', () => {
      const q = /** @type {any} */ (data.queryFromTensors(T, 1, L));
      expect(q.layers[0].sample_points.length).toBe(4);
      expect(q.layers[0].sample_point.length).toBe(3);
      expect(q.layers[0].cam_valid.length).toBe(C);
      expect(q.layers[0].cam_valid_pp.length).toBe(4);
      expect(q.layers[0].sensor_norm).toEqual([2, 2, 2]);
      expect(q.layers[0].xattn_w[0]).toBeCloseTo(4 / 12, 1e-6);
    });
  });

  describe('capability gating', () => {
    const gt = P.resolveProfile(m11);
    const nonTemporal = P.resolveProfile({ model: { slot_groups: [{ id: 'learned', kind: 'learned', start: 0, count: 600 }], capabilities: { self_attention: false } } });
    it('gating is data: tabs declare needs, tabGate equals the former switch for every tab id and profile', async () => {
      /** The pre-P2.3 switch, kept verbatim as the reference. */
      const legacy = (/** @type {any} */ p, /** @type {string} */ tabId) => {
        const ok = { available: true, reason: null };
        if (!p) return ok;
        switch (tabId) {
          case 'tracking':
            return p.capabilities.temporal_memory ? ok : { available: false, reason: 'This model has no temporal memory (capabilities.temporal_memory is false): there are no tracks, births, evictions or query lineage to show.' };
          case 'attention':
            return p.capabilities.self_attention === false ? { available: false, reason: 'Self-attention was not captured for this model (capabilities.self_attention is false).' } : ok;
          case 'learned-vs-tracked':
            return p.slotGroups.length >= 2 ? ok : { available: false, reason: 'This model has a single slot group, so there is nothing to compare side by side.' };
          default:
            return ok;
        }
      };
      const profiles = [null, gt, nonTemporal, P.resolveProfile(m10)];
      for (const run of ['mock_baseline', 'mock_release_a', 'mock_nontemporal_a']) {
        const mb = new MockBackend({ profile: 'all' });
        mb.latencyMs = 0;
        const man = await mb.handle('GET', `/api/runs/${run}/manifest`, new URLSearchParams(''));
        profiles.push(P.resolveProfile(man));
      }
      for (const p of profiles) for (const id of REG.TAB_IDS) expect(REG.tabGate(p, id)).toEqual(legacy(p, id));
      expect(REG.tabDef('tracking').needs).toEqual(['temporal_memory']);
      expect(REG.tabDef('attention').needs).toEqual(['self_attention']);
      expect(REG.tabDef('learned-vs-tracked').needs).toEqual(['slot_groups']);
    });
    it('gate: unknown token is unavailable with its name in the reason, null profile and empty needs are available, reasons combine', () => {
      const g = P.gate(gt, ['no_such_capability']);
      expect(g.available).toBe(false);
      expect(g.reason).toContain('no_such_capability');
      expect(P.gate(null, ['no_such_capability'])).toEqual({ available: true, reason: null });
      expect(P.gate(gt, [])).toEqual({ available: true, reason: null });
      expect(P.gate(gt, undefined)).toEqual({ available: true, reason: null });
      const both = P.gate(nonTemporal, ['temporal_memory', 'slot_groups']);
      expect(both.reason).toContain('temporal memory');
      expect(both.reason).toContain('single slot group');
      expect(REG.tabGate(gt, 'not_a_tab').available).toBe(true);
      expect(P.capabilityState(P.resolveProfile(m10), 'self_attention')).toBe('unknown');
      expect(P.capabilityState(nonTemporal, 'self_attention')).toBe('missing');
    });
    it('tabGate: tracking needs temporal memory, attention needs captured attention, slot groups need two groups', () => {
      expect(REG.tabGate(gt, 'tracking').available).toBe(true);
      expect(REG.tabGate(nonTemporal, 'tracking').available).toBe(false);
      expect(REG.tabGate(nonTemporal, 'tracking').reason).toContain('temporal');
      expect(REG.tabGate(nonTemporal, 'attention').available).toBe(false);
      expect(REG.tabGate(P.resolveProfile(m10), 'attention').available).toBe(true); // unknown -> show, tab explains if tensors lack it
      expect(REG.tabGate(nonTemporal, 'learned-vs-tracked').available).toBe(false);
      expect(REG.tabGate(gt, 'overview').available).toBe(true);
      expect(REG.tabGate(null, 'tracking').available).toBe(true);
      expect(P.hasLineage(nonTemporal)).toBe(false);
      expect(P.hasLineage(gt)).toBe(true);
    });
    it('tab labels and default group pair follow the slot groups', () => {
      expect(P.tabLabel(P.resolveProfile(m10), 'learned-vs-tracked', 'x')).toBe('Learned vs Memory');
      expect(P.tabLabel(gt, 'learned-vs-tracked', 'x')).toBe('Slot groups');
      expect(P.tabLabel(gt, 'overview', 'Overview')).toBe('Overview');
      const [a, b] = P.defaultGroupPair(gt);
      expect([a && a.id, b && b.id]).toEqual(['learned', 'memory']);
      const [x, y] = lvt.pickGroups(gt, { a: 'radar', b: 'radar' });
      expect([x && x.id, y && y.id]).toEqual(['radar', 'memory']);
      expect(lvt.pickGroups(gt, { a: 'gone' })[0]?.id).toBe('learned');
    });
    it('sensorView: weights only with the capability and the tensor', () => {
      expect(P.sensorView(gt, null)).toBe('weights');
      expect(P.sensorView(gt, { has: () => false, shape: () => null, sub: () => null })).toBe('norms');
      expect(P.sensorView(P.resolveProfile(m10), null)).toBe('norms');
    });
    it('tracks route: plain list or {unavailable}', () => {
      expect(tracking.normalizeTracks([{ track_id: 1 }]).tracks.length).toBe(1);
      const u = tracking.normalizeTracks({ unavailable: true, reason: 'no memory' });
      expect(u.unavailable).toBe(true);
      expect(u.reason).toBe('no memory');
      expect(u.tracks).toEqual([]);
      expect(tracking.normalizeTracks({ tracks: [{ track_id: 2 }] }).tracks.length).toBe(1);
      expect(tracking.normalizeTracks(null).unavailable).toBe(false);
    });
    it('radar scans per sensor: run label, overview text and the compare note', () => {
      const rec = (/** @type {number} */ k) => ({ source: { radar_accumulation: { voxelizer_frames_per_sensor: k, model_default: 6, overridden: k !== 6 } }, model: { config_name: 'c', task_id: 't' } });
      const a3 = P.resolveProfile(rec(3));
      const a6 = P.resolveProfile(rec(6));
      expect(a3.radarAccumulation).toEqual({ k: 3, modelDefault: 6, overridden: true });
      expect(P.resolveProfile({ model: {} }).radarAccumulation).toBeNull();
      expect(P.parseRadarAccumulation({ voxelizer_frames_per_sensor: 'x' })).toBeNull();
      expect(P.parseRadarAccumulation({ voxelizer_frames_per_sensor: 0 })).toBeNull();
      expect(P.radarKLabel({ radar_frames_per_sensor: 3, radar_frames_overridden: true })).toBe(' · radar k=3');
      expect(P.radarKLabel({ radar_frames_per_sensor: 6, radar_frames_overridden: false })).toBe('');
      expect(P.radarKLabel({})).toBe('');
      expect(P.radarKLabel({ radar_point_filter: 'z < -0.3' })).toBe(' · radar filter');
      const fl = P.resolveProfile({ model: { config_name: 'c', task_id: 't' }, source: { radar_accumulation: { voxelizer_frames_per_sensor: 6, model_default: 6 }, radar_point_filter: { spec: 'rcs < -20', rules: [[['rcs', '<', -20, false]]] } } });
      expect(fl.radarFilter).toBe('rcs < -20');
      expect(compare.compareWarning(fl, a6, ['a'], ['a'])).toContain('Radar point filter differs');
      expect(compare.compareWarning(fl, fl, ['a'], ['a'])).toBeNull();
      expect(P.radarKText(a6.radarAccumulation)).toBe('6 (model default)');
      expect(P.radarKText(a3.radarAccumulation)).toBe('3 (overridden; model default 6)');
      expect(P.radarKText(null)).toBeNull();
      expect(compare.compareWarning(a3, a6, ['a'], ['a'])).toContain('k=3');
      expect(compare.compareWarning(a3, a3, ['a'], ['a'])).toBeNull();
      expect(compare.compareWarning(a3, P.resolveProfile({ model: { config_name: 'c', task_id: 't' } }), ['a'], ['a'])).toBeNull();
    });
    it('compare warns across configs and class lists only', () => {
      const other = P.resolveProfile({ model: { config_name: 'release_x', task_id: 'sparse_detection', num_learned_queries: 1 } });
      expect(compare.compareWarning(gt, gt, ['a'], ['a'])).toBeNull();
      expect(compare.compareWarning(gt, other, ['a'], ['a'])).toContain('different configs');
      expect(compare.compareWarning(gt, gt, ['a'], ['b'])).toContain('class lists differ');
      expect(P.sameConfig(gt, P.resolveProfile({ model: {} }))).toBe(true); // unknown is not a conflict
      expect(P.configLabel(gt)).toBe('sparse_detection_x · sparse_detection');
      expect(P.configLabel({ config_name: 'c', task_id: null })).toBe('c');
    });
  });

  describe('model notes', () => {
    it('noteFor maps a view to a note id and returns it only when the manifest has it', () => {
      const gt = P.resolveProfile(m11);
      expect(P.noteFor(gt, 'tracking.eviction')?.id).toBe('F-32');
      expect(P.noteFor(gt, 'sampling.points')?.text).toBe('One sampling point per query.');
      expect(P.noteFor(gt, 'sensor.out_of_view')).toBeNull(); // F-10 not in this manifest
      expect(P.noteFor(P.resolveProfile(m10), 'tracking.eviction')).toBeNull(); // neutral without notes
      expect(P.noteFor(gt, 'unknown.view')).toBeNull();
      expect(P.noteFor(gt, 'custom', { custom: 'F-12' })?.id).toBe('F-12');
      expect(P.noteFor(null, 'tracking.eviction')).toBeNull();
      for (const id of Object.values(P.VIEW_NOTES)) expect(/^[A-Z]+-\d+$/.test(id)).toBe(true);
    });
  });

  describe('mock profiles', () => {
    const m = new MockBackend({ profile: 'all' });
    m.latencyMs = 0;
    const get = (/** @type {string} */ path, /** @type {string} */ q = '') => m.handle('GET', path, new URLSearchParams(q));
    it('?profile selects runs; default is gt', () => {
      expect(mockRunsFor(null).map((r) => r.run_id)).toEqual(['mock_baseline', 'mock_variant_prio']);
      expect(mockRunsFor('release').every((r) => r.model === 'release')).toBe(true);
      expect(mockRunsFor('bogus').map((r) => r.model)).toEqual(['gt', 'gt']);
      expect(mockRunsFor('all').length).toBeGreaterThan(4);
    });
    it('runs entries carry config_name / task_id / head_type', async () => {
      const runs = await get('/api/runs');
      const rel = runs.find((/** @type {any} */ r) => r.run_id === 'mock_release_a');
      expect(rel.config_name).toBe('release_temporal_1v5r');
      expect(rel.task_id).toBe('sparse_detection');
      expect(rel.head_type).toBe('sparse_fusion');
    });
    it('release: radar slots, P = 4, xattn_w, aux_detections', async () => {
      const man = await get('/api/runs/mock_release_a/manifest');
      expect(man.schema_version).toBe('1.1.0');
      const p = P.resolveProfile(man);
      expect(p.slotGroups.map((g) => g.kind)).toEqual(['learned', 'radar', 'memory']);
      expect(p.capabilities.num_sampling_points).toBe(4);
      const idx = await get('/api/runs/mock_release_a/frames/seq_0001/2/tensors');
      const blob = await get('/api/runs/mock_release_a/frames/seq_0001/2/blob');
      const T = new tensors.TensorBundle(idx, blob);
      expect(T.validate()).toEqual([]);
      expect(T.shape('q.layer.sample_point')).toEqual([3, p.numSlots, 4, 3]);
      expect(T.shape('q.layer.xattn_w')?.length).toBe(4);
      expect(T.at('q.slot_type', p.slotGroups[1].start)).toBe(2);
      const w = /** @type {number[]} */ (P.reducePoints(P.perPoint(T, 'q.layer.xattn_w', 0, 5), 'sum'));
      expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 1e-4);
      const f = await get('/api/runs/mock_release_a/frames/seq_0001/2');
      expect(Array.isArray(f.aux_detections)).toBe(true);
      expect(f.aux_detections.length).toBeGreaterThan(0);
      expect(f.memory_selected_slots.length).toBe(p.capabilities.memory_size);
      const q = await get(`/api/runs/mock_release_a/queries/seq_0001/2/${p.memoryStart}`);
      expect(q.layers[0].sample_point.length).toBe(4);
      expect(q.layers[0].xattn_w.length).toBe(4);
      expect(q.lineage.back[0].slot).toBe((await get('/api/runs/mock_release_a/frames/seq_0001/1')).memory_selected_slots[0]);
      const prof = await get('/api/runs/mock_release_a/profile');
      expect(prof.capabilities.cross_attn_weights).toBe(true);
    });
    it('nontemporal: no memory, no attention, tracks unavailable', async () => {
      const man = await get('/api/runs/mock_nontemporal_a/manifest');
      const p = P.resolveProfile(man);
      expect(p.capabilities.temporal_memory).toBe(false);
      expect(REG.tabGate(p, 'tracking').available).toBe(false);
      const idx = await get('/api/runs/mock_nontemporal_a/frames/seq_0002/1/tensors');
      expect('q.layer.attn_topk_idx' in idx.tensors).toBe(false);
      const tr = tracking.normalizeTracks(await get('/api/runs/mock_nontemporal_a/tracks/seq_0002'));
      expect(tr.unavailable).toBe(true);
      const f = await get('/api/runs/mock_nontemporal_a/frames/seq_0002/1');
      expect(f.memory_selected_slots).toEqual([]);
      expect(f.detections.every((/** @type {any} */ d) => d.track_id === -1)).toBe(true);
    });
    it('legacy: schema 1.0 manifest, /profile 404, defaults reproduce the GT layout', async () => {
      const man = await get('/api/runs/mock_legacy_v10/manifest');
      expect(man.schema_version).toBe('1.0.0');
      expect(man.model.slot_groups).toBe(undefined);
      const p = P.resolveProfile(man);
      expect(p.numSlots).toBe(1152);
      expect(p.memoryStart).toBe(896);
      let st = 0;
      try { await get('/api/runs/mock_legacy_v10/profile'); } catch (e) { st = /** @type {any} */ (e).status; }
      expect(st).toBe(404);
    });
    it('compare works across configs (detections only)', async () => {
      const c = await get('/api/compare/mock_baseline/mock_release_a/frames/seq_0001/3', 'score_thr=0.3&dist_thr=2');
      expect(Array.isArray(c.pairs)).toBe(true);
      expect(c.pairs.length + c.only_a.length).toBeGreaterThan(0);
    });
  });

  describe('metric FOV sectors (1v5r, schema 1.5)', () => {
    const man = { schema_version: '1.5.0', model: { slot_groups: [{ id: 'radar', kind: 'radar', start: 0, count: 32 }, { id: 'learned', kind: 'learned', start: 32, count: 256 }, { id: 'memory', kind: 'memory', start: 288, count: 192 }],
      fov_metric_ranges_deg: { fc1: [-55.8, 55.8], 'radar-only': [55.8, -55.8], bad: [0, 400], full: [-180, 180] }, label_stream: 'LABEL_DYO', radar_detection_range: [[-96, 192], [-48, 48]] } };
    it('resolveProfile reads the sectors, the label stream and the radar range; invalid sectors are dropped', () => {
      const p = P.resolveProfile(man);
      expect(p.fovSectors.map((/** @type {any} */ s) => s.name)).toEqual(['fc1', 'radar-only']);
      expect(p.fovSectors[1].radarOnly).toBe(true);
      expect(p.labelStream).toBe('LABEL_DYO');
      expect(p.radarDetectionRange).toEqual([[-96, 192], [-48, 48]]);
      expect(p.radarProposals).toBe(null);                                                  // none captured
      const q = P.resolveProfile({ ...man, model: { ...man.model, radar_proposals: { num_queries: 32, score_threshold: 0.01, heatmap_hw: [144, 48] } } });
      expect(q.radarProposals).toEqual({ numQueries: 32, scoreThreshold: 0.01, heatmapHw: [144, 48] });
    });
    it('a sector sweeps counter-clockwise from..to: radar-only is the rear arc through 180 degrees', () => {
      const s = P.resolveProfile(man).fovSectors;
      expect(P.fovSectorOf(s, 0)).toBe('fc1');
      expect(P.fovSectorOf(s, 55.8)).toBe('fc1');
      expect(P.fovSectorOf(s, 90)).toBe('radar-only');
      expect(P.fovSectorOf(s, 180)).toBe('radar-only');
      expect(P.fovSectorOf(s, -120)).toBe('radar-only');
      expect(P.fovSectorOf([s[0]], 120)).toBe('outside');
    });
    it('a GT (lidar) manifest has no sectors and the old behaviour', () => {
      const p = P.resolveProfile(m11);
      expect(p.fovSectors).toEqual([]);
      expect(p.labelStream).toBe(null);
      expect(p.radarDetectionRange).toBe(null);
    });
  });
}
