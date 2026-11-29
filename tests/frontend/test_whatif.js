// @ts-check
/** What-if tab (W19): pure logic (whatif_logic.js), the API client URLs/bodies, and one live round trip against the
 * backend's synthetic engine when the page is served by the backend. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const W = await import(base + 'js/tabs/ext/whatif_logic.js');
  const { LiveApi } = await import(base + 'js/tabs/ext/whatif_api.js');

  const model = { feature_maps: [{ id: 'cam_a', group: 'camera' }, { id: 'lidar_s4', group: 'lidar' }, { id: 'radar', group: 'radar' }],
    temporal: true, memory_size: 4, self_attention: true };

  describe('whatif.targets', () => {
    it('lists existing sensor groups first, then maps', () => {
      expect(W.sensorTargets(model).map((t) => t.value)).toEqual(['camera_all', 'lidar', 'radar', 'cam_a', 'lidar_s4']);
      expect(W.sensorTargets({ feature_maps: [{ id: 'l', group: 'lidar' }] }).map((t) => t.value)).toEqual(['lidar', 'l']);
      expect(W.sensorTargets(null)).toEqual([]);
    });
    it('sweep: baseline + one drop per group for the slot', () => {
      const v = W.sweepVariants(model, 7);
      expect(v.map((x) => x.label)).toEqual(['baseline', 'drop all cameras', 'drop lidar', 'drop radar']);
      expect(v[2].interventions).toEqual([{ op: 'drop_input', target: 'lidar', slots: [7] }]);
      expect(W.sweepVariants(model, 7, { maps: true }).length).toBe(6);
    });
    it('maps a selected detection to its slot', () => {
      const fr = { detections: [{ id: 3, query: 44 }, { id: 4, query: 9 }] };
      expect(W.slotOfDet(fr, 4)).toBe(9);
      expect(W.slotOfDet(fr, 99)).toBe(null);
      expect(W.slotOfDet(fr, null)).toBe(null);
    });
  });

  describe('whatif.builders', () => {
    it('build protocol objects', () => {
      expect(W.scaleInput('radar', [5])).toEqual({ op: 'drop_input', target: 'radar', slots: [5] });
      expect(W.scaleInput('lidar', [], 0.5)).toEqual({ op: 'scale_input', target: 'lidar', scale: 0.5, slots: null });
      expect(W.moveRef(3, [1.234, -2.345, 0.8])).toEqual({ op: 'move_ref', slot: 3, xyz: [1.23, -2.35, 0.8] });
      expect(W.injectQuery([10, 2, 0.8])).toEqual({ op: 'inject_query', xyz: [10, 2, 0.8], cls: null });
      expect(W.scoreThreshold(1.7)).toEqual({ op: 'score_threshold', value: 1 });
      expect(W.topK(0.2)).toEqual({ op: 'top_k', value: 1 });
      expect(W.memoryOp({ size: 128.4, boost: false })).toEqual({ op: 'memory', size: 128, boost: false });
      expect(W.memoryOp({ boost: true })).toEqual({ op: 'memory', boost: true });
      expect(W.stride(2)).toEqual({ op: 'stride', value: 2 });
      expect(W.blockAttention([[1, 2]])).toEqual({ op: 'block_attention', pairs: [[1, 2]], symmetric: true });
    });
    it('pending list: single-instance ops and same-slot moves replace', () => {
      let p = W.addPending([], W.scoreThreshold(0.4));
      p = W.addPending(p, W.scoreThreshold(0.5));
      p = W.addPending(p, W.scaleInput('radar', null));
      p = W.addPending(p, W.scaleInput('lidar', null));
      p = W.addPending(p, W.moveRef(3, [1, 1, 0]));
      p = W.addPending(p, W.moveRef(3, [2, 2, 0]));
      expect(p.map((x) => x.op)).toEqual(['score_threshold', 'drop_input', 'drop_input', 'move_ref']);
      expect(p[0].value).toBe(0.5);
      expect(p[3].xyz).toEqual([2, 2, 0]);
    });
    it('keeps only frame-independent pending interventions across sessions', () => {
      const p = [W.scoreThreshold(0.4), W.scaleInput('radar', null), W.scaleInput('radar', [3]), W.injectQuery([1, 2, 0]), W.moveRef(1, [0, 0, 0]), W.clearMemory()];
      expect(W.portablePending(p).map((x) => x.op)).toEqual(['score_threshold', 'drop_input', 'clear_memory']);
    });
    it('describes interventions', () => {
      expect(W.describe(W.scaleInput('radar', [5]))).toBe('drop radar (slot 5)');
      expect(W.describe(W.clearMemory())).toBe('clear memory');
      expect(W.describe(W.memoryOp({ size: 8, boost: false }))).toBe('memory size 8 boost off');
      expect(W.describe(W.blockAttention([[1, 2]], false))).toBe('block attention 1→2');
    });
    it('session range from the pre-roll', () => {
      expect(W.sessionRange([0, 1, 2, 3, 4], 3, 0)).toEqual({ frame: 3 });
      expect(W.sessionRange([0, 1, 2, 3, 4], 3, 2)).toEqual({ frames: [1, 3], focus: 3 });
      expect(W.sessionRange([0, 1, 2, 3, 4], 1, 5)).toEqual({ frames: [0, 1], focus: 1 });
      expect(W.sessionRange([0, 1, 2], 0, 3)).toEqual({ frame: 0 });
      expect(W.sessionRange([0, 1, 2], 9, 3)).toEqual({ frame: 9 });
    });
  });

  const det = (/** @type {number} */ slot, /** @type {number} */ score, /** @type {string} */ status, /** @type {number[]} */ c) => ({ slot, score, status, cls: 0, center: c, size: [4, 2, 1.5], yaw: 0, det_id: slot + 100, gt_id: status === 'TP' ? 1 : null, kind: 'learned' });
  const result = {
    baseline: { detections: [det(1, 0.9, 'TP', [10, 0, 0]), det(2, 0.5, 'FP', [20, 0, 0]), det(3, 0.6, 'TP', [30, 0, 0])] },
    detections: [det(1, 0.9, 'TP', [10, 0, 0]), det(3, 0.62, 'TP', [31, 0, 0]), det(4, 0.7, 'TP', [40, 0, 0])],
    records: [{ op: 'inject_query', slot: 4, xyz: [40, 0, 0.8] }],
    diff: {
      appeared: [{ slot: 4, cls: 0, score_base: null, score_new: 0.7, delta: 0.7, shift_m: null, status_base: null, status_new: 'TP', gt_base: null, gt_new: 2 }],
      vanished: [{ slot: 2, cls: 0, score_base: 0.5, score_new: null, delta: -0.5, shift_m: null, status_base: 'FP', status_new: null, gt_base: null, gt_new: null }],
      moved: [{ slot: 3, cls: 0, score_base: 0.6, score_new: 0.62, delta: 0.02, shift_m: 1.0, status_base: 'TP', status_new: 'TP', gt_base: 1, gt_new: 1 }],
      score_changed: [{ slot: 3, cls: 0, score_base: 0.6, score_new: 0.62, delta: 0.02, shift_m: 1.0, status_base: 'TP', status_new: 'TP', gt_base: 1, gt_new: 1 }],
      matching_changed: [{ slot: 4, cls: 0, score_base: null, score_new: 0.7, delta: 0.7, shift_m: null, status_base: null, status_new: 'TP', gt_base: null, gt_new: 2 }],
      counts: { tp: { base: 2, new: 3, delta: 1 }, fp: { base: 1, new: 0, delta: -1 }, fn: { base: 1, new: 0, delta: -1 } },
      n: { appeared: 1, vanished: 1, moved: 1, score_changed: 1, matching_changed: 1 },
    },
  };

  describe('whatif.diff', () => {
    it('one row per slot, ordered by category', () => {
      const rows = W.diffRows(result.diff);
      expect(rows.map((r) => [r.kind, r.slot])).toEqual([['appeared', 4], ['vanished', 2], ['moved', 3]]);
      expect(rows[0].kinds).toEqual(['appeared', 'matching_changed']);
      expect(rows[2].kinds).toEqual(['moved', 'score_changed']);
      expect(W.diffRows(null)).toEqual([]);
    });
    it('summarises counts', () => {
      const s = W.diffSummary(result.diff);
      expect(s).toContain('TP 2→3 (+1)');
      expect(s).toContain('FP 1→0 (-1)');
      expect(s).toContain('1 appeared, 1 vanished, 1 moved');
    });
  });

  describe('whatif.bev', () => {
    it('plans baseline / intervened boxes, arrows and markers', () => {
      const p = W.bevPlan(result, { selectedSlot: 3, gt: [{ id: 1, center: [10, 0, 0], size: [4, 2, 1], yaw: 0 }] });
      const roles = p.boxes.map((b) => `${b.role}:${b.slot ?? b.id}`);
      expect(roles).toEqual(['gt:1', 'base:1', 'vanished:2', 'base:3', 'new:1', 'new:3', 'appeared:4']);
      expect(p.boxes.find((b) => b.role === 'new' && b.slot === 3).selected).toBe(true);
      expect(p.arrows.length).toBe(1);
      expect(p.arrows[0].slot).toBe(3);
      expect(p.markers).toEqual([{ kind: 'inject_query', x: 40, y: 0, slot: 4 }]);
      expect(W.bevPlan(result, { showBaseline: false }).boxes.length).toBe(3);
      expect(W.bevPlan(null)).toEqual({ boxes: [], arrows: [], markers: [] });
    });
    it('per-layer series and history compare selection', () => {
      const s = W.layerSeries({ base: [{ score: 0.1 }, { score: 0.5 }], new: [{ score: 0.1 }, { score: 0.05 }] });
      expect(s).toEqual({ labels: ['L0', 'L1'], base: [0.1, 0.5], now: [0.1, 0.05] });
      expect(W.layerSeries(null)).toBe(null);
      let sel = W.toggleCompare([], 'h1');
      sel = W.toggleCompare(sel, 'h2');
      sel = W.toggleCompare(sel, 'h3');
      expect(sel).toEqual(['h2', 'h3']);
      expect(W.toggleCompare(sel, 'h2')).toEqual(['h3']);
    });
    it('sweep rows and export name', () => {
      const rows = W.sweepRows({ rows: [{ label: 'baseline', slot: { score_base: 0.5, score_new: 0.5, status_new: 'FP', status_base: 'FP' } },
        { label: 'drop radar', slot: { score_base: 0.5, score_new: 0.01, status_new: null, status_base: 'FP' } }] });
      expect(rows[1].delta).toBe(-0.49);
      expect(rows[1].statusBase).toBe('FP');
      expect(W.exportName({ run: 'a b', seq: 's/1', focus: 3, id: 'sX' })).toBe('whatif_a_b_s_1_3_sX.json');
      expect(W.isTemporal({ model })).toBe(true);
      expect(W.isTemporal({ model: { temporal: false, memory_size: 0 } })).toBe(false);
    });
  });

  describe('whatif.api', () => {
    it('builds URLs, methods and JSON bodies', async () => {
      /** @type {any[]} */ const calls = [];
      const fake = async (/** @type {string} */ url, /** @type {any} */ init) => { calls.push([url, init.method, init.body ? JSON.parse(init.body) : null]); return { ok: true, status: 200, text: async () => '{"ok":1}' }; };
      const api = new LiveApi('http://x/', /** @type {any} */ (fake));
      await api.open({ run: 'r', seq: 's', frame: 1 });
      await api.intervene('s1', { interventions: [{ op: 'clear_memory' }] });
      await api.compare('s1', 'h1', 'h2');
      await api.baseline('s1', { watch: [3] });
      expect(calls[0]).toEqual(['http://x/api/x/live/sessions', 'POST', { run: 'r', seq: 's', frame: 1 }]);
      expect(calls[1]).toEqual(['http://x/api/x/live/sessions/s1/intervene', 'POST', { interventions: [{ op: 'clear_memory' }] }]);
      expect(calls[2]).toEqual(['http://x/api/x/live/sessions/s1/compare?a=h1&b=h2', 'GET', null]);
      expect(calls[3]).toEqual(['http://x/api/x/live/sessions/s1/baseline', 'POST', { watch: [3] }]);
    });
    it('turns error envelopes into ApiError with code and details', async () => {
      const fake = async () => ({ ok: false, status: 422, statusText: 'x', text: async () => JSON.stringify({ error: { code: 'unsupported_intervention', message: 'nope', details: { op: 'clear_memory', reason: 'no memory' } } }) });
      const api = new LiveApi('', /** @type {any} */ (fake));
      let err = null;
      try { await api.intervene('s', { interventions: [] }); } catch (e) { err = /** @type {any} */ (e); }
      expect(err && err.code).toBe('unsupported_intervention');
      expect(err && err.details.reason).toBe('no memory');
      expect(err && err.status).toBe(422);
    });
    it('round-trips an intervention on the synthetic engine (backend)', async () => {
      const api = new LiveApi('');
      let runs;
      try { runs = await (await fetch('/api/runs')).json(); } catch { return; } // page not served by the backend
      const keys = (runs.runs || runs || []).map((/** @type {any} */ r) => r.run_id || r.id).filter(Boolean);
      if (!keys.includes('synthetic_explain')) return;
      const s = await api.open({ run: 'synthetic_explain', seq: 'seq_0001', frame: 0 });
      expect(s.engine).toBe('synthetic');
      const r = await api.intervene(s.id, { interventions: [{ op: 'drop_input', target: 'radar' }], watch: [31] });
      expect(r.api_version).toBe(W.API_VERSION);
      expect(r.slots['31'].new[3].score).toBeLessThan(0.05);
      const ex = await api.exportSession(s.id);
      expect(ex.history.length).toBe(1);
      await api.close(s.id);
    });
  });
}
