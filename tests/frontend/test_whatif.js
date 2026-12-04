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

  describe('whatif.keeper', () => {
    const mem = () => { const m = new Map(); return { getItem: (/** @type {string} */ k) => (m.has(k) ? m.get(k) : null), setItem: (/** @type {string} */ k, /** @type {string} */ v) => m.set(k, v), removeItem: (/** @type {string} */ k) => m.delete(k) }; };
    it('keeps an open running while the tab is away and hands it back', async () => {
      const closed = [];
      const k = new W.SessionKeeper((/** @type {string} */ sid) => { closed.push(sid); return Promise.resolve(); }, mem());
      /** @type {(v: any) => void} */ let finish = () => {};
      const p = k.start('A', () => new Promise((res) => { finish = res; }));
      expect(k.pending('A')).toBe(p);
      expect(k.pending('B')).toBe(null);
      finish({ session: { id: 's1' }, result: { n: 1 } });
      await p;
      const st = k.take('A');
      expect(st.session.id).toBe('s1');
      expect(st.result.n).toBe(1);
      expect(k.take('A')).toBe(null);
      expect(k.recalled()).toEqual({ key: 'A', sid: 's1' });
      expect(closed.length).toBe(0);
    });
    it('keeps the shown state on leave and closes it when another window is opened', async () => {
      const closed = [];
      const k = new W.SessionKeeper((/** @type {string} */ sid) => { closed.push(sid); return Promise.resolve(); }, mem());
      k.keep('A', { session: { id: 's1' }, result: {}, history: [{ id: 'h1' }], sweep: null, compareSel: [] });
      expect(k.take('A').history.length).toBe(1);
      k.keep('A', { session: { id: 's1' }, result: {}, history: [], sweep: null, compareSel: [] });
      await k.start('B', async () => ({ session: { id: 's2' }, result: {} }));
      expect(closed).toEqual(['s1']);
      expect(k.recalled()).toEqual({ key: 'B', sid: 's2' });
    });
    it('closes an open that finishes after its window was replaced', async () => {
      const closed = [];
      const k = new W.SessionKeeper((/** @type {string} */ sid) => { closed.push(sid); return Promise.resolve(); }, null);
      /** @type {(v: any) => void} */ let finish = () => {};
      const p = k.start('A', () => new Promise((res) => { finish = res; }));
      const q = k.start('B', async () => ({ session: { id: 's2' }, result: {} }));
      await q;
      finish({ session: { id: 's1' }, result: {} });
      await p;
      expect(closed).toEqual(['s1']);
      expect(k.take('B').session.id).toBe('s2');
      expect(k.recalled()).toBe(null);
    });
  });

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
      expect(W.fewerQueries('learned', 128)).toEqual({ op: 'disable_slots', group: 'learned', keep: 128 });
      expect(W.describe(W.fewerQueries('learned', 128))).toBe('fewer queries: learned keeps 128');
      expect(W.describe({ op: 'disable_slots', slots: [4, 9] })).toBe('disable slots 4,9');
      expect(W.portablePending([W.fewerQueries('learned', 2)]).length).toBe(1);   // carries over to other frames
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
      expect(W.bevPlan(null)).toEqual({ boxes: [], arrows: [], markers: [], refShifts: [] });
      const ms = { memory_shift: { n: 2, slots: [{ slot: 8, ref_base: [1, 2, 0], ref_new: [3, 2, 0], shift_m: 2 }, { slot: 9, ref_base: [0, 0, 0], ref_new: [0, 0.01, 0], shift_m: 0.01 }] } };
      expect(W.bevPlan(ms).refShifts).toEqual([{ from: [1, 2, 0], to: [3, 2, 0], slot: 8, shift: 2 }]);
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

  describe('whatif.ego', () => {
    it('builds ego_motion / dt_override (relative to the recording, no poses typed in)', () => {
      expect(W.egoMotion('no_compensation')).toEqual({ op: 'ego_motion', mode: 'no_compensation' });
      expect(W.egoMotion('scale', { k: 9 })).toEqual({ op: 'ego_motion', mode: 'scale', k: 4 });
      expect(W.egoMotion('zero_yaw', { scope: 'all' })).toEqual({ op: 'ego_motion', mode: 'zero_yaw', scope: 'all' });
      expect(W.egoMotion('delta', { translation: [0.1234, 0, 0], yaw_deg: 1.5 })).toEqual({ op: 'ego_motion', mode: 'delta', translation: [0.123, 0, 0], yaw_deg: 1.5 });
      expect(W.egoPerturb([1, 0, 0], 2)).toEqual({ op: 'ego_motion', mode: 'delta', translation: [1, 0, 0], yaw_deg: 2 });
      expect(W.dtOverride({ hz: 15 })).toEqual({ op: 'dt_override', hz: 15 });
      expect(W.dtOverride({ dt_s: 0.5, scope: 'all' })).toEqual({ op: 'dt_override', dt_s: 0.5, scope: 'all' });
      expect(W.describe(W.egoMotion('scale', { k: 0.5 }))).toBe('ego motion ×0.5');
      expect(W.describe(W.dtOverride({ hz: 15 }))).toBe('Δt = 1/15 s (15 Hz)');
      expect(W.describe(W.dtOverride({ hz: 2, scope: 'all' }))).toBe('Δt = 1/2 s (2.0 Hz) (all frames)');
      expect(W.describe({ op: 'ego_perturb', translation: [1, 0, 0], yaw_deg: 2 })).toBe('ego motion +(1, 0) m, yaw 2°');
    });
    it('presets: none is the default; one ego change and one Δt at a time; as_recorded clears', () => {
      expect(W.EGO_PRESETS.map((p) => p.label)).toEqual(['No ego compensation', 'Ego motion ×0.5', 'Ego motion ×2', 'Drop yaw', 'Δt = 1/15 s', 'Δt = 1/2 s']);
      expect(W.EGO_PRESETS[4].make()).toEqual({ op: 'dt_override', hz: 15 });
      expect(W.EGO_PRESETS[0].make('all')).toEqual({ op: 'ego_motion', mode: 'no_compensation', scope: 'all' });
      let p = W.addPending([], W.EGO_PRESETS[0].make());
      p = W.addPending(p, W.EGO_PRESETS[1].make());
      p = W.addPending(p, W.EGO_PRESETS[4].make());
      p = W.addPending(p, { op: 'ego_perturb', translation: [1, 0, 0], yaw_deg: 0 });
      expect(p.map((x) => x.op)).toEqual(['dt_override', 'ego_perturb']);
      p = W.addPending(p, W.egoMotion('as_recorded'));
      expect(p.map((x) => x.op)).toEqual(['dt_override']);
      expect(W.portablePending([W.egoMotion('zero_yaw'), W.dtOverride({ hz: 2 })]).length).toBe(2);
    });
    it('availability: temporal model, recorded motion', () => {
      const s = { model, unsupported: {}, ego: { has_motion: true } };
      expect(W.egoAvailability(s)).toEqual({ ok: true, reason: null, relativeOk: true, relativeReason: null });
      const none = W.egoAvailability({ ...s, ego: { has_motion: false } });
      expect(none.ok).toBe(true);
      expect(none.relativeOk).toBe(false);
      expect(none.relativeReason).toContain('no recorded ego motion');
      const nt = W.egoAvailability({ model: { temporal: false, memory_size: 0 }, unsupported: {} });
      expect(nt.ok).toBe(false);
      expect(nt.reason).toContain('temporal memory');
      expect(W.egoAvailability({ ...s, unsupported: { ego_motion: 'nope' } }).reason).toBe('nope');
      expect(W.egoAvailability(null).ok).toBe(false);
    });
    it('readout rows and the ego strip', () => {
      const ro = { ego_dx: 1.1, ego_dy: 0.001, ego_dyaw_deg: 0.07, dx: -1.1, dy: 0, dyaw_deg: -0.07, dt_s: 0.1, hz: 10, speed_mps: 11.06, yaw_rate_dps: 0.69, source: 'ego_pose: inv(T_curr)·T_prev', rates_source: 'frame.ego_motion (synthetic)', identity: false, first: false };
      const rows = W.egoReadoutRows(ro);
      expect(rows.map((r) => r[0])).toEqual(['ego moved (prev → curr)', 'curr←prev (model input)', 'Δt', 'speed / yaw rate', 'source']);
      expect(rows[0][1]).toBe('+1.10 m fwd, +0.00 m left, yaw +0.07°');
      expect(rows[2][1]).toBe('0.100 s (10.0 Hz)');
      expect(rows[3][1]).toContain('11.06 m/s (40 km/h)');
      expect(W.egoReadoutRows({ first: true, source: 'x' })[0][1]).toContain('first frame');
      expect(W.egoReadoutRows(null)).toEqual([]);
      const strip = [{ index: 0, first: true, dt_s: null, speed_mps: 10, yaw_rate_dps: 0 },
        { index: 1, dt_s: 0.1, speed_mps: 10, yaw_rate_dps: 1 }, { index: 2, dt_s: 0.1, speed_mps: 11, yaw_rate_dps: -12 },
        { index: 3, dt_s: 0.4, speed_mps: 12, yaw_rate_dps: 3 }];
      const st = W.egoStrip(strip, 2, 2);
      expect(st.labels).toEqual(['1', '2', '3']);
      expect(st.speed).toEqual([10, 11, 12]);
      expect(st.focusIdx).toBe(1);
      expect(st.fastest).toEqual([{ index: 2, yaw_rate_dps: -12 }, { index: 3, yaw_rate_dps: 3 }]);
      expect(st.gaps).toEqual([3]);
      expect(W.egoStrip(null).n).toBe(0);
      expect(W.memoryShiftRows({ slots: [{ slot: 8, ref_base: [1, 2, 0], ref_new: [3, 2, 0], shift_m: 2, score_base: 0.4 }] })).toEqual([{ slot: 8, from: [1, 2, 0], to: [3, 2, 0], shift: 2, score: 0.4 }]);
      expect(W.memoryShiftRows(null)).toEqual([]);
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
      expect(s.ego.focus.first).toBe(true);  // frame 0: no previous frame
      const e = await api.intervene(s.id, { interventions: [{ op: 'ego_motion', mode: 'as_recorded' }] });
      expect(e.diff.n.vanished + e.diff.n.appeared + e.diff.n.score_changed).toBe(0);
      expect(e.ego.recorded.first).toBe(true);
      const ex = await api.exportSession(s.id);
      expect(ex.history.length).toBe(2);
      await api.close(s.id);
    });
  });
}
