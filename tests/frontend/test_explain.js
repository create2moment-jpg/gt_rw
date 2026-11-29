// @ts-check
/** FP backtrace + Sparse Internals: pure logic (explain_logic.js, internals_logic.js) and the API client URLs. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const X = await import(base + 'js/tabs/ext/explain_logic.js');
  const I = await import(base + 'js/tabs/ext/internals_logic.js');
  const { ExplainApi, qs } = await import(base + 'js/tabs/ext/explain_api.js');

  const frame = {
    detections: [
      { id: 0, query: 10, score: 0.9, cls: 0 }, { id: 1, query: 11, score: 0.7, cls: 0 },
      { id: 2, query: 12, score: 0.5, cls: 1 }, { id: 3, query: 13, score: 0.2, cls: 1 },
    ],
    analysis: { det: [{ id: 0, status: 'TP' }, { id: 1, status: 'FP' }, { id: 2, status: 'FP' }, { id: 3, status: 'BELOW' }] },
  };

  describe('explain.pick', () => {
    it('lists FPs by score and picks the highest-score FP by default', () => {
      expect(X.fpList(frame, 0.3).map((d) => d.id)).toEqual([1, 2]);
      expect(X.pickDetection(frame, null, 0.3)).toBe(1);
      expect(X.pickDetection(frame, 2, 0.3)).toBe(2);
      expect(X.pickDetection(frame, 99, 0.3)).toBe(1);
    });
    it('falls back to detections above threshold without GT, and to the top detection', () => {
      expect(X.fpList(frame, 0.3, false).map((d) => d.id)).toEqual([0, 1, 2]);
      const noFp = { detections: frame.detections, analysis: { det: frame.detections.map((d) => ({ id: d.id, status: 'TP' })) } };
      expect(X.pickDetection(noFp, null, 0.3)).toBe(0);
      expect(X.pickDetection({ detections: [] }, null, 0.3)).toBe(null);
    });
    it('steps through FPs', () => {
      const fps = X.fpList(frame, 0.3);
      expect(X.stepFp(fps, 1, 1)).toBe(2);
      expect(X.stepFp(fps, 2, 1)).toBe(2);
      expect(X.stepFp(fps, 2, -1)).toBe(1);
      expect(X.stepFp(fps, 77, 1)).toBe(1);
      expect(X.stepFp([], 1, 1)).toBe(null);
    });
  });

  describe('explain.kinds', () => {
    it('maps kinds to classes and counts them', () => {
      expect(X.kindClass('measured')).toBe('xp-measured');
      expect(X.kindClass('bogus')).toBe('xp-missing');
      expect(X.kindCounts([{ kind: 'measured' }, { kind: 'missing' }, { kind: 'measured' }])).toEqual({ measured: 2, hypothesis: 0, missing: 1 });
    });
    it('formats needs and deep links', () => {
      expect(X.needsText([{ flag: 'explain_attrib', provides: 'ablations', how: 'capture' }])).toBe('explain_attrib: ablations (capture)');
      expect(X.needsText([])).toBe('');
      expect(X.deepLinkPatch({ tab: 'microscope', state: { selectedQuery: 5, layer: 2 } })).toEqual({ selectedQuery: 5, layer: 2, selectedDet: null, selectedTrack: null, selectedGt: null });
      expect(X.deepLinkPatch({ tab: 'tracking', state: { selectedTrack: null } })).toEqual({});
    });
  });

  describe('explain.waterfall', () => {
    const saw = {
      maps: ['cam', 'lid', 'rad'], map_groups: ['camera', 'lidar', 'radar'],
      contrib: { contrib: [[0.5, 0.3, -0.1], [0.2, 0.2, 0.0]], xattn_delta: [2, 1] },
      ablation: { available: false },
    };
    it('uses contrib x xattn_delta and keeps a running total', () => {
      const w = X.waterfallSteps(saw);
      expect(w.kind).toBe('measured');
      expect(w.layers.length).toBe(2);
      expect(w.layers[0].steps.map((s) => s.value)).toEqual([1, 0.6, -0.2]);
      expect(w.layers[0].steps[2].start).toBeCloseTo(1.6, 1e-6);
      expect(w.layers[1].steps[0].start).toBeCloseTo(1.4, 1e-6);
      const tot = X.groupTotals(w);
      expect(tot.camera).toBeCloseTo(1.2, 1e-6);
      expect(tot.radar).toBeCloseTo(-0.2, 1e-6);
    });
    it('prefers gradient x input and falls back to norms as a hypothesis', () => {
      const g = X.waterfallSteps({ ...saw, ablation: { available: true, grad_contrib: [[1, 2, 3]] } });
      expect(g.unit).toBe('logit');
      expect(g.layers[0].total).toBe(6);
      const n = X.waterfallSteps({ maps: ['a'], map_groups: ['camera'], contrib: { sensor_norm: [[4]] }, ablation: {} });
      expect(n.kind).toBe('hypothesis');
      expect(X.waterfallSteps({ maps: [], contrib: {}, ablation: {} })).toBe(null);
    });
  });

  describe('explain.ablations_factors_margin', () => {
    it('sorts ablations by score drop and skips not-applicable rows', () => {
      const rows = X.ablationRows({ available: true, ablations: [
        { name: 'drop:radar', score: 0.05, delta: -0.45 }, { name: 'no_self_attn', score: 0.52, delta: 0.02 },
        { name: 'drop:cam_a', score: 0.4, delta: -0.1 }, { name: 'no_prev_query', score: null, delta: null }] });
      expect(rows.map((r) => r.name)).toEqual(['drop:radar', 'drop:cam_a', 'no_self_attn']);
      expect(rows[0].group).toBe(true);
      expect(rows[1].group).toBe(false);
      expect(X.ablationRows({ available: false })).toEqual([]);
    });
    it('scales factor bars to the strongest factor', () => {
      const r = X.factorRows([{ code: 'a', weight: 0.8, kind: 'measured' }, { code: 'b', weight: 0.2, kind: 'hypothesis' }]);
      expect(r.map((x) => x.pct)).toEqual([100, 25]);
      expect(r[1].measured).toBe(false);
    });
    it('builds Hungarian margin rows with the favoured side', () => {
      const m = { term_names: ['cls', 'pos'], winner_slot: 7, margin: { terms: { cls: -0.6, pos: 1.5 }, bias: 0, total: 0.9,
        slot: { terms: { cls: -0.2, pos: 1.7 }, bias: 0, total: 1.5 }, winner: { terms: { cls: 0.4, pos: 0.2 }, bias: 0, total: 0.6 } } };
      const rows = X.marginRows(m);
      expect(rows.map((r) => r.term)).toEqual(['cls', 'pos', 'bias', 'total']);
      expect(rows.map((r) => r.favours)).toEqual(['slot', 'winner', 'tie', 'winner']);
      expect(X.marginRows({})).toEqual([]);
    });
  });

  describe('explain.funnel_lineage', () => {
    it('log-compresses funnel widths and keeps the order', () => {
      const g = X.funnelGeometry([{ stage: 'slots', n: 1000 }, { stage: 'topk', n: 256 }, { stage: 'thr', n: 10 }, { stage: 'none', n: 0 }]);
      expect(g[0].width).toBe(100);
      expect(g[1].width > g[2].width).toBe(true);
      expect(g[2].width >= 4).toBe(true);
      expect(g[3].width).toBe(0);
    });
    it('places the detection relative to the threshold', () => {
      const c = X.cutPosition({ logit: 0.5, logit_margin_to_thr: 1.0, rank: 3, k: 256, rank_margin_to_k: 252 });
      expect(c.det > c.thr).toBe(true);
      expect(X.cutPosition(null)).toBe(null);
    });
    it('orders lineage oldest first with the current slot and the following frames', () => {
      const n = X.lineageNodes({ kind: 'memory', lineage: { ancestors: [{ index: 4, slot: 900, kind: 'memory', status: 'BELOW', kept_by_boost: true }, { index: 3, slot: 12, kind: 'learned', status: 'TP' }] } },
        { kept_by_boost: false, next: [{ index: 6, slot: 901, status: 'FP' }] }, 5, 930);
      expect(n.map((x) => x.index)).toEqual([3, 4, 5, 6]);
      expect(n[1].boost).toBe(true);
      expect(n[2].current).toBe(true);
    });
    it('sparkline points clamp to 0..1', () => {
      const s = X.sparkPoints([0.1, null, 1.4], 0.3);
      expect(s.pts.map((p) => p.y)).toEqual([0.1, null, 1]);
      expect(s.pts[2].x).toBe(1);
    });
  });

  describe('internals.logic', () => {
    it('normalises the assignment matrix and marks assigned cells', () => {
      const A = I.assignmentCells({ slots: [{ slot: 1, assigned: 5, costs: [{ total: 1, terms: {} }, null] }, { slot: 2, assigned: null, costs: [{ total: 3, terms: {} }, { total: 2, terms: {} }] }], gts: [{ id: 5 }, { id: 6 }] });
      expect(A.cells[0][0].assigned).toBe(true);
      expect(A.cells[0][0].t).toBe(0);
      expect(A.cells[1][0].t).toBe(1);
      expect(A.cells[0][1]).toBe(null);
    });
    it('normalises histograms, flattens grids and builds DN / factor / planted rows', () => {
      expect(I.normaliseHists({ a: [1, 3] }).a).toEqual([0.25, 0.75]);
      const g = I.flattenGrid([[0.1, 0.2], [0.3, 0.4]]);
      expect([g.rows, g.cols, g.values.length, g.lo, g.hi]).toEqual([2, 2, 4, 0.1, 0.4]);
      const d = I.dnRows({ by_class: [{ class_name: 'car', bins: [{ n: 2, err_m: 0.1, noise_m: 0.5 }, { n: 0, err_m: null, noise_m: null }], per_layer_err_m: [0.3, 0.1] }] });
      expect(d[0].cells[0].ratio).toBeCloseTo(0.2, 1e-6);
      expect(d[0].cells[1].ratio).toBe(null);
      const f = I.factorDistribution([{ code: 'x', n: 3, measured: 3 }, { code: 'y', n: 1, measured: 0 }]);
      expect(f[0].share).toBe(0.75);
      expect(f[1].measuredShare).toBe(0);
      const p = I.plantedRows({ available: true, by_cause: [{ cause: 'radar_ghost', expected_factor: 'radar_driven', n: 4, top1: 3, top2: 4, confused_with: { background: 1 } }] });
      expect(p[0].rate).toBe(0.75);
      expect(p[0].confused).toBe('background ×1');
      expect(I.plantedRows({ available: false })).toEqual([]);
    });
    it('filters DN segments', () => {
      const q = [{ cls: 0, negative: false, noisy_center: [0, 0, 0], pred_center: [1, 0, 0], err_m: [0.5, 0.2], group: 0, gt_id: 1 },
        { cls: 1, negative: true, noisy_center: [0, 0, 0], pred_center: [1, 0, 0], err_m: [1], group: 1, gt_id: 2 }];
      expect(I.dnSegments(q).length).toBe(1);
      expect(I.dnSegments(q, { negatives: true }).length).toBe(2);
      expect(I.dnSegments(q, { cls: 1, negatives: true })[0].gt).toBe(2);
      expect(I.dnSegments(q)[0].err).toBe(0.2);
    });
  });

  describe('explain.api', () => {
    it('builds route URLs and caches GETs', async () => {
      /** @type {string[]} */
      const urls = [];
      const fake = async (/** @type {string} */ u) => { urls.push(u); return { ok: true, status: 200, statusText: 'OK', text: async () => '{"ok":1}' }; };
      const api = new ExplainApi('http://x:1/', /** @type {any} */ (fake));
      expect(qs({ a: 1, b: null, c: '' })).toBe('?a=1');
      const r = await api.trace('run a', 'seq_0001', 3, { det: 5, score_thr: 0.3 });
      expect(r.ok).toBe(1);
      await api.trace('run a', 'seq_0001', 3, { det: 5, score_thr: 0.3 });
      expect(urls).toEqual(['http://x:1/api/x/explain/runs/run%20a/frames/seq_0001/3/trace?det=5&score_thr=0.3']);
      await api.internals('r', {});
      expect(urls[1]).toBe('http://x:1/api/x/explain/runs/r/internals');
    });
    it('turns error envelopes into ApiError', async () => {
      const fake = async () => ({ ok: false, status: 404, statusText: 'Not Found', text: async () => '{"error":{"message":"no detection 9","code":"not_found"}}' });
      const api = new ExplainApi('', /** @type {any} */ (fake));
      let msg = '';
      try { await api.funnel('r', 's', 0, {}); } catch (e) { msg = /** @type {any} */ (e).message + '|' + /** @type {any} */ (e).code; }
      expect(msg).toBe('no detection 9|not_found');
    });
  });
}
