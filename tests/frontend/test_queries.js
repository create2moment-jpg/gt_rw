// @ts-check
/** Queries tab slot filter (js/tabs/queries_logic.js): groups, state, score; one set for the BEV and the table. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const Q = await import(base + 'js/tabs/queries_logic.js');
  const R = (/** @type {any} */ o) => ({ det: null, status: '—', track: -1, kept: false, score: 0.1, ...o });
  const rows = [
    R({ slot: 0, group: 'radar', type: 'radar', score: 0.02 }),
    R({ slot: 1, group: 'radar', type: 'radar', score: 0.6, det: 4, status: 'FP' }),
    R({ slot: 2, group: 'learned', type: 'learned', score: 0.9, det: 1, status: 'TP', kept: true }),
    R({ slot: 3, group: 'learned', type: 'learned', score: 0.05 }),
    R({ slot: 4, group: 'memory', type: 'memory', score: 0.8, det: 2, status: 'TP', track: 7, kept: true }),
    R({ slot: 5, group: 'memory', type: 'memory', score: null }),
  ];
  const known = ['radar', 'learned', 'memory'];
  const ids = (/** @type {any[]} */ rs) => rs.map((r) => r.slot).join();

  describe('queries.filter', () => {
    it('groups: one, several, all', () => {
      expect(ids(Q.filterSlots(rows, { groups: ['memory'] }))).toBe('4,5');
      expect(ids(Q.filterSlots(rows, { groups: ['memory', 'radar'] }))).toBe('0,1,4,5');
      expect(ids(Q.filterSlots(rows, { groups: [] }))).toBe('0,1,2,3,4,5');
    });
    it('states and min score', () => {
      expect(ids(Q.filterSlots(rows, { state: 'decoded' }))).toBe('1,2,4');
      expect(ids(Q.filterSlots(rows, { state: 'fp' }))).toBe('1');
      expect(ids(Q.filterSlots(rows, { state: 'kept', groups: ['learned'] }))).toBe('2');
      expect(ids(Q.filterSlots(rows, { state: 'tracked' }))).toBe('4');
      expect(ids(Q.filterSlots(rows, { state: 'silent', groups: ['memory'] }))).toBe('5');
      expect(ids(Q.filterSlots(rows, { minScore: 0.5 }))).toBe('1,2,4');   // a missing score never passes a minimum
    });
    it('chip toggling and old tab state', () => {
      expect(Q.toggleGroup([], 'memory', known).join()).toBe('memory');
      expect(Q.toggleGroup(['memory'], 'radar', known).join()).toBe('radar,memory');     // model order
      expect(Q.toggleGroup(['radar', 'memory'], 'learned', known).join()).toBe('');      // every group = all
      expect(Q.toggleGroup(['memory'], 'memory', known).join()).toBe('');
      expect(Q.selectedGroups({ range: 'memory' }, known).join()).toBe('memory');       // single-range state of before
      expect(Q.selectedGroups({ range: 'all' }, known).join()).toBe('');
      expect(Q.selectedGroups({ groups: ['memory', 'gone'] }, known).join()).toBe('memory');
    });
    it('counts say what a chip would show', () => {
      const c = Q.slotCounts(rows, { groups: ['memory'], state: 'decoded' });
      expect([c.groups.radar, c.groups.learned, c.groups.memory].join()).toBe('1,1,1');
      expect([c.states.any, c.states.decoded, c.states.kept].join()).toBe('2,1,1');
    });
  });

  describe('queries.overlay', () => {
    it('modes pick the slots the Sensor Player draws', () => {
      expect(Q.overlaySlots(rows, 'off').length).toBe(0);
      expect(Q.overlaySlots(rows, 'all').length).toBe(6);
      expect(Q.overlaySlots(rows, 'decoded').join()).toBe('1,2,4');
      expect(Q.overlaySlots(rows, 'filter', { groups: ['memory'], state: 'decoded' }).join()).toBe('4');
    });
    it('positions: reference points or centres at a layer', () => {
      const ref = new Float32Array([0, 0, 0, 1, 2, 3, 4, 5, 6]);
      const center = new Float32Array([...new Array(9).fill(0), 10, 11, 12, 13, 14, 15, 16, 17, 18]);   // 2 layers x 3 slots
      const T = { get: (/** @type {string} */ n) => (n === 'q.ref_point' ? ref : n === 'q.layer.center' ? center : null) };
      const r = /** @type {any} */ (Q.slotPositions(T, 3, [1, 2], 'ref', 0));
      expect([...r.xs, ...r.ys, ...r.zs].join()).toBe('1,4,2,5,3,6');
      const c = /** @type {any} */ (Q.slotPositions(T, 3, [2], 'center', 1));
      expect([c.xs[0], c.ys[0], c.zs[0]].join()).toBe('16,17,18');
      expect(Q.slotPositions({ get: () => null }, 3, [0], 'ref', 0)).toBe(null);
    });
    it('css colours', () => {
      expect(Q.cssRGB('#0a0').join()).toBe('0,170,0');
      expect(Q.cssRGB('#ff8000').join()).toBe('255,128,0');
      expect(Q.cssRGB('rgba(1, 2, 3, 0.5)').join()).toBe('1,2,3');
      expect(Q.cssRGB('nonsense').join()).toBe('160,160,160');
    });
  });

  describe('queries.radar_proposal', () => {
    it('reads the proposal of a radar slot: score before parking, centre, parked flag, final score', async () => {
      const P = await import(base + 'js/core/profile.js');
      const tensors = await import(base + 'js/core/tensors.js');
      const man = { schema_version: '1.5.0', model: { num_layers: 2, slot_groups: [{ id: 'radar', kind: 'radar', start: 0, count: 2 }, { id: 'learned', kind: 'learned', start: 2, count: 2 }],
        radar_proposals: { num_queries: 2, score_threshold: 0.01, heatmap_hw: null } } };
      const model = /** @type {any} */ (P.resolveProfile(man));
      const packed = tensors.packTensors([
        { name: 'r.prop.score', dtype: 'f32', shape: [2], data: [0.5, 0.004] },
        { name: 'r.prop.center', dtype: 'f32', shape: [2, 3], data: [10, 2, 0.5, 30, -4, 0.5] },
        { name: 'r.prop.parked', dtype: 'u8', shape: [2], data: [0, 1] },
        { name: 'r.prop.ref_err', dtype: 'f32', shape: [2], data: [0, 0] },
        { name: 'q.layer.score', dtype: 'f32', shape: [2, 4], data: [0, 0, 0, 0, 0.7, 0.2, 0.1, 0.1] },
      ]);
      const b = { tensors: new tensors.TensorBundle(packed.idx, packed.buffer), model: { ...model, numLayers: 2, numSlots: 4 } };
      const live = /** @type {any} */ (Q.radarProposal(b, 0));
      expect(live.parked).toBe(false);
      expect(live.proposal).toBe(0.5);
      expect(live.center.join()).toBe('10,2,0.5');
      expect(live.final).toBeCloseTo(0.7, 5);
      expect(live.threshold).toBe(0.01);
      const parked = /** @type {any} */ (Q.radarProposal(b, 1));
      expect(parked.parked).toBe(true);
      expect(Q.radarProposalText(parked)).toContain('Parked at the ego origin');
      expect(Q.radarProposalText(live)).toContain('Starts at the radar peak');
      expect(Q.radarProposal(b, 2)).toBe(null);                                  // a learned slot
      expect(Q.radarProposal({ ...b, tensors: null }, 0)).toBe(null);            // no tensors
      const none = tensors.packTensors([{ name: 'q.layer.score', dtype: 'f32', shape: [2, 4], data: new Array(8).fill(0) }]);
      expect(Q.radarProposal({ ...b, tensors: new tensors.TensorBundle(none.idx, none.buffer) }, 0)).toBe(null);   // lidar / no-proposal run
    });
  });
}
