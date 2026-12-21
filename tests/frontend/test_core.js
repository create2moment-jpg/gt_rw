// @ts-check
/** Store, router, filters, f16, keyboard mapping, util. */
import { describe, it, expect } from './runner.js';

/** @param {string} base frontend base URL */
export async function register(base) {
  const store = await import(base + 'js/core/store.js');
  const router = await import(base + 'js/core/router.js');
  const filters = await import(base + 'js/core/filters.js');
  const f16 = await import(base + 'js/core/f16.js');
  const kb = await import(base + 'js/core/keyboard.js');
  const util = await import(base + 'js/core/util.js');

  describe('store', () => {
    it('has the linked-selection keys and defaults', () => {
      const s = store.createStore().getState();
      for (const k of ['run', 'runB', 'seq', 'frame', 'selectedDet', 'selectedQuery', 'selectedTrack', 'filters', 'layer']) expect(k in s).toBe(true);
      expect(s.layer).toBe(3);
      expect(s.selectedDet).toBeNull();
    });
    it('notifies only when the selected slice changes', () => {
      const st = store.createStore();
      let n = 0;
      st.subscribe(() => n++, (s) => [s.frame]);
      st.set({ layer: 1 });
      expect(n).toBe(0);
      st.set({ frame: 5 });
      expect(n).toBe(1);
      st.set({ frame: 5 });
      expect(n).toBe(1);
    });
    it('select() clears other selections and applies links', () => {
      const st = store.createStore();
      st.set({ selectedGt: 4 });
      st.select('det', 7, { selectedQuery: 903, selectedTrack: 17 });
      const s = st.getState();
      expect(s.selectedDet).toBe(7);
      expect(s.selectedQuery).toBe(903);
      expect(s.selectedTrack).toBe(17);
      expect(s.selectedGt).toBeNull();
    });
    it('select() rejects unknown kinds', () => {
      const st = store.createStore();
      expect(() => st.select(/** @type {any} */ ('nope'), 1)).toThrow('unknown selection kind');
    });
    it('setFilters merges, clearSelection clears', () => {
      const st = store.createStore();
      st.setFilters({ scoreThr: 0.5 });
      expect(st.getState().filters.scoreThr).toBe(0.5);
      expect(st.getState().filters.distThr).toBe(2.0);
      st.set({ selectedDet: 1, selectedQuery: 2 });
      st.clearSelection();
      expect(st.getState().selectedQuery).toBeNull();
    });
    it('unsubscribe stops notifications; nested set is delivered', () => {
      const st = store.createStore();
      const seen = [];
      const un = st.subscribe((s) => seen.push(s.frame), (s) => [s.frame]);
      st.subscribe((s) => { if (s.frame === 1) st.set({ layer: 0 }); }, (s) => [s.frame]);
      let layerSeen = -1;
      st.subscribe((s) => { layerSeen = s.layer; }, (s) => [s.layer]);
      st.set({ frame: 1 });
      expect(layerSeen).toBe(0);
      un();
      st.set({ frame: 2 });
      expect(seen).toEqual([1]);
    });
    it('snapshot/restore round-trips and tolerates junk', () => {
      const st = store.createStore({ run: 'r', seq: 's', frame: 9, selectedDet: 3 });
      const snap = store.snapshotState(st.getState());
      const back = store.restoreSnapshot(JSON.parse(JSON.stringify(snap)));
      expect(back.run).toBe('r');
      expect(back.frame).toBe(9);
      expect(back.selectedDet).toBe(3);
      expect(store.restoreSnapshot(null)).toEqual({});
      expect(store.restoreSnapshot({ frame: 'x' }).frame).toBe(undefined);
    });
  });

  describe('router', () => {
    const tabs = ['overview', 'detections', 'investigation'];
    it('parses tab, ids and filters', () => {
      const r = router.parseHash('#/detections?run=r1&seq=s1&frame=12&det=3&q=903&layer=2&score=0.5&dist=1&cls=0,2&st=FP,FN&slot=memory&s=cls%3Acar', tabs, 'overview');
      expect(r.tab).toBe('detections');
      expect(r.patch.run).toBe('r1');
      expect(r.patch.frame).toBe(12);
      expect(r.patch.selectedDet).toBe(3);
      expect(r.patch.selectedQuery).toBe(903);
      expect(r.patch.layer).toBe(2);
      expect(r.filters.scoreThr).toBe(0.5);
      expect(r.filters.classes).toEqual([0, 2]);
      expect(r.filters.statuses).toEqual(['FP', 'FN']);
      expect(r.filters.slotType).toBe('memory');
      expect(r.filters.search).toBe('cls:car');
    });
    it('falls back to the default tab and ignores bad numbers', () => {
      const r = router.parseHash('#/bogus?frame=abc&det=1.5', tabs, 'overview');
      expect(r.tab).toBe('overview');
      expect(r.patch.frame).toBe(undefined);
      expect(r.patch.selectedDet).toBe(undefined);
      expect(router.parseHash('', tabs, 'overview').tab).toBe('overview');
    });
    it('buildHash omits defaults and round-trips', () => {
      const s = store.createStore({ tab: 'investigation', run: 'a b', seq: 's1', frame: 4, selectedDet: 2 }).getState();
      const hash = router.buildHash(s);
      expect(hash.startsWith('#/investigation?')).toBe(true);
      expect(hash.includes('score=')).toBe(false);
      const back = router.parseHash(hash, tabs, 'overview');
      expect(back.patch.run).toBe('a b');
      expect(back.patch.frame).toBe(4);
      expect(back.patch.selectedDet).toBe(2);
      expect(router.buildHash(s, 'detections').startsWith('#/detections')).toBe(true);
    });
  });

  describe('filters', () => {
    it('parseSearch splits fields and free text', () => {
      const p = filters.parseSearch('cls:car score>0.5 dup hyp:loc');
      expect(p.terms.length).toBe(3);
      expect(p.terms[1]).toEqual({ field: 'score', op: '>', value: '0.5' });
      expect(p.text).toEqual(['dup']);
    });
    it('compareNum operators', () => {
      expect(filters.compareNum(1, '>=', 1)).toBe(true);
      expect(filters.compareNum(1, '<', 1)).toBe(false);
      expect(filters.compareNum(2, ':', 2)).toBe(true);
      expect(filters.compareNum(NaN, ':', 2)).toBe(false);
    });
    const classes = ['car', 'truck', 'pedestrian'];
    const dets = [
      { id: 0, query: 10, cls: 0, score: 0.9, center: [10, 0, 0] },
      { id: 1, query: 900, cls: 1, score: 0.6, center: [50, 0, 0] },
      { id: 2, query: 20, cls: 2, score: 0.2, center: [5, 1, 0] },
    ];
    const ana = new Map([
      [0, { id: 0, status: 'TP', hypotheses: [] }],
      [1, { id: 1, status: 'FP', hypotheses: [{ code: 'duplicate' }] }],
      [2, { id: 2, status: 'BELOW', hypotheses: [] }],
    ]);
    it('filterDetections: min score, status, class, slot type, search', () => {
      const f = filters.defaultFilters();
      expect(filters.filterDetections(dets, ana, f, classes, 896).map((d) => d.id)).toEqual([0, 1]);
      expect(filters.filterDetections(dets, ana, { ...f, classes: [1] }, classes, 896).map((d) => d.id)).toEqual([1]);
      expect(filters.filterDetections(dets, ana, { ...f, slotType: 'memory' }, classes, 896).map((d) => d.id)).toEqual([1]);
      expect(filters.filterDetections(dets, ana, { ...f, search: 'hyp:dup' }, classes, 896).map((d) => d.id)).toEqual([1]);
      expect(filters.filterDetections(dets, ana, { ...f, search: 'dist<20' }, classes, 896).map((d) => d.id)).toEqual([0]);
      expect(filters.filterDetections(dets, ana, { ...f, minScore: 0, statuses: ['BELOW'] }, classes, 896).map((d) => d.id)).toEqual([2]);
      expect(filters.filterDetections(dets, ana, { ...f, maxRange: 20 }, classes, 896).map((d) => d.id)).toEqual([0]);
    });
    it('filterGt by status and class', () => {
      const gts = [{ id: 0, cls: 0, center: [1, 0, 0] }, { id: 1, cls: 1, center: [2, 0, 0], ignore: true }];
      const gana = new Map([[0, { id: 0, status: 'FN' }], [1, { id: 1, status: 'IGNORED' }]]);
      const f = filters.defaultFilters();
      expect(filters.filterGt(gts, gana, f, classes).length).toBe(2);
      expect(filters.filterGt(gts, gana, { ...f, statuses: ['FN'] }, classes).map((g) => g.id)).toEqual([0]);
    });
    it('errorSimilarity requires same class and orders by closeness', () => {
      const a = { score: 0.8, dist: 20, slotType: 'learned', hyp: 'background', cls: 0 };
      expect(filters.errorSimilarity(a, { ...a, cls: 1 })).toBe(Infinity);
      expect(filters.errorSimilarity(a, a)).toBe(0);
      expect(filters.errorSimilarity(a, { ...a, score: 0.7 })).toBeLessThan(filters.errorSimilarity(a, { ...a, score: 0.3 }));
    });
  });

  describe('f16', () => {
    it('decodes known bit patterns', () => {
      expect(f16.f16ToF32(0x3c00)).toBe(1);
      expect(f16.f16ToF32(0xc000)).toBe(-2);
      expect(f16.f16ToF32(0x7bff)).toBe(65504);
      expect(f16.f16ToF32(0x3555)).toBeCloseTo(0.33325, 1e-5);
      expect(f16.f16ToF32(0x0001)).toBeCloseTo(5.960464477539063e-8, 1e-12);
      expect(f16.f16ToF32(0x7c00)).toBe(Infinity);
      expect(f16.f16ToF32(0xfc00)).toBe(-Infinity);
      expect(Number.isNaN(f16.f16ToF32(0x7e00))).toBe(true);
      expect(Object.is(f16.f16ToF32(0x8000), -0)).toBe(true);
    });
    it('encodes and round-trips', () => {
      expect(f16.f32ToF16(1)).toBe(0x3c00);
      expect(f16.f32ToF16(-2)).toBe(0xc000);
      expect(f16.f32ToF16(65504)).toBe(0x7bff);
      expect(f16.f32ToF16(1e6)).toBe(0x7c00);
      expect(f16.f32ToF16(5.960464477539063e-8)).toBe(0x0001);
      for (const v of [0, 0.5, -0.125, 3.140625, 1024, 6.103515625e-5]) expect(f16.f16ToF32(f16.f32ToF16(v))).toBe(v);
      const dec = f16.decodeF16(f16.encodeF16([0.1, -7.5, 100]));
      expect(dec[0]).toBeCloseTo(0.1, 1e-3);
      expect(dec[1]).toBe(-7.5);
      expect(dec[2]).toBe(100);
    });
  });

  describe('keyboard', () => {
    it('maps keys to actions', () => {
      expect(kb.actionForKey({ key: 'ArrowRight' })).toBe('step:1');
      expect(kb.actionForKey({ key: 'ArrowLeft', shiftKey: true })).toBe('step:-10');
      expect(kb.actionForKey({ key: '[' })).toBe('layer:-1');
      expect(kb.actionForKey({ key: ']' })).toBe('layer:1');
      expect(kb.actionForKey({ key: '/' })).toBe('search');
      expect(kb.actionForKey({ key: '3' })).toBe('tab:3');
      expect(kb.actionForKey({ key: 'ArrowRight', ctrlKey: true })).toBeNull();
      expect(kb.actionForKey({ key: 'x' })).toBeNull();
    });
  });

  describe('util', () => {
    it('LRU evicts least recently used', () => {
      const l = new util.LRU(2);
      l.set('a', 1); l.set('b', 2); l.get('a'); l.set('c', 3);
      expect(l.has('a')).toBe(true);
      expect(l.has('b')).toBe(false);
    });
    it('shallowEqual, fmt, hash01 determinism', () => {
      expect(util.shallowEqual([1, 2], [1, 2])).toBe(true);
      expect(util.shallowEqual({ a: 1 }, { a: 2 })).toBe(false);
      expect(util.fmt(null)).toBe('—');
      expect(util.fmt(1.234, 1)).toBe('1.2');
      expect(util.hash01(1, 2, 3)).toBe(util.hash01(1, 2, 3));
      expect(util.hash01(1, 2, 3) === util.hash01(1, 2, 4)).toBe(false);
    });
    it('debounce coalesces calls', async () => {
      let n = 0;
      const d = util.debounce(() => n++, 10);
      d(); d(); d();
      await new Promise((r) => setTimeout(r, 30));
      expect(n).toBe(1);
    });
  });

  describe('copyText', () => {
    it('copies through a fallback when the Clipboard API is missing (plain http on another machine)', async () => {
      const orig = document.execCommand;
      /** @type {string[]} */ const seen = [];
      // @ts-ignore test double
      document.execCommand = (/** @type {string} */ cmd) => { const ta = /** @type {HTMLTextAreaElement} */ (document.activeElement); seen.push(cmd + ':' + (ta && ta.value)); return true; };
      const clip = Object.getOwnPropertyDescriptor(Navigator.prototype, 'clipboard');
      Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });
      try {
        expect(await util.copyText('daa6c5dee0a0_4392')).toBe(true);
        expect(seen).toEqual(['copy:daa6c5dee0a0_4392']);
        expect(document.querySelectorAll('textarea[readonly]').length).toBe(0);
      } finally {
        document.execCommand = orig;
        // @ts-ignore restore
        delete navigator.clipboard;
        if (clip && !('clipboard' in navigator)) Object.defineProperty(Navigator.prototype, 'clipboard', clip);
      }
    });
  });
}
