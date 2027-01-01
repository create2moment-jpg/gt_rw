// @ts-check
/** The sequence finder: its logic (js/tabs/ext/seq_finder_logic.js), the filter of the sequence list (shown_model.js) and the panel (seq_finder.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/seq_finder_logic.js');
  const S = await import(base + 'js/tabs/ext/shown_model.js');
  const F = await import(base + 'js/tabs/ext/seq_finder.js');

  const tags = (/** @type {string} */ id, /** @type {string} */ label) => ({ id, label, group: 'Scene', kind: /** @type {'tags'} */ ('tags') });
  const num = (/** @type {string} */ id, /** @type {string} */ label, /** @type {string | undefined} */ unit = undefined) => ({ id, label, group: 'Objects', kind: /** @type {'number'} */ ('number'), unit });
  const DATA = {
    state: 'ready', fields: [tags('road', 'Road'), tags('place', 'Place'), tags('light', 'Light'), tags('rain', 'Rain or snow'), num('speed', 'Top speed', 'km/h'), num('objects.Pedestrian', 'Pedestrian'), num('objects.LargeVehicle', 'LargeVehicle'), num('objects.RidableVehicle', 'RidableVehicle')],
    recordings: {
      a: { road: ['highway'], light: ['day'], rain: ['dry'], speed: 120, 'objects.LargeVehicle': 4 },
      b: { road: ['urban', 'highway'], place: ['tunnel'], light: ['night'], rain: ['rain'], speed: 60, 'objects.Pedestrian': 6 },
      c: { road: ['urban'], light: ['night'], speed: 40, 'objects.Pedestrian': 1, 'objects.RidableVehicle': 2 },
    },
  };
  const KEYS = ['a', 'b', 'c'];
  const is = (/** @type {string} */ field, /** @type {string[]} */ ...values) => ({ field, op: /** @type {'is'} */ ('is'), values });
  const not = (/** @type {string} */ field, /** @type {string[]} */ ...values) => ({ field, op: /** @type {'not'} */ ('not'), values });

  describe('sequence finder: logic', () => {
    it('values of one condition are "or", conditions are "and"', () => {
      expect(L.find(DATA.recordings, [is('road', 'highway', 'urban')])).toEqual(['a', 'b', 'c']);
      expect(L.find(DATA.recordings, [is('road', 'urban'), is('light', 'night'), { field: 'objects.Pedestrian', op: 'min', n: 5 }])).toEqual(['b']);
      expect(L.find(DATA.recordings, [])).toEqual(KEYS);
    });
    it('an unknown value never matches, but no object is zero objects and no place is no place', () => {
      expect(L.find(DATA.recordings, [not('rain', 'rain')])).toEqual(['a']);                        // c does not say
      expect(L.find(DATA.recordings, [{ field: 'objects.Pedestrian', op: 'max', n: 0 }])).toEqual(['a']);
      expect(L.find(DATA.recordings, [not('place', 'tunnel')])).toEqual(['a', 'c']);
    });
    it('the count of a value ignores the condition of its own field, so that a second value can be added', () => {
      const f = L.facets(DATA, KEYS, [is('road', 'highway'), is('light', 'night')]), of = (/** @type {string} */ id) => f.find((x) => x.field.id === id)?.values.map((v) => [v.value, v.n, v.on]);
      expect(of('road')).toEqual([['urban', 2, ''], ['highway', 1, 'is']]);
      expect(of('light')).toEqual([['day', 1, ''], ['night', 1, 'is']]);
    });
    it('typed words become conditions', () => {
      const first = (/** @type {string} */ t) => L.suggest(DATA, KEYS, [], t)[0]?.cond;
      expect(first('night')).toEqual(is('light', 'night'));
      expect(first('no rain')).toEqual(not('rain', 'rain'));
      expect(first('5 pedestrians')).toEqual({ field: 'objects.Pedestrian', op: 'min', n: 5 });
      expect(first('speed under 60')).toEqual({ field: 'speed', op: 'max', n: 60 });
      expect(first('trucks')).toEqual({ field: 'objects.LargeVehicle', op: 'min', n: 1 });
      expect(first('cyclist')).toEqual({ field: 'objects.RidableVehicle', op: 'min', n: 1 });
      expect(first('motorway')).toEqual(is('road', 'highway'));
      expect(L.suggest(DATA, KEYS, [], 'zebra')).toEqual([]);
      expect(L.suggest(DATA, KEYS, [], '  ')).toEqual([]);
    });
    it('add joins, remove takes apart, and it reads as a sentence', () => {
      const c = L.add(L.add([], is('road', 'urban')), is('road', 'highway'));
      expect(c).toEqual([is('road', 'urban', 'highway')]);
      expect(L.words(DATA, [...c, { field: 'speed', op: 'max', n: 60 }, { field: 'objects.Pedestrian', op: 'min', n: 2 }])).toBe('Road is urban or highway, at most 60 km/h top speed, at least 2 Pedestrian');
      expect(L.add(c, not('road', 'urban'))).toEqual([is('road', 'highway'), not('road', 'urban')]);
      expect(L.remove(L.remove(c, is('road', 'urban')), is('road', 'highway'))).toEqual([]);
      expect(L.readConds([{ field: 'x', op: 'is' }, { field: 'y', op: 'min', n: 'z' }, null, is('road', 'urban')])).toEqual([is('road', 'urban')]);
    });
  });

  describe('sequence finder: the list and the panel', () => {
    const SEQ = KEYS.map((k, i) => ({ id: `000${i}`, split_sha: k }));
    it('only the matches are offered, and the sequence on screen; a run without keys is not touched', () => {
      const before = S.filterNow();
      try {
        S.setFilter({ conds: [], keys: ['b'] });
        expect(S.sequencesOf(SEQ, 'r', '0001').map((/** @type {any} */ x) => x.id)).toEqual(['0001']);
        expect(S.sequencesOf(SEQ, 'r', '0002').map((/** @type {any} */ x) => x.id)).toEqual(['0001', '0002']);
        expect(S.sequencesOf([{ id: 'q' }], 'r', null).length).toBe(1);
      } finally { S.setFilter(before); }
    });
    it('made with conditions kept from before a reload: the page is not asked for its sequences yet', () => {
      const before = S.filterNow();
      S.setFilter({ conds: [is('place', 'tunnel')], keys: ['b'] });
      try {
        let ready = false;
        const f = F.createSeqFinder(/** @type {any} */ ({ client: {}, store: {} }), { sequences: () => { if (!ready) throw new Error('too early'); return SEQ; }, changed: () => {} });
        ready = true;
        f.update();
        expect(f.root.querySelector('.sf-btn')?.textContent).toBe('Find · 1');
      } finally { S.setFilter(before); }
    });
    it('errors of a model: a click means the worst tenth, the worst comes first, no result never matches', () => {
      const keys = Array.from({ length: 20 }, (_, i) => `k${i}`), miss = { ...num('errors.missed', 'missed'), group: 'Errors', worse: /** @type {'high'} */ ('high') }, rec = { ...num('errors.recall', 'recall', '%'), group: 'Errors', worse: /** @type {'low'} */ ('low') };
      const d = { state: 'ready', fields: [miss, rec], recordings: Object.fromEntries([...keys.map((k, i) => [k, { 'errors.missed': i, 'errors.recall': 100 - i }]), ['none', {}]]) };
      const all = [...keys, 'none'], c = L.startCond(d, all, miss);
      expect(c).toEqual({ field: 'errors.missed', op: 'min', n: 17 });
      expect(L.startCond(d, all, rec)).toEqual({ field: 'errors.recall', op: 'max', n: 83 });
      expect(L.worst(d, [c], L.find(d.recordings, [c], all))).toEqual(['k19', 'k18', 'k17']);
      expect(L.find(d.recordings, [{ field: 'errors.missed', op: 'max', n: 3 }], all)).toEqual(['k0', 'k1', 'k2', 'k3']);
      expect(L.suggest(d, all, [], 'not detected over 5')[0].cond).toEqual({ field: 'errors.missed', op: 'min', n: 5 });
      expect(L.suggest(d, all, [], 'recall under 90')[0].cond).toEqual({ field: 'errors.recall', op: 'max', n: 90 });
      expect(L.rowWords(d, 'k19', ['errors.missed'])).toBe('19 missed');
    });
    it('GT objects: steps to click, the fullest first, dense means the fullest tenth', () => {
      const once = { ...num('gt.once', 'GT objects at once'), steps: [5, 10, 20, 50] }, total = { ...num('gt.all', 'GT objects in total'), steps: [100] };
      const d = { state: 'ready', fields: [once, total], recordings: { a: { 'gt.once': 12, 'gt.all': 300 }, b: { 'gt.once': 31, 'gt.all': 40 }, c: { 'gt.once': 6, 'gt.all': 500 }, none: {} } }, keys = ['a', 'b', 'c', 'none'];
      const at = (/** @type {number} */ n) => ({ field: 'gt.once', op: /** @type {'min'} */ ('min'), n });
      expect(L.facets(d, keys, [at(10)])[0].values).toEqual([{ value: '5', n: 3, on: '' }, { value: '10', n: 2, on: 'is' }, { value: '20', n: 1, on: '' }]);
      const few = { ...d, recordings: { a: { 'gt.once': 12 }, b: { 'gt.once': 3 } } };
      expect(L.facets(few, ['a'], [])[0].values.map((/** @type {any} */ v) => v.value)).toEqual(['5', '10']);      // every sequence has them: still shown
      expect(L.suggest(few, ['b'], [], '3 objects')[0].n).toBe(1);
      expect(L.worst(d, [at(5)], L.find(d.recordings, [at(5)], keys))).toEqual(['b', 'a', 'c']);
      expect(L.suggest(d, keys, [], '10 objects')[0]).toEqual({ cond: at(10), label: 'at least 10 GT objects at once', n: 2 });
      expect(L.suggest(d, keys, [], 'dense')[0].cond).toEqual(at(31));
      expect(L.rowWords(d, 'b', ['gt.once'])).toBe('31 GT objects at once');
    });
    it('another run or night starts without the conditions', () => {
      S.setFilter({ conds: [is('place', 'tunnel')], keys: ['b'] });
      S.setShown(null);
      expect(S.filterNow()).toBe(null);
    });
    it('type, Enter, open: the filter is set and the sequence opened', async () => {
      const before = S.filterNow(), real = window.fetch;
      S.setFilter(null);
      /** @type {any} */ let set = null; let changed = 0;
      window.fetch = /** @type {any} */ (async () => new Response(JSON.stringify(DATA), { status: 200 }));
      const f = F.createSeqFinder(/** @type {any} */ ({ client: { base: '' }, store: { getState: () => ({ seq: '0000' }), set: (/** @type {any} */ x) => { set = x; } } }), { sequences: () => SEQ, changed: () => { changed++; } });
      document.body.append(f.root);
      try {
        /** @type {HTMLElement} */ (f.root.querySelector('.sf-btn')).click();
        for (let i = 0; i < 50 && f.root.querySelectorAll('.sf-row').length !== 3; i++) await new Promise((r) => setTimeout(r, 10));
        expect(f.root.querySelectorAll('.sf-row').length).toBe(3);
        const input = /** @type {HTMLInputElement} */ (f.root.querySelector('input'));
        input.value = 'tunnel';
        input.dispatchEvent(new Event('input'));
        input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
        expect([S.filterNow()?.keys, changed > 0, f.root.querySelectorAll('.sf-row').length]).toEqual([['b'], true, 1]);
        expect(f.root.querySelector('.sf-btn')?.textContent).toBe('Find · 1');
        /** @type {HTMLElement} */ (f.root.querySelector('.sf-row')).click();
        expect(set).toEqual({ seq: '0001' });
      } finally { window.fetch = real; f.close(); f.root.remove(); S.setFilter(before); }
    });
  });
}
