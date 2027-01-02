// @ts-check
/** Only the objects that fit (js/tabs/ext/result_layers_filter.js), the table of the models (result_layers_panel.js), the note about subclasses, and views that are drawn again. */
import { describe, it, expect } from './runner.js';

/** Two frames, models A and B. L0 (track 1) both f0, f1: A only. L1 (track 2) f0: nobody; f1: B has it with the wrong class. f0: a false box of A; f1: a false box of both. */
function rec() {
  const boxes = (/** @type {any[][]} */ rows) => { const c = (/** @type {number} */ k, /** @type {any} */ d) => rows.map((r) => r[k] ?? d); return { key: rows.map((_, i) => `p${i}`), frame: c(0, 0), class: c(1, 'car'), score: c(2, 0), x: c(3, 0), y: rows.map(() => 0), z: rows.map(() => 0), l: rows.map(() => 4), w: rows.map(() => 2), h: rows.map(() => 2), yaw: rows.map(() => 0), track: rows.map(() => -1), label: c(4, -1), cluster: c(5, -1), supported: rows.map(() => 1) }; };
  return { distance: 2, frames: [0, 1].map((i) => ({ frame_key: `f${i}`, index: i, time_ns: i })),
    labels: { object_key: ['a', 'b', 'c', 'd'], frame: [0, 0, 1, 1], class: ['car', 'bike', 'car', 'bike'], track: [1, 2, 1, 2], ignore: [0, 0, 0, 0], x: [10, 30, 12, 28], y: [0, 0, 0, 0], yaw: [0, 0, 0, 0] },
    layers: { A: { evaluated: [1, 1], boxes: boxes([[0, 'car', 0.9, 10, 0], [1, 'car', 0.9, 12, 2], [0, 'car', 0.8, 50, -1, 1], [1, 'car', 0.8, 60, -1, 2]]) },
      B: { evaluated: [1, 1], boxes: boxes([[0, 'car', 0.9, 10, 0], [1, 'car', 0.7, 28, -1, 3], [1, 'car', 0.8, 60, -1, 2]]) } } };
}
const INFOS = [{ id: 'A', name: 'A', family: 'fa', release_score: 0.5 }, { id: 'B', name: 'B', family: 'fb', release_score: 0.5 }];

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/result_layers_logic.js'), C = await import(base + 'js/tabs/ext/result_layers_filter.js');
  const P = await import(base + 'js/tabs/ext/result_layers_panel.js');
  const R = await import(base + 'js/core/redraw.js'), F = await import(base + 'js/tabs/ext/subclass_fix.js');
  const set = L.makeLayerSet(rec(), INFOS), ev = L.evaluate(set, [0.5, 0.5]), all = C.objectsOf(set, ev, 3);
  const n = (/** @type {any} */ gt, /** @type {any} */ a, /** @type {any} */ b, group = '') => C.pickObjects(all, { gt, layers: [a, b] }, group).events.length;

  describe('result layers: only the objects that fit', () => {
    it('every label and every box without one is there once, with what each model has', () => {
      expect(all.events.map((/** @type {any} */ e) => `${e.kind} ${e.states.join()}`).sort()).toEqual(['false full,empty', 'false full,full', 'label empty,empty', 'label empty,other', 'label full,empty', 'label full,full']);
    });
    it('one wish per model: has, has not, or it does not matter', () => {
      expect([n('has', 'has', 'has'), n('has', 'has', 'not'), n('has', 'not', 'has'), n('has', 'not', 'not')]).toEqual([1, 1, 0, 2]);
      expect([n('not', 'has', 'not'), n('not', 'not', 'has')]).toEqual([1, 0]);          // false boxes of A alone
      expect([n('has', 'has', undefined), n(undefined, 'has', undefined), n(undefined, undefined, 'not'), n(undefined, undefined, undefined)]).toEqual([2, 4, 4, 6]);
    });
    it('a model that cannot judge an object matters only when it has a wish', () => {
      const e = { kind: 'label', states: ['full', 'none'] };
      expect([C.fits(e, { gt: 'has', layers: ['has', undefined] }), C.fits(e, { gt: 'has', layers: ['has', 'not'] }), C.fits(e, { gt: 'has', layers: ['has', 'has'] })]).toEqual([true, false, false]);
      expect([C.groupOf(e), C.groupOf({ kind: 'label', states: ['none', 'none'] }), C.groupOf({ kind: 'false', states: ['full', 'full'] })]).toEqual(['all', '', '']);
    });
    it('found by all, some, none: every labelled object is in one of them', () => {
      expect(C.groupCounts(all)).toEqual({ all: 1, some: 1, none: 2 });
      expect([n(undefined, undefined, undefined, 'all'), n(undefined, undefined, undefined, 'some'), n(undefined, undefined, undefined, 'none')]).toEqual([1, 1, 2]);
    });
    it('the models for the analysis: all shown ones up to four, who has it first, then who has not', () => {
      expect([C.analysedOf(1, []), C.analysedOf(2, []), C.analysedOf(3, ['not', undefined, 'has']), C.analysedOf(6, [undefined, undefined, 'not'])]).toEqual([[0], [0, 1], [2, 0, 1], [2, 0, 1, 3]]);
      expect([C.analyseWords([2], 1), C.analyseWords([2, 1], 2), C.analyseWords([1, 2, 3], 3), C.analyseWords([1, 2, 4, 5], 6)]).toEqual(['Weak spots in all sequences', 'Analyse 2 and 1 in all sequences', 'Analyse these 3 in all sequences', 'Analyse 1, 2, 4 and 5 in all sequences']);
    });
    it('the total it chooses from: labelled objects, false boxes or both, each object once', () => {
      const t = (/** @type {any} */ gt, group = '') => C.totalOf(all, { gt, layers: ['has', undefined] }, group);
      const keys = (/** @type {(e: any) => boolean} */ ok) => new Set(all.events.filter(ok).map((/** @type {any} */ e) => e.obj)).size;
      expect([t('has'), t('not'), t(undefined), t(undefined, 'some')]).toEqual([keys((e) => e.kind === 'label'), keys((e) => e.kind !== 'label'), keys(() => true), t('has')]);
      expect(t('has') < all.events.filter((/** @type {any} */ e) => e.kind === 'label').length).toBe(true);
    });
    it('events in time order, objects by track, the way to one', () => {
      const p = C.pickObjects(all, { gt: undefined, layers: [] }, 'none');
      expect(p.events.map((/** @type {any} */ e) => [e.frame, e.ref])).toEqual([[0, 1], [1, 3]]);
      expect(Array.from(p.perFrame)).toEqual([1, 1]);
      expect(p.objects.map((/** @type {any} */ o) => [o.cls, o.first, o.last, o.near, o.events.length])).toEqual([['bike', 0, 1, 28, 2]]);
      expect(C.eventOf(p, p.objects[0], 1)).toBe(1);
    });
    it('the views draw only these objects, with the boxes of every model on them', () => {
      const draw = (/** @type {any} */ want, /** @type {number} */ f) => { const d = L.frameDraw(set, ev, 3, f, 'normal', { showHits: true, only: C.onlyOf(C.pickObjects(all, want), f) }); return [d.labels.map((/** @type {any} */ l) => l.label), d.boxes.map((/** @type {any} */ b) => [b.layer, b.box])]; };
      expect(draw({ gt: 'has', layers: ['has', 'has'] }, 0)).toEqual([[0], [[0, 0], [1, 0]]]);
      expect(draw({ gt: 'has', layers: ['has', 'has'] }, 1)).toEqual([[], []]);
      expect(draw({ gt: 'not', layers: ['has', 'not'] }, 0)).toEqual([[], [[0, 2]]]);
    });
    it('in words, and names for narrow places keep their end and stay different', () => {
      expect(C.wantWords({ gt: 'has', layers: ['has', 'not', undefined] }, '', ['A', 'B', 'C'])).toBe('GT and A, but not B');
      expect(C.wantWords({ gt: undefined, layers: [] }, 'none', [])).toBe('labels found by none of the models');
      const long = ['nightly_sparse_detection_temporal_ground_truth_loomy_lightweight', 'nightly_sparse_detection_temporal_ground_truth_loomy_full', 'nightly_short'], s = C.shortNames(long, 24);
      expect(s.every((/** @type {string} */ x) => x.length <= 24)).toBe(true);
      expect([s[0].endsWith('loomy_lightweight'), s[1].endsWith('loomy_full'), s[2]]).toEqual([true, true, 'nightly_short']);
      expect(C.shortNames(['x_a_very_long_name_of_a_model', 'y_a_very_long_name_of_a_model'], 12)).toEqual(['x_a_very_long_name_of_a_model', 'y_a_very_long_name_of_a_model']);
    });
    it('the section: a number reports its group, a listed object its place', () => {
      /** @type {any[]} */ const said = [];
      const s = C.createFound({ group: (/** @type {string} */ g) => said.push(g), clear: () => said.push('clear'), go: (/** @type {number} */ k) => said.push(k) });
      s.render({ free: false, objects: all, group: 'none', picked: C.pickObjects(all, { gt: undefined, layers: [] }, 'none'), event: -1 });
      expect([...s.el.querySelectorAll('.rl-group')].map((x) => x.textContent)).toEqual(['1by all', '1by some', '2by none']);
      s.el.querySelector('.rl-found-list button').click();
      s.el.querySelector('.rl-group').click();
      s.el.querySelector('.rl-head button').click();
      expect(said).toEqual([0, 'all', 'clear']);
    });
  });

  describe('result layers: the table of the models', () => {
    it('one line per model with its numbers; they change while a slider is held, and the slider stays', () => {
      const infos = [...INFOS.map((i, k) => ({ ...i, slot: k, line: 'solid', score_floor: 0.1, limits: {} })), { id: 'C', name: 'C', family: 'fc', slot: 2, line: 'solid', score_floor: 0.1, limits: {}, release_score: 0.5 }];
      const st = { on: false, shown: { fa: true, fb: true, fc: true }, limits: /** @type {Record<string, number>} */ ({}), solo: '', distance: 2, scope: 'own' };
      let now = ev, asked = 0;
      const p = new P.LayersPanel(/** @type {any} */ ({ st, color: () => '#f00', line: () => 'solid', base: '', gtShown: () => true, recording: () => 'r', analysed: () => [0, 1], analyse: () => { asked++; }, together: () => [],
        env: () => ({ infos, all: infos, absent: 0, set, ev: now, mask: 3, frame: 0, solo: -1, state: 'ready', message: '', sel: null, rec: null, labelBox: () => null }),
        limit: (/** @type {string} */ k, /** @type {number} */ v) => { st.limits[k] = v; now = L.evaluate(set, [v, 0.5]); p.renderTable(); } }));
      try {
        p.render();
        const line = (/** @type {string} */ id) => [...p.rowOf(id).querySelectorAll('.rl-n')].map((/** @type {any} */ x) => x.textContent);
        expect(p.list.querySelectorAll('.rl-row').length).toBe(4);                        // GT, A, B and C, which is not matched at this distance
        expect(line('A').slice(1)).toEqual(['2', '2']);                                   // both bikes missed, two boxes without a label
        expect([line('C'), p.rowOf('C').querySelector('.rl-no').textContent, p.rowOf('C').querySelector('.rl-tag').textContent]).toEqual([['–', '–', '–'], '3', 'not at 2 m']);
        p.rowOf('A').querySelector('.btn-icon').click();
        const slider = p.rowOf('A').querySelector('input[type=range]');
        slider.value = '0.85';
        slider.dispatchEvent(new Event('input'));
        expect(line('A').slice(1)).toEqual(['2', '0']);                                   // its false boxes have 0.8
        expect([p.rowOf('A').querySelector('input[type=range]') === slider, p.rowOf('A').querySelector('.rl-tag').textContent]).toEqual([true, '≥ 0.85']);
        p.renderList();
        expect(line('A').slice(1)).toEqual(['2', '0']);
        const go = p.table.querySelector('.rl-analyse');
        go.click();
        expect([go.textContent, asked]).toEqual(['Analyse 1 and 2 in all sequences', 1]);
      } finally { p.destroy(); }
    });
  });

  describe('views are drawn again after a loss', () => {
    it('one canvas that comes back redraws all; not after the view is gone; a broken view stops nobody', async () => {
      const a = document.createElement('canvas'), b = document.createElement('canvas'), wait = () => new Promise((r) => setTimeout(r, 150));
      let n = 0;
      const offB = R.keepDrawn(b, () => { throw new Error('test: broken view'); }), offA = R.keepDrawn(a, () => { n++; });
      b.dispatchEvent(new Event('contextrestored'));
      await wait();
      expect(n).toBe(1);
      offA(); offB();
      a.dispatchEvent(new Event('contextrestored'));
      await wait();
      expect(n).toBe(1);
    });
  });

  describe('subclasses of an old import', () => {
    it('are recognised by name, and the button matches the run again', async () => {
      expect(['unknown_4', 'unknown_5', 'unknown_11', 'unknown_12', 'Bicycle'].map(F.isSubclass)).toEqual([false, true, true, false, false]);
      /** @type {any[]} */ const sent = [];
      let done = 0;
      const f = F.createSubclassFix({ api: { post: async (/** @type {string} */ p, /** @type {any} */ b) => { sent.push([p, b]); return { state: 'done' }; } }, signal: new AbortController().signal, done: () => { done++; } });
      f.show([{ id: 'm1', name: 'A' }]);
      expect(f.el.hidden).toBe(false);
      f.el.querySelector('button').click();
      await new Promise((r) => setTimeout(r, 20));
      expect(sent).toEqual([['metrics/match', { match_set_id: 'm1' }]]);
      expect([done, f.el.hidden]).toEqual([1, true]);
    });
  });
}
