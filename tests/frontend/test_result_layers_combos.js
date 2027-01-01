// @ts-check
/** Who has the object (js/tabs/ext/result_layers_combos.js), the filter of the views, the note about subclasses, and views that are drawn again. */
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
  const L = await import(base + 'js/tabs/ext/result_layers_logic.js'), C = await import(base + 'js/tabs/ext/result_layers_combos.js');
  const R = await import(base + 'js/core/redraw.js'), F = await import(base + 'js/tabs/ext/subclass_fix.js');
  const set = L.makeLayerSet(rec(), INFOS), ev = L.evaluate(set, [0.5, 0.5]), fam = (/** @type {any} */ i) => i.family;
  const all = C.combosOf(set, ev, 3, fam), by = Object.fromEntries(all.rows.map((/** @type {any} */ r) => [r.key, r.events.length]));

  describe('result layers: who has the object', () => {
    it('every label and every box without one is in exactly one combination', () => {
      expect(by).toEqual({ 'gt|fa=full|fb=full': 1, 'gt|fa=empty|fb=empty': 1, 'gt|fa=full|fb=empty': 1, 'gt|fa=empty|fb=other': 1, 'no|fa=full|fb=empty': 1, 'no|fa=full|fb=full': 1 });
      expect(all.rows.filter((/** @type {any} */ r) => r.gt).length).toBe(4);
    });
    it('ticked rows together: events in time order, objects by track, the way to one', () => {
      const p = C.pickCombos(all, ['gt|fa=empty|fb=empty', 'gt|fa=empty|fb=other']);
      expect(p.events.map((/** @type {any} */ e) => [e.frame, e.ref])).toEqual([[0, 1], [1, 3]]);
      expect(Array.from(p.perFrame)).toEqual([1, 1]);
      expect(p.objects.map((/** @type {any} */ o) => [o.cls, o.first, o.last, o.near, o.events.length])).toEqual([['bike', 0, 1, 28, 2]]);
      expect(C.eventOf(p, p.objects[0], 1)).toBe(1);
      expect(C.pickCombos(all, []).events.length).toBe(0);
    });
    it('one box for GT and each model: ticked has it, empty does not; all ticked is the overlap', () => {
      const fams = ['fa', 'fb'], n = (/** @type {boolean} */ gt, /** @type {boolean[]} */ has) => C.pickCombos(all, C.boxKeys(fams, gt, has)).events.length;
      expect([n(true, [true, true]), n(true, [true, false]), n(true, [false, true]), n(true, [false, false])]).toEqual([1, 1, 0, 2]);
      expect([n(false, [true, true]), n(false, [true, false]), n(false, [false, true]), n(false, [false, false])]).toEqual([1, 1, 0, 0]);
      for (const gt of [true, false]) for (const has of [[true, true], [true, false], [false, true], [false, false]]) expect(C.boxesOf(fams, C.boxKeys(fams, gt, has))).toEqual({ gt, has });
      expect(C.boxesOf(fams, ['gt|fa=empty|fb=other'])).toBe(null);
    });
    it('the views draw only the ticked objects, with the boxes of every model on them', () => {
      const draw = (/** @type {string} */ k, /** @type {number} */ f) => { const d = L.frameDraw(set, ev, 3, f, 'normal', { showHits: true, only: C.onlyOf(C.pickCombos(all, [k]), f) }); return [d.labels.map((/** @type {any} */ l) => l.label), d.boxes.map((/** @type {any} */ b) => [b.layer, b.box])]; };
      expect(draw('gt|fa=full|fb=full', 0)).toEqual([[0], [[0, 0], [1, 0]]]);
      expect(draw('gt|fa=full|fb=full', 1)).toEqual([[], []]);
      expect(draw('gt|fa=empty|fb=other', 1)[0]).toEqual([3]);
      expect(draw('gt|fa=empty|fb=other', 1)[1]).toEqual([[1, 1]]);
      expect(draw('no|fa=full|fb=empty', 0)).toEqual([[], [[0, 2]]]);
    });
    it('the section: a tick reports the row, a listed object its number', () => {
      /** @type {any[]} */ const said = [];
      const s = C.createCombos({ color: () => '#f00', ink: () => '#fff', pick: (/** @type {string[]} */ k) => said.push(k), go: (/** @type {number} */ n) => said.push(n) });
      const key = 'gt|fa=empty|fb=empty';
      document.body.append(s.el);                // a tick in an element outside of the page reports no change
      s.render({ set, combos: all, picks: [key], picked: C.pickCombos(all, [key]), event: -1, look: '' });
      expect(s.el.hidden).toBe(false);
      expect(s.el.querySelectorAll('tbody tr').length).toBe(6);
      expect(s.el.querySelectorAll('.rl-found-list button').length).toBe(1);
      s.el.querySelector('.rl-found-list button').click();
      s.el.querySelector('tbody tr:not(.on) td:last-child').click();
      s.el.remove();
      expect(said[0]).toBe(0);
      expect(said[1].length).toBe(2);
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
