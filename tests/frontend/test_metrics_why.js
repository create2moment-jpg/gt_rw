// @ts-check
/**
 * "Why missed" in the finer form (js/tabs/ext/metrics_why*.js): the shaping of the answer of `why`, the card with the causes under the four groups,
 * a click on a part, the list of one cause on a fake backend, and the two largest causes in a weak spot row.
 */
import { describe, it, expect } from './runner.js';

const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} cond */
async function until(cond) {
  for (let i = 0; i < 300; i++) { if (cond()) return; await wait(10); }
  throw new Error(`did not happen: ${cond}`);
}

/** @param {any} o */
const cause = (o) => ({ step: 1, area: 'model', coarse: 'nothing', recordings: 2, share_all_same_class: 0.2, ratio: 1, next: 'Maybe look at it.', examples: [], ...o });
/** The part of the answer for the missed ones: 100 objects. */
function misses() {
  const causes = [
    cause({ id: 'score_low', title: 'Score too low', coarse: 'score', n: 30, share: 0.3, ratio: 2, share_all_same_class: 0.15 }),
    cause({ id: 'wrong_class', title: 'Wrong class', coarse: 'class', n: 10, share: 0.1, ratio: 1 }),
    cause({ id: 'hidden_from_camera', title: 'Hidden from the camera', coarse: 'nothing', area: 'sensor', n: 40, share: 0.4, ratio: 0.5, share_all_same_class: 0.8 }),
    cause({ id: 'lost_in_view', title: 'Lost while in view', coarse: 'nothing', area: 'tracking', n: 20, share: 0.2 }),
  ];
  return { total: 100, unknown: 3, outside: 0, all: 400, causes };
}
const falses = () => ({ total: 20, unknown: 0, outside: 0, all: 20, causes: [cause({ id: 'duplicate', title: 'Duplicate', n: 12, share: 0.6 }), cause({ id: 'unexplained', title: 'Cannot be said', area: 'unknown', n: 8, share: 0.4, ratio: null })] });
const doc = (/** @type {any} */ o = {}) => ({ kind: 'why', answers: [{ run: 0, misses: misses(), false: falses() }], catalogue: [{ id: 'score_low', title: 'Score too low', next: 'Maybe the limit is high.' }], coarse: { score: 'score too low' }, compare: null, list: null, ...o });

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/metrics_why_logic.js');
  const W = await import(base + 'js/tabs/ext/metrics_why.js');

  describe('why: shaping the answer', () => {
    it('the groups keep the order of the coarse bar, hold their causes largest first, and a group without a cause is left out', () => {
      const g = L.groupsOf(misses());
      expect(g.map((/** @type {any} */ x) => x.id)).toEqual(['score', 'class', 'nothing']);
      expect(g[2].n).toBe(60);
      expect(g[2].causes.map((/** @type {any} */ c) => c.id)).toEqual(['hidden_from_camera', 'lost_in_view']);
      expect(g.reduce((/** @type {number} */ s, /** @type {any} */ x) => s + x.share, 0)).toBeCloseTo(1, 9);
      expect(L.groupsOf({ total: 0, causes: [] })).toEqual([]);
    });
    it('what is special is said against all of the class, and nothing is said when it is about the same', () => {
      expect(L.special(misses().causes[0]).text).toContain('2 times as often as among all of the class (15 %)');
      expect(L.special(misses().causes[2]).level).toBe('less');
      expect(L.special(misses().causes[1]).level).toBe('same');
      expect(L.special({ share: 0.5, share_all_same_class: null, ratio: null })).toBeNull();
    });
    it('the finer answer of one run and kind, or nothing', () => {
      expect(L.fineOf(doc(), 0, 'misses').total).toBe(100);
      expect(L.fineOf(doc(), 1, 'misses')).toBeNull();
      expect(L.fineOf(null, 0, 'false')).toBeNull();
    });
    it('the request is the one of the numbers on screen, plus the cause to list', () => {
      const b = { text: 'x > 1', runs: ['m1'], score: null, distance: 2, label_kind: '' };
      expect(L.whyBody(b, 'c')).toEqual({ text: 'x > 1', runs: ['m1'], kind: 'both', score: null, distance: 2, label_kind: '', client: 'c' });
      expect(L.whyBody(b, 'c', 'score_low').list).toBe('score_low');
    });
    it('the two largest causes of a weak spot row are a line with their owner', () => {
      const r = { causes: [{ title: 'Hidden from the camera', share: 0.5, area: 'sensor' }, { title: 'Score too low', share: 0.25, area: 'model' }] };
      expect(L.causeLine(r)).toBe('Hidden from the camera 50 % (sensor), Score too low 25 % (model)');
      expect(L.causeLine({})).toBe('');
    });
    it('the change per cause leaves out what did not change', () => {
      const c = { compare: { misses: { causes: [{ id: 'a', change: 0 }, { id: 'b', change: -3 }] }, false: null } };
      expect(L.changeRows(c, 'misses').map((/** @type {any} */ r) => r.id)).toEqual(['b']);
      expect(L.changeRows(c, 'false')).toEqual([]);
    });
  });

  describe('why: the card', () => {
    /** @param {any} [o] */
    function card(o = {}) {
      /** @type {string[]} */ const picked = [];
      const el = W.fineCard({ fine: misses(), kind: 'misses', pick: (/** @type {string} */ id) => picked.push(id), ...o, on: (/** @type {string} */ id) => id === o.on });
      document.body.append(el);
      return { el, picked, done: () => el.remove() };
    }
    it('shows the four groups as the bar and the causes under them, each with count, share and who has to act', () => {
      const c = card();
      try {
        expect(c.el.querySelectorAll('.mx-why button').length).toBe(3);
        const rows = [...c.el.querySelectorAll('.mx-fine .cause')];
        expect(rows.length).toBe(4);
        expect(rows[2].textContent).toContain('Hidden from the camera');
        expect(rows[2].textContent).toContain('40 %');
        expect(rows[2].textContent).toContain('fix: sensor');
        expect(rows[0].textContent).toContain('fix: model');
        expect(c.el.textContent).toContain('3 objects with unknown membership are not in these numbers.');
      } finally { c.done(); }
    });
    it('a click on a group, a cause or a part of the bar says which', () => {
      const c = card();
      try {
        /** @type {HTMLElement} */ (c.el.querySelector('.mx-fine .grp')).click();
        /** @type {HTMLElement} */ (c.el.querySelectorAll('.mx-fine .cause')[2]).click();
        /** @type {HTMLElement} */ (c.el.querySelectorAll('.mx-why button')[1]).click();
        expect(c.picked).toEqual(['score', 'hidden_from_camera', 'class']);
      } finally { c.done(); }
    });
    it('the open cause shows its next step as a suggestion, and its group is lit in the bar', () => {
      const c = card({ on: 'lost_in_view' });
      try {
        expect(c.el.textContent).toContain('Maybe look at it.');
        expect(c.el.querySelectorAll('.mx-why button.on').length).toBe(1);
        expect(c.el.querySelector('.mx-why')?.classList.contains('pick')).toBe(true);
      } finally { c.done(); }
    });
    it('false boxes are one part per cause, and the unknown one is grey and says so', () => {
      const c = card({ fine: falses(), kind: 'false' });
      try {
        expect(c.el.querySelectorAll('.mx-why button').length).toBe(2);
        expect(c.el.textContent).toContain('Why boxes are false');
        expect(c.el.textContent).toContain('fix: cannot be said');
      } finally { c.done(); }
    });
    it('two runs are named, and the change is a table of what moved', () => {
      const c = card({ run: 'b' });
      const t = W.changeCard([{ title: 'Score too low', a: 5, b: 2, change: -3 }, { title: 'Wrong class', a: 1, b: 4, change: 3 }], 'What changed, by cause');
      try {
        expect(c.el.textContent).toContain('Why B missed');
        expect(t.textContent).toContain('−3');
        expect(t.textContent).toContain('+3');
      } finally { c.done(); }
    });
  });
}
