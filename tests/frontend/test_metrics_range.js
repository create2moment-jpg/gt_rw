// @ts-check
/** The evaluation range beside a result (js/tabs/ext/metrics_range.js): what it says for one and two runs, and the way to set it. */
import { describe, it, expect } from './runner.js';

const known = (/** @type {number} */ m, o = {}) => ({ evaluation_range: { state: 'known', match_set: { all_m: m, by_class: {} }, noted: { all_m: m, by_class: {} }, text: `${m} m`, source: 'set', to_compare: false, labels_outside: 3, boxes_outside: 5, ...o } });
const UNKNOWN = { evaluation_range: { state: 'unknown', match_set: null, noted: null, text: '', labels_outside: 0, boxes_outside: 0 } };
const STALE = { evaluation_range: { state: 'match_again', match_set: null, noted: { all_m: 80, by_class: {} }, text: '', labels_outside: 0, boxes_outside: 0 } };

/** @param {string} base */
export async function register(base) {
  const R = await import(base + 'js/tabs/ext/metrics_range.js');
  const L = await import(base + 'js/tabs/ext/metrics_logic.js');

  describe('evaluation range: the words', () => {
    it('one number, a class of its own, nothing known', () => {
      expect([R.rangeWords({ all_m: 100, by_class: {} }), R.rangeWords({ all_m: 100, by_class: { Pedestrian: 60 } }), R.rangeWords(null)]).toEqual(['100 m', '100 m (Pedestrian 60 m)', 'not known']);
      const grid = { x_min: -96, x_max: 192, y_min: -48, y_max: 48 };
      expect([100, 60, 40].map((m) => R.rangeWords({ all_m: m, by_class: {}, grid }))).toEqual(['100 m, x -96 to 192 m, 48 m to each side', '60 m, 48 m to each side', '40 m']);
    });
    it('one run: known, unknown, set but not used yet', () => {
      const say = (/** @type {any} */ r) => { const [x] = R.rangeItems([r]); return [x.text, x.warn, x.ask]; };
      expect(say(known(100))).toEqual(['judged within 100 m · 3 objects out of range, not counted', false, 'change']);
      expect(say(known(100, { labels_outside: 0 }))[0]).toBe('judged within 100 m');
      expect(say(UNKNOWN)).toEqual(['evaluation range unknown', true, 'set']);
      expect(say(STALE)).toEqual(['range 80 m not in the numbers yet', true, 'again']);
      expect(R.rangeItems([known(100)])[0].title).toContain('3 objects and 5 boxes');
    });
    it('two runs: one item when they agree, also when one was matched again only to compare them', () => {
      expect(R.rangeItems([known(100), known(100)]).map((/** @type {any} */ x) => x.text)).toEqual(['judged within 100 m']);
      const items = R.rangeItems([known(40, { to_compare: true, noted: { all_m: 100, by_class: {} } }), known(40)]);
      expect(items.map((/** @type {any} */ x) => [x.text, x.ask])).toEqual([['both judged within 40 m, to compare them', 'none']]);
      expect(items[0].title).toBe('A alone is judged within 100 m.');
    });
    it('ignore areas: left out, or the run must be matched again', () => {
      const has = (/** @type {boolean} */ left_out, labels = 2, boxes = 3) => ({ ...known(100), ignore_areas: { left_out, labels, boxes } });
      const say = (/** @type {any[]} */ runs) => R.rangeItems(runs).map((/** @type {any} */ x) => [x.run, x.text, x.ask]);
      expect(say([has(true)])).toEqual([[0, 'ignore areas left out', 'none'], [0, 'judged within 100 m · 3 objects out of range, not counted', 'change']]);
      expect(say([has(true, 0, 0)])).toEqual([[0, 'judged within 100 m · 3 objects out of range, not counted', 'change']]);
      expect(say([has(false)])[0]).toEqual([0, 'ignore areas still count', 'again']);
      expect(say([has(true), has(false)])[0]).toEqual([1, 'B: ignore areas still count', 'again']);
      const r = L.refusal({ code: 'areas_differ', message: 'long', details: { match: [{ index: 1, match_set_id: 'm2' }] } }, '');
      expect(r.message).toContain('run B was matched before ignore areas'); expect(r.steps).toEqual([{ label: 'Match run B again', do: 'match', value: { match_set_id: 'm2' } }]);
    });
    it('a page without the form matches again itself, when it can', () => {
      const el = document.createElement('div'), sent = /** @type {any[]} */ ([]), runs = [{ ...known(100), ignore_areas: { left_out: false, labels: 0, boxes: 0 } }];
      el.append(...R.rangeLine({ runs }, { match: () => { sent.push('match'); }, again: (/** @type {number} */ i) => { sent.push(i); } }));
      /** @type {HTMLElement} */ (el.querySelector('button')).click();
      expect(sent).toEqual([0]);
    });
    it('an answer of an older module says nothing', () => { expect(R.rangeItems([{ run_name: 'A' }])).toEqual([]); });
    it('the notes do not repeat the line, but keep what two different ranges mean', () => {
      const messages = ['evaluation range unknown: labels far away count as missed', 'run A: judged within 100 m of the car', 'something else'].map((text) => ({ text }));
      expect(L.notes({ messages })).toEqual(['something else']);
    });
    it('different ranges: no numbers, both values, and a button per run that must be matched', () => {
      const range = { all_m: 40, by_class: { Pedestrian: 25 } };
      const r = L.refusal({ code: 'ranges_differ', message: 'long, with commands', details: { range, range_text: '40 m (Pedestrian 25 m)', ranges: ['100 m', '40 m'], match: [{ index: 0, match_set_id: 'm1' }] } }, '');
      expect(r.message).toContain('run A: 100 m, run B: 40 m');
      expect(r.steps).toEqual([{ label: 'Match run A within 40 m (Pedestrian 25 m)', do: 'match', value: { match_set_id: 'm1', to_compare: true, evaluation_range: range } }]);
    });
  });

  describe('evaluation range: setting it', () => {
    /** @param {any[]} runs @param {boolean} [own] */
    function line(runs, own = true) {
      /** @type {any[]} */ const sent = [];
      const el = document.createElement('div');
      const range = (/** @type {number | null} */ m, /** @type {number} */ run) => { sent.push([m, run]); };
      el.append(...R.rangeLine({ runs }, { match: () => { sent.push('match'); }, ...(own ? { range } : {}) }));
      document.body.append(el);
      const press = (/** @type {string} */ t) => /** @type {HTMLElement} */ ([...el.querySelectorAll('button')].find((b) => b.textContent === t)).click();
      return { el, sent, press };
    }
    it('unknown: the form sends the metres for this run', () => {
      const { el, sent, press } = line([known(100), UNKNOWN]);
      try {
        press('Set the evaluation range');
        const input = /** @type {HTMLInputElement} */ (el.querySelector('input'));
        input.value = '80';
        press('Match again (no GPU)');
        expect(sent).toEqual([[80, 1]]);
      } finally { el.remove(); }
    });
    it('ranges per class: the form shows them and says that one number replaces them, before anything is sent', () => {
      const own = { all_m: 100, by_class: { Pedestrian: 60 } }, a = line([known(100, { match_set: own, noted: own })]), b = line([known(100)]);
      try {
        a.press('change'); b.press('change');
        expect(a.el.textContent).toContain('replaces the ranges per class used now, 100 m (Pedestrian 60 m)');
        expect([b.el.textContent.includes('replaces'), a.sent.length]).toEqual([false, 0]);
        b.press('Cancel');
      } finally { a.el.remove(); b.el.remove(); }
    });
    it('empty and zero send nothing, and Cancel brings the line back', () => {
      const { el, sent, press } = line([UNKNOWN]);
      try {
        press('Set the evaluation range');
        press('Match again (no GPU)');
        /** @type {HTMLInputElement} */ (el.querySelector('input')).value = '0';
        press('Match again (no GPU)');
        expect(sent).toEqual([]);
        press('Cancel');
        expect(el.textContent).toContain('evaluation range unknown');
      } finally { el.remove(); }
    });
    it('a card that is drawn again keeps the open form and what was typed', () => {
      const run = { ...UNKNOWN, match_set_id: 'm9' }, a = line([run]);
      a.press('Set the evaluation range');
      const typed = /** @type {HTMLInputElement} */ (a.el.querySelector('input'));
      typed.value = '75'; typed.dispatchEvent(new Event('input'));
      a.el.remove();
      const other = line([{ ...UNKNOWN, match_set_id: 'm8' }]), again = line([run]);
      try {
        expect(other.el.querySelector('input')).toBeNull();
        expect(/** @type {HTMLInputElement} */ (again.el.querySelector('input')).value).toBe('75');
        again.press('Match again (no GPU)');
        expect([again.sent, again.el.querySelector('input')]).toEqual([[[75, 0]], null]);
      } finally { other.el.remove(); again.el.remove(); }
    });
    it('set but not used: one click; a page without a matching of its own opens the one that has it', () => {
      const a = line([STALE]), b = line([UNKNOWN], false);
      try {
        a.press('Match again'); b.press('Set the evaluation range');
        expect([a.sent, b.sent]).toEqual([[[null, 0]], ['match']]);
      } finally { a.el.remove(); b.el.remove(); }
    });
  });
}
