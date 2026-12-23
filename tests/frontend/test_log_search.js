// @ts-check
/** Search in a growing log (js/tabs/ext/log_search.js) and the closing words of a scene facts log. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const S = await import(base + 'js/tabs/ext/log_search.js');
  const F = await import(base + 'js/tabs/ext/scene_facts_logic.js');
  const line = (/** @type {string} */ t) => { const e = document.createElement('span'); e.className = 'll'; e.textContent = `${t}\n`; return e; };
  const setup = (/** @type {string[]} */ texts, /** @type {any} */ state = {}, cut = false) => {
    const pre = document.createElement('pre'), ended = { n: 0 };
    pre.append(...texts.map(line));
    document.body.append(pre);
    const s = S.createLogSearch({ pre, state, cut: () => cut, onClear: () => { ended.n++; } });
    document.body.append(s.el);
    const input = /** @type {HTMLInputElement} */ (s.el.querySelector('input'));
    return { pre, s, input, ended, count: () => s.el.querySelector('.lc-ls-n').textContent, cur: () => (pre.querySelector('.cur') || { textContent: '' }).textContent.trim(),
      type: (/** @type {string} */ t) => { input.value = t; input.dispatchEvent(new Event('input')); },
      key: (/** @type {string} */ key, shiftKey = false) => { const e = new KeyboardEvent('keydown', { key, shiftKey, bubbles: true, cancelable: true }); input.dispatchEvent(e); return e; },
      end: () => { pre.remove(); s.el.remove(); } };
  };

  describe('log search', () => {
    it('finds plain text in any case, never as a pattern', () => {
      expect(S.findRanges('Error: a.b error', 'error')).toEqual([[0, 5], [11, 16]]);
      expect(S.findRanges('axb', 'a.b').length).toBe(0);
      expect(S.findRanges('x', '  ').length).toBe(0);
    });
    it('steps round the ends', () => {
      expect([S.stepTo(-1, 1, 3), S.stepTo(-1, -1, 3), S.stepTo(2, 1, 3), S.stepTo(0, -1, 3), S.stepTo(0, 1, 0)]).toEqual([0, 2, 0, 2, -1]);
    });
    it('marks, counts and steps; the text of the log stays the same; Esc ends the search', () => {
      const t = setup(['one <b>', 'two', 'ONE more']), before = t.pre.textContent;
      t.type('one');
      expect(t.count()).toBe('1 of 2');
      expect(t.pre.querySelectorAll('mark').length).toBe(2);
      expect(t.pre.textContent).toBe(before);
      t.key('Enter'); expect(t.cur()).toBe('ONE more');
      t.key('Enter'); expect(t.cur()).toBe('one <b>');
      t.key('Enter', true); expect(t.cur()).toBe('ONE more');
      expect(t.s.active()).toBe(true);
      const e = t.key('Escape');
      expect(e.defaultPrevented).toBe(true);
      expect(`${t.pre.querySelectorAll('mark, .hit, .cur').length}|${t.s.active()}|${t.ended.n}`).toBe('0|false|1');
      expect(t.pre.textContent).toBe(before);
      t.end();
    });
    it('new lines are searched too and the current match stays; dropped lines are forgotten', () => {
      const t = setup(['a hit', 'b hit']);
      t.type('hit'); t.key('Enter');
      const more = [line('c hit'), line('nothing')];
      t.pre.append(...more);
      /** @type {Element} */ (t.pre.firstElementChild).remove();
      t.s.add(more);
      expect(`${t.count()}|${t.cur()}`).toBe('1 of 2|b hit');
      t.end();
    });
    it('the same log drawn again keeps the place; another log starts anew', () => {
      const t = setup(['a hit', 'b hit']);
      t.type('hit'); t.key('Enter');
      const again = () => { const l = ['a hit', 'b hit'].map(line); t.pre.replaceChildren(); return l; };
      let l = again(); t.s.reset(true); t.pre.append(...l); t.s.add(l);
      expect(t.cur()).toBe('b hit');
      l = again(); t.s.reset(); t.pre.append(...l); t.s.add(l);
      expect(t.count()).toBe('2');
      t.key('Enter'); expect(t.cur()).toBe('a hit');
      t.end();
    });
    it('no match says whether older lines are missing; only matches is a class on the log', () => {
      const t = setup(['a'], {}, true);
      t.type('zzz'); expect(t.count()).toBe('none in the lines shown');
      const box = /** @type {HTMLInputElement} */ (t.s.el.querySelector('input[type=checkbox]'));
      box.checked = true; box.dispatchEvent(new Event('change'));
      expect(t.pre.classList.contains('only-hits')).toBe(true);
      t.type(''); expect(t.pre.classList.contains('only-hits')).toBe(false);
      t.end();
    });
  });

  describe('scene facts: what came out', () => {
    it('sequences and objects in words, the last ones of the log', () => {
      expect(F.factsDone('x\n01 sequences done: 4 of 5\n01 labelled objects in the store: 5849 in 304 frames\n')).toBe('4 of 5 sequences · 5849 labelled objects');
      expect(F.factsDone('sequences done: 5 of 5')).toBe('5 of 5 sequences');
      expect(F.factsDone('')).toBe('');
    });
  });
}
