// @ts-check
/** From which level on the log of a run shows its lines (js/tabs/ext/log_levels.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const V = await import(base + 'js/tabs/ext/log_levels.js');
  const S = await import(base + 'js/tabs/ext/log_search.js');
  const LOG = ['+ python run.py', '09:12:38 09:12:38 STATUS facts: building', '09:12:40 DEBUG evaluator | loading', '09:12:57 09:12:57 WARNING disk is slow',
    '09:13:00 Traceback (most recent call last):', '09:13:00   File "a.py", line 3, in main', "09:13:00 KeyError: 'x'", '09:13:01 summary written'];
  const line = (/** @type {string} */ t) => { const e = document.createElement('span'); e.className = 'll'; e.textContent = `${t}\n`; return e; };
  const setup = (/** @type {string[]} */ texts, /** @type {any} */ state = {}) => {
    const pre = document.createElement('pre');
    pre.className = 'lc-log';
    document.body.append(pre);
    const levels = V.createLogLevels({ pre, state, onChange: () => search.refresh() });
    const search = S.createLogSearch({ pre, state, cut: () => false, hides: levels.hides });
    document.body.append(levels.el, search.el);
    const add = (/** @type {string[]} */ more) => { const lines = more.map(line); pre.append(...lines); levels.add(lines); search.add(lines); };
    add(texts);
    const chip = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...levels.el.querySelectorAll('button')].find((b) => b.textContent.startsWith(t)));
    return { pre, levels, search, state, add, chip, shown: () => [...pre.children].filter((x) => !levels.hides(x)).length,
      end: () => { pre.remove(); levels.el.remove(); search.el.remove(); } };
  };

  describe('log levels', () => {
    it('a named level counts, else the words of the line; a traceback stays together', () => {
      let before = 'info';
      const got = LOG.map((l) => { before = V.logLevel(l, before); return before; });
      expect(got).toEqual(['debug', 'info', 'debug', 'warn', 'error', 'error', 'error', 'info']);
      expect(V.logLevel('2026-12-30 09:00:01,123 [INFO] 0 failed')).toBe('info');
      expect(V.logLevel('09:00:01 WARNING night_c000: failed: no memory (exit 137)')).toBe('error');
      expect(V.logLevel('09:00:01   resolved settings', 'info')).toBe('info');
      expect(V.logLevel('09:00:01 [heartbeat] still running: 30s')).toBe('info');
    });
    it('shows everything at first, then from the chosen level on, also for new lines', () => {
      const t = setup(LOG);
      expect(t.shown()).toBe(8);
      expect(`${t.chip('Warnings').textContent}|${t.chip('Errors').textContent}`).toBe('Warnings1|Errors3');
      t.chip('Info').click(); expect(t.shown()).toBe(6);
      t.chip('Warnings').click(); expect(t.shown()).toBe(4);
      t.chip('Errors').click(); expect(t.shown()).toBe(3);
      t.add(['09:14:00 plain', '09:14:01 ERROR late']);
      expect(t.shown()).toBe(4);
      expect(t.state.logLevel).toBe('error');
      expect(t.chip('Errors').getAttribute('aria-checked')).toBe('true');
      t.end();
    });
    it('says when nothing of that level is there, and forgets the old log', () => {
      const t = setup(['a', 'b'], { logLevel: 'error' });
      expect(t.levels.el.textContent).toContain('No errors in the lines loaded');
      t.add(['ERROR x']);
      expect(t.levels.el.textContent.includes('No errors')).toBe(false);
      t.pre.replaceChildren(); t.levels.reset();
      expect(t.chip('Errors').textContent).toBe('Errors0');
      t.end();
    });
    it('the search looks only at the lines shown', () => {
      const t = setup(['09:00:00 DEBUG disk a', '09:00:01 WARNING disk b'], { logQ: 'disk' });
      expect(t.pre.querySelectorAll('.hit').length).toBe(2);
      t.chip('Warnings').click();
      expect(t.pre.querySelectorAll('.hit').length).toBe(1);
      t.chip('Debug').click();
      expect(t.pre.querySelectorAll('.hit').length).toBe(2);
      t.end();
    });
    it('arrow keys move the choice; a jump to a hidden line shows all lines', () => {
      const t = setup(LOG, { logLevel: 'info' });
      t.chip('Info').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
      expect(t.state.logLevel).toBe('warn');
      t.levels.reveal(t.pre.children[4]); expect(t.state.logLevel).toBe('warn');
      t.levels.reveal(t.pre.children[1]); expect(t.state.logLevel).toBe('debug');
      t.end();
    });
  });
}
