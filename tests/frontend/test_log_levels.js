// @ts-check
/** Which levels of the log of a run are shown (js/tabs/ext/log_levels.js). */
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
    it('the time of the program behind the time of the log is not shown twice', () => {
      expect(V.oneTime('09:12:38 09:12:37 DEBUG   batch   8')).toBe('09:12:38 DEBUG   batch   8');
      expect(V.oneTime('09:12:38 finished at 09:12:37')).toBe('09:12:38 finished at 09:12:37');
    });
    it('shows everything at first; every level is switched by itself, in any mix, also for new lines', () => {
      const t = setup(LOG);
      expect(t.shown()).toBe(8);
      expect(['Debug', 'Info', 'Warnings', 'Errors'].map((x) => t.chip(x).textContent)).toEqual(['Debug2', 'Info2', 'Warnings1', 'Errors3']);
      t.chip('Info').click(); t.chip('Warnings').click();   // debug and errors together
      expect(t.shown()).toBe(5);
      expect(t.state.logLevels).toEqual(['debug', 'error']);
      expect(['All', 'Debug', 'Info', 'Warnings', 'Errors'].map((x) => t.chip(x).getAttribute('aria-pressed'))).toEqual(['false', 'true', 'false', 'false', 'true']);
      expect(t.pre.className).toBe('lc-log no-info no-warn');   // tabs.css hides by these; this page has no stylesheet
      t.add(['09:14:00 plain', '09:14:01 ERROR late']);
      expect(t.shown()).toBe(6);
      t.chip('Info').click(); expect(t.shown()).toBe(9);
      t.chip('All').click(); expect(t.shown()).toBe(10);
      t.end();
    });
    it('a double-click shows only that level', () => {
      const t = setup(LOG), c = t.chip('Errors');
      c.click(); c.click(); c.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));   // as the browser sends it
      expect(t.state.logLevels).toEqual(['error']);
      expect(t.shown()).toBe(3);
      t.end();
    });
    it('says when nothing of these levels is there or all are off, and forgets the old log', () => {
      const t = setup(['a', 'b'], { logLevels: ['error'] });
      expect(t.levels.el.textContent).toContain('No such lines');
      t.add(['ERROR x']);
      expect(t.levels.el.textContent.includes('No such lines')).toBe(false);
      t.chip('Errors').click();
      expect(t.levels.el.textContent).toContain('Every level is off');
      t.pre.replaceChildren(); t.levels.reset();
      expect(t.chip('Errors').textContent).toBe('Errors0');
      t.end();
    });
    it('the search looks only at the lines shown', () => {
      const t = setup(['09:00:00 DEBUG disk a', '09:00:01 WARNING disk b'], { logQ: 'disk' });
      expect(t.pre.querySelectorAll('.hit').length).toBe(2);
      t.chip('Debug').click();
      expect(t.pre.querySelectorAll('.hit').length).toBe(1);
      t.chip('Debug').click();
      expect(t.pre.querySelectorAll('.hit').length).toBe(2);
      t.end();
    });
    it('a jump to a hidden line shows all lines, a jump to a line shown changes nothing', () => {
      const t = setup(LOG, { logLevels: ['error'] });
      t.levels.reveal(t.pre.children[4]); expect(t.state.logLevels).toEqual(['error']);
      t.levels.reveal(t.pre.children[1]); expect(t.shown()).toBe(8);
      t.end();
    });
  });
}
