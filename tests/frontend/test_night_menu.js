// @ts-check
/** The overnight runs in the run menu of the top bar (js/tabs/ext/night_menu.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/tabs/ext/night_menu.js');
  const night = (/** @type {string} */ name, /** @type {number} */ started, /** @type {any} */ o = {}) => ({ name, command: 'overnight', status: 'ok', exit_code: 0, started, ...o,
    facts: { mode: 'night', store: `/s_${name}`, data: '/d', split: 'TEST', run: 'night', config: 'config_a', ...(o.facts || {}) } });
  const names = (/** @type {any[]} */ rows) => M.nightEntries(rows).map((/** @type {any} */ e) => e.value).join();

  describe('night menu', () => {
    it('finished nights, newest first; not Tune, a running or a stopped one, or another command', () => {
      expect(names([night('a', 1), night('b', 3, { status: 'failed', exit_code: 1 }), night('c', 4, { facts: { mode: 'tune' } }), night('d', 5, { status: 'running', exit_code: null }),
        night('e', 6, { status: 'stopped', exit_code: null }), { name: 'x', command: 'capture', status: 'ok', started: 9 }])).toBe('night:b,night:a');
    });
    it('a night that was continued is one entry: the last start', () => {
      expect(names([night('a', 1, { facts: { store: '/s' } }), night('b', 2, { facts: { store: '/s' } })])).toBe('night:b');
    });
    it('says when and which config, and marks a rehearsal', () => {
      const [e] = M.nightEntries([night('a', 1000, { facts: { mode: 'rehearse' } })]);
      expect(/^\d{4}-\d\d-\d\d \d\d:\d\d · config_a · rehearsal$/.test(e.label)).toBe(true);
    });
    it('draws the menu only when the list changed; no Run Control = an empty list', async () => {
      let drawn = 0, rows = [night('a', 1)], broken = false;
      const api = { runs: async () => { if (broken) throw new Error('404'); return { runs: rows }; }, log: async () => ({ text: '' }) };
      const menu = M.createNightMenu(/** @type {any} */ ({ client: { base: '' } }), () => { drawn += 1; }, /** @type {any} */ (api));
      await menu.refresh(); await menu.refresh();
      expect(`${drawn}|${menu.options().length}|${menu.open('some_run')}`).toBe('1|1|false');
      broken = true;
      await menu.refresh();
      expect(`${drawn}|${menu.options().length}`).toBe('2|0');
    });
  });
}
