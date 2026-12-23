// @ts-check
/** Settings > Paths & variables (settings_paths_logic.js) and user / developer mode (which commands Run Control lists). */
import { describe, it, expect } from './runner.js';

const CMDS = [
  { id: 'night', title: 'Overnight', daily: true, group: 'g', params: [] },
  { id: 'bench', title: 'Batch-size bench', daily: false, group: 'g', params: [] },
  { id: 'used', title: 'Used once', daily: false, last_at: 5, group: 'g', params: [] },
  { id: 'terminal', title: 'Run in a terminal', daily: false, used: true, group: 'g', params: [] },
  { id: 'old', title: 'Old preset', daily: true, hidden: true, group: 'g', params: [] },
];

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/settings_paths_logic.js');
  const C = await import(base + 'js/tabs/ext/launcher_calm_logic.js');
  const P = await import(base + 'js/tabs/ext/launcher_picker.js');
  const ids = (/** @type {any[]} */ cmds) => cmds.map((c) => c.id);

  describe('paths & variables', () => {
    it('a check has one of three badges', () => {
      expect(['found', 'missing', 'wrong'].map((state) => L.checkBadge({ state, text: '' }).label)).toEqual(['Found', 'Missing', 'Wrong']);
      expect([L.checkBadge({ state: 'missing', text: '' }, '').label, L.checkBadge({ state: 'missing', text: '' }, '/gone').label]).toEqual(['Not set', 'Missing']);
    });
    it('the bridge state is taken from its own status', () => {
      expect(L.mfCheck({ enabled: false }).state).toBe('missing');
      expect(L.mfCheck({ enabled: true, found: false, reason: 'no folder' })).toEqual({ state: 'missing', text: 'no folder' });
      expect(L.mfCheck({ enabled: true, found: true, available: true, runnable: true, needs_confirm: true, confirmed: false }).state).toBe('wrong');
      expect(L.mfCheck({ enabled: true, found: true, available: true, runnable: true }).state).toBe('found');
    });
    it('another store closes the results folder of one model only when it belongs elsewhere', async () => {
      const saved = async (/** @type {string} */ results) => {
        /** @type {any[]} */ const puts = [];
        const said = await L.saveStore(' /new ', { key: 'sensor_state.store_folder', put: async (/** @type {any} */ p) => puts.push(p), status: async () => ({ store: { results } }) });
        return [puts, !!said];
      };
      expect(await saved('other')).toEqual([[{ 'sensor_state.store_folder': '/new' }, { 'sensor_state.results_folder': '' }], true]);
      for (const r of ['same', 'unknown', '']) expect(await saved(r)).toEqual([[{ 'sensor_state.store_folder': '/new' }], false]);
    });
    it('search matches name, text, value and source; the losing places are named', () => {
      const rows = [{ name: 'NIGHT_DATA', help: 'dataset', value: '/d', source: 'shell', layers: [{ source: 'shell', value: '/d' }], own: false },
        { name: 'MY_X', help: 'own', value: '1', source: 'Settings', layers: [{ source: 'Settings', value: '1' }, { source: 'env.local.sh', value: '2' }], own: true }];
      expect(L.filterVariables(rows, 'night shell').map((r) => r.name)).toEqual(['NIGHT_DATA']);
      expect(L.filterVariables(rows, '').length).toBe(2);
      expect(L.losingText(rows[0])).toBe('');
      expect(L.losingText(rows[1])).toBe('Also set in env.local.sh (2)');
    });
    it('knows the log lines that mean the model project is wrong', () => {
      expect(L.needsProject('12:00 FAIL the reference project (evaluate.py) was not found (tried: /x): set it')).toBe(true);
      expect(L.needsProject('x.sh: set the reference path in Settings')).toBe(true);
      expect(L.needsProject('SafetyError: the reference path is not configured: set [reference] path in config/x')).toBe(true);
      expect(L.needsProject('SafetyError: configured reference path /a b does not exist here; set $X')).toBe(true);
      expect(L.needsProject('NIGHT_DATA is not a folder')).toBe(false);
    });
  });

  describe('user mode and developer mode', () => {
    it('user mode lists the daily commands and every command used before', () => {
      expect(ids(C.listedCommands(CMDS, false))).toEqual(['night', 'used', 'terminal']);
      expect(ids(C.listedCommands(CMDS, true))).toEqual(['night', 'bench', 'used', 'terminal']);
    });
    it('a command table without daily commands loses nothing', () => {
      expect(ids(C.listedCommands([CMDS[1]], false))).toEqual(['bench']);
    });
    it('a search finds the others and says what they are', () => {
      const picker = P.commandPicker({ commands: CMDS, current: '', choose: () => {}, close: null, developer: false });
      expect(picker.el.textContent.includes('Batch-size bench')).toBe(false);
      const search = /** @type {HTMLInputElement} */ (picker.el.querySelector('input'));
      search.value = 'batch';
      search.dispatchEvent(new Event('input'));
      expect(picker.el.querySelector('[data-command="bench"] .lc-tag')?.textContent).toBe('developer command');
    });
  });
}
