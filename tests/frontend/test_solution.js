// @ts-check
/** Solution page (tabs/ext/solution.js): pure logic, the page against a scripted backend, and the Compare warning for different configurations. */
import { describe, it, expect } from './runner.js';

const DOC = () => ({
  active: 'demo', active_env: null, user_dir: '/home/u/solutions', hash: 'abcdef0123', overridden: ['eval.score_thr'],
  solutions: [
    { id: 'demo', origin: 'shipped', plugin: null, error: null, title: 'Demo', description: 'd', plugins: [], keys: 2 },
    { id: 'own', origin: 'user', plugin: null, error: null, title: 'Own', description: '', plugins: [], keys: 1 },
    { id: 'bad', origin: 'user', plugin: null, error: 'not valid TOML', title: 'bad', description: '', plugins: [], keys: 0 }],
  plugins: [
    { id: 'kernel.workbench', origin: 'builtin', state: 'active', reason: null, usable: true, required: true, version: '1.0.0', description: 'core' },
    { id: 'app.aeb', origin: 'builtin', state: 'active', reason: null, usable: true, required: false, version: '1.0.0', description: 'AEB' },
    { id: 'x.bad', origin: 'local', state: 'error', reason: 'boom', usable: false }],
  config: [
    { plugin: 'app.aeb', key: 'aeb.vehicle_classes', label: 'Vehicle classes', value: ['car'], source: 'solution' },
    { plugin: 'task.det3d', key: 'eval.score_thr', label: 'Score', value: 0.3, source: 'default' }],
  problems: [
    { id: 'plugin:x.bad', message: 'Plugin x.bad: boom', severity: 'error', fix: { label: 'Switch it off', tab: null } },
    { id: 'plugin:k', message: 'k is broken', severity: 'error', fix: { label: 'Open Diagnostics', tab: 'diagnostics' } }],
});

export async function register(base) {
  const L = await import(base + 'js/tabs/ext/solution_logic.js');
  const S = await import(base + 'js/tabs/ext/solution.js');
  const { compareWarning } = await import(base + 'js/tabs/compare.js');
  const P = await import(base + 'js/core/profile.js');

  /** The page with a backend that records what it is asked. */
  async function page(doc = DOC()) {
    /** @type {any[]} */ const calls = [];
    /** @type {string[]} */ const nav = [];
    /** @type {Record<string, any>} */ const tabs = {};
    const root = document.createElement('div');
    document.body.append(root);                                          // a detached checkbox fires no change event
    const ctx = {
      tabState: (/** @type {string} */ t) => (tabs[t] = tabs[t] || {}), navigate: (/** @type {string} */ t) => nav.push(t),
      client: { _send: async (/** @type {string} */ m, /** @type {string} */ path, /** @type {any} */ _q, /** @type {any} */ body) => { calls.push([m, path, body]); return doc; } },
    };
    const inst = S.mount(root, /** @type {any} */ (ctx));
    await new Promise((r) => { setTimeout(r, 0); });
    return { root, calls, nav, tabs, inst: { unmount() { inst.unmount(); root.remove(); } } };
  }
  const tick = () => new Promise((r) => { setTimeout(r, 20); });

  describe('Solution page: logic', () => {
    it('makes a file id from a title', () => {
      expect(L.idFromTitle('My 2nd Set-up!')).toBe('my_2nd_set_up');
      expect(L.idFromTitle('  42 Ärger ')).toBe('rger');
      expect(L.idFromTitle('!!')).toBe('');
      expect(/^[a-z][a-z0-9_]{0,47}$/.test(L.idFromTitle('x'.repeat(47) + ' yz'))).toBe(true);
    });
    it('groups settings by plugin, filters defaults and searches', () => {
      const c = DOC().config;
      expect(L.configGroups(c, { changed: true }).map((/** @type {any} */ g) => g.plugin)).toEqual(['app.aeb']);
      expect(L.configGroups(c, {}).length).toBe(2);
      expect(L.configGroups(c, { q: 'SCORE' })[0].rows[0].key).toBe('eval.score_thr');
    });
    it('says values, sources and states in words, trouble first', () => {
      expect([L.valueText(true), L.valueText([]), L.valueText(['a', 'b']), L.valueText(''), L.valueText(0)]).toEqual(['on', '(empty list)', 'a, b', '(empty)', '0']);
      expect(L.sourceLabel('user')).toBe('your setting');
      expect(L.sortPlugins(DOC().plugins).map((/** @type {any} */ p) => p.id)).toEqual(['x.bad', 'app.aeb', 'kernel.workbench']);
    });
  });

  describe('Solution page: DOM', () => {
    it('lists solutions, plugins, problems and the configuration', async () => {
      const { root, inst } = await page();
      expect(root.querySelectorAll('.sol-item').length).toBe(3);            // none + two usable ones
      expect(/** @type {any} */ (root.querySelector('[data-solution="demo"] input')).checked).toBe(true);
      expect(root.querySelectorAll('.sx-switch:disabled').length).toBe(1);   // the required plugin
      expect(root.textContent).toContain('aeb.vehicle_classes');
      expect(root.querySelectorAll('[data-problem] button').length).toBe(2);
      inst.unmount();
    });
    it('a fix button sends only the id of the problem, or opens the tab', async () => {
      const { root, calls, nav, inst } = await page();
      const [fix, open] = /** @type {any} */ (root.querySelectorAll('[data-problem] button'));
      open.click();
      expect(nav).toEqual(['diagnostics']);
      fix.click();
      await tick();
      expect(calls.find((c) => c[0] === 'POST')).toEqual(['POST', '/api/x/solution/fix', { problem: 'plugin:x.bad' }]);
      inst.unmount();
    });
    it('switches a plugin and chooses a solution', async () => {
      const { root, calls, inst } = await page();
      /** @type {any} */ (root.querySelector('[aria-label="Plugin app.aeb"]')).click();
      await tick();
      /** @type {any} */ (root.querySelector('[data-solution="own"] input')).click();
      await tick();
      expect(calls.filter((c) => c[0] === 'POST')).toEqual([
        ['POST', '/api/x/solution/plugin', { id: 'app.aeb', on: false }], ['POST', '/api/x/solution/activate', { id: 'own' }]]);
      inst.unmount();
    });
    it('cannot choose a solution that the environment fixes', async () => {
      const { root, inst } = await page({ ...DOC(), active_env: /** @type {any} */ ('GTWB_SOLUTION_ACTIVE') });
      expect(Array.from(root.querySelectorAll('.sol-item input')).every((x) => /** @type {any} */ (x).disabled)).toBe(true);
      expect(root.textContent).toContain('GTWB_SOLUTION_ACTIVE');
      inst.unmount();
    });
  });

  describe('Compare: runs started with different settings', () => {
    const rec = (/** @type {any} */ values, /** @type {any} */ plugins, /** @type {string} */ hash) => P.parseRunConfig({ solution: null, values, plugins, hash });
    it('names the keys and plugins that differ', () => {
      const a = rec({ 'eval.score_thr': 0.3, x: [1] }, { 'app.aeb': '1.0.0' }, 'a');
      const b = rec({ 'eval.score_thr': 0.4, x: [1] }, {}, 'b');
      expect(P.runConfigDiff(a, b)).toEqual(['eval.score_thr', 'plugin app.aeb']);
      const w = compareWarning(/** @type {any} */ ({ runConfig: a }), /** @type {any} */ ({ runConfig: b }));
      expect(w).toContain('eval.score_thr, plugin app.aeb');
    });
    it('is silent for equal settings, another solution name with the same values, and runs without the record', () => {
      const a = rec({ x: 1 }, {}, 'a');
      expect(P.runConfigDiff(a, rec({ x: 1 }, {}, 'b'))).toEqual([]);
      expect(P.runConfigDiff(a, null)).toEqual([]);
      expect(P.parseRunConfig(undefined)).toBeNull();
      expect(P.parseRunConfig({ hash: 'a', values: [], plugins: {} })).toBeNull();
    });
  });
}
