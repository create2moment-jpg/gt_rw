// @ts-check
/** The tab table (tabs/registry.js): which tabs have a frame, and what the sidebar shows in user and developer mode. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const R = await import(base + 'js/tabs/registry.js');

  describe('registry.frames', () => {
    it('pages about runs, stores and settings have no frame; views of one frame do', () => {
      for (const id of ['launcher', 'performance', 'debug_runs', 'gt_quality', 'scorecard', 'overview', 'cohorts', 'scenarios', 'storage', 'docs', 'settings', 'solution', 'resources', 'diagnostics', 'sessions', 'training', 'mf_bridge']) expect(R.usesFrames(id)).toBe(false);
      for (const id of ['detections', 'player', 'compare', 'investigation', 'queries', 'featuremaps']) expect(R.usesFrames(id)).toBe(true);
    });
    it('a tab that is not in the table (a plugin) keeps the frame controls', () => {
      expect(R.usesFrames('some_plugin_tab')).toBe(true);
    });
  });

  describe('registry.navigation', () => {
    const ids = (/** @type {any[]} */ groups) => groups.flatMap((g) => g.tabs.map((/** @type {any} */ t) => t.id));
    it('user mode: the daily path in its sections, every other tab in one last section', () => {
      const groups = R.navSections(false);
      expect(groups[groups.length - 1].section.label).toBe('More tools');
      expect(ids(groups.slice(0, -1)).join()).toBe('launcher,performance,debug_runs,scorecard,cohorts,scenarios,overview,detections,player,gt_quality,docs,settings,storage');
      expect([...ids(groups)].sort().join()).toBe(R.TABS.map((/** @type {any} */ t) => t.id).sort().join());     // nothing is lost
    });
    it('developer mode: the sections as before, with the Scorecard first in the results', () => {
      const groups = R.navSections(true);
      expect(groups.some((/** @type {any} */ g) => g.section.id === 'more')).toBe(false);
      expect(ids(groups).length).toBe(R.TABS.length);
      expect(groups.find((/** @type {any} */ g) => g.section.id === 'results').tabs.slice(0, 3).map((/** @type {any} */ t) => t.id).join()).toBe('scorecard,cohorts,scenarios');
      expect(R.tabDef('cohorts').label).toBe('Weak spots & queries');
    });
    it('a plugin tab is listed under More tools in user mode', () => {
      R.TABS.push({ id: 'some_plugin_tab', section: 'model', label: 'P', short: 'PP', key: '', title: 'P', load: async () => ({ mount: () => ({ unmount() {} }) }) });
      try {
        const groups = R.navSections(false);
        expect(groups[groups.length - 1].tabs.some((/** @type {any} */ t) => t.id === 'some_plugin_tab')).toBe(true);
      } finally { R.TABS.pop(); }
    });
    it('a browser with nothing chosen starts on the sensor state only when the store has a matched model', async () => {
      const C = await import(base + 'js/tabs/ext/cohorts.js');
      const api = (/** @type {() => Promise<any>} */ get) => /** @type {any} */ ({ get });
      const s = new AbortController().signal;
      expect(await C.defaultSource(api(async () => ({ match_sets: [{}] })), s)).toBe('sensor_state');
      expect(await C.defaultSource(api(async () => ({ match_sets: [] })), s)).toBe('evidence');
      expect(await C.defaultSource(api(async () => { throw new Error('404'); }), s)).toBe('evidence');
    });
  });

  describe('empty pages lead on', () => {
    const ctx = () => {
      const tabs = {}, went = [];
      return { went, tabs, ctx: /** @type {any} */ ({ tabState: (/** @type {string} */ id) => (tabs[id] ||= {}), navigate: (/** @type {string} */ t) => went.push(t) }) };
    };
    it('says what is missing and every button lands where it says, without a command line in user mode', async () => {
      const S = await import(base + 'js/tabs/_shared.js');
      for (const [what, title, label, tab, command] of [['capture', 'No capture yet', 'Evaluate a checkpoint', 'launcher', 'eval_capture'], ['second-capture', 'Choose a second capture', 'Evaluate a checkpoint', 'launcher', 'eval_capture'],
        ['playback', 'Nothing to play yet', 'Build scene facts', 'launcher', 'scene_facts'], ['playback', 'Nothing to play yet', 'Set the folders', 'settings', undefined]]) {
        const f = ctx(), el = S.nextEmpty(f.ctx, what);
        expect(el.textContent).toContain(title);
        expect(/top bar|mock=1|py -3/.test(el.textContent)).toBe(false);
        [...el.querySelectorAll('button')].find((b) => b.textContent === label).click();
        expect([f.went.join(), (f.tabs.launcher || {}).command].join()).toBe([tab, command].join());
      }
      const evidence = S.nextEmpty(ctx().ctx, 'evidence');
      expect(evidence.textContent).toContain('It is made from captures.');
    });
  });

  describe('a remembered run without any run', () => {
    it('is cleared when the list was read and is empty, never when it could not be read', async () => {
      const N = await import(base + 'js/core/nav_valid.js');
      expect(N.emptyRunsPatch({ run: 'original.train', runB: null, seq: 's' }, true)).toEqual({ run: null, runB: null, seq: null });
      expect(N.emptyRunsPatch({ run: 'x', runB: null, seq: null }, false)).toBeNull();
      expect(N.emptyRunsPatch({ run: null, runB: null, seq: null }, true)).toBeNull();
    });
  });
}
