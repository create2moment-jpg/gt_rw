// @ts-check
/** "Build scene facts": the hand-over to Run Control, the next step after a run and "Open in player" (js/tabs/ext/scene_facts_logic.js, scene_facts_open.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const F = await import(base + 'js/tabs/ext/scene_facts_logic.js');
  const O = await import(base + 'js/tabs/ext/scene_facts_open.js');

  describe('scene_facts.logic', () => {
    it('fills the known folders into the form, chooses the command and keeps the mode on Check', () => {
      const state = /** @type {any} */ ({ values: { scene_facts: { FACTS_SEQUENCES: '5' } } });
      const put = F.applyToLauncher(state, { store: '/s', data: '/d', split: 'train' });
      expect(state.command).toBe('scene_facts');
      expect(state.touched.scene_facts).toBe(true);
      expect(JSON.stringify(state.values.scene_facts)).toBe(JSON.stringify({ FACTS_SEQUENCES: '5', FACTS_MODE: 'check', FACTS_STORE: '/s', FACTS_DATA: '/d', FACTS_SPLIT: 'TRAIN' }));
      expect(Object.keys(put).join()).toBe('FACTS_MODE,FACTS_STORE,FACTS_DATA,FACTS_SPLIT');
    });
    it('empty folders are not written; an unknown split is left to the default', () => {
      const state = /** @type {any} */ ({});
      F.applyToLauncher(state, { store: '', data: '', split: 'weird' });
      expect(JSON.stringify(state.values.scene_facts)).toBe(JSON.stringify({ FACTS_MODE: 'check' }));
      expect(F.formSplit('validation')).toBe('VAL');
      expect(F.formSplit('tiny_val')).toBe('TINY_VAL');
    });
    it('reads the last SCENE_FACTS_USE line of a log and turns it into the settings of the folder form', () => {
      const log = '12:00:01 something\n12:00:02 SCENE_FACTS_USE {"store": "/a", "data": "/d1", "split": "test"}\n12:05:00 SCENE_FACTS_USE {"store": "/b", "data": "/d", "split": "train"}\n';
      const use = F.factsUseOf(log);
      expect(use.store).toBe('/b');
      expect(JSON.stringify(F.useSettings(use))).toBe(JSON.stringify({ 'sensor_state.enabled': true, 'sensor_state.store_folder': '/b', 'sensor_state.results_folder': '', 'sensor_state.dataset_folder': '/d', 'sensor_state.split': 'train' }));
      const one = F.useSettings({ store: '/b_results/model_1', base: '/b', data: '', split: '' });   // the results folder of one model: the scene facts stay where they are
      expect(one).toEqual({ 'sensor_state.enabled': true, 'sensor_state.store_folder': '/b', 'sensor_state.results_folder': '/b_results/model_1' });
      expect(F.factsUseOf('no such line')).toBe(null);
      expect(F.factsUseOf('SCENE_FACTS_USE {broken')).toBe(null);
    });
  });

  const run = (/** @type {string} */ mode, /** @type {any} */ o = {}) => ({ command: 'scene_facts', status: 'ok', facts: { mode, store: '/s', data: '/d', split: 'TEST', sequences: '' }, plan: '', ...o });
  const plan = (/** @type {number} */ n, /** @type {number} */ todo) => `12:00:02 plan: ${n} sequences chosen; ${n - todo} already have all their facts in the store, ${todo} still to compute\n`;
  const USE = '12:00:03 x\nSCENE_FACTS_USE {"store": "/s_rehearsal", "data": "/d", "split": "test"}\n';

  describe('scene_facts.next', () => {
    it('a check built nothing: Build now', () => {
      const n = F.factsNext(run('check'), plan(340, 340));
      expect(`${n.status}|${n.build}|${n.open}`).toBe('checked, nothing built yet|Build now|null');
      expect(F.factsNext(run('check', { plan: '340 sequences chosen; 5 already have all their facts in the store, 335 still to compute' })).status).toBe('checked, 335 of 340 sequences still to build');
    });
    it('a check that found everything built: open it', () => {
      const n = F.factsNext(run('check'), plan(5, 0));
      expect(n.build).toBe('');
      expect(n.open).toEqual({ store: '/s', data: '/d', split: 'test' });
    });
    it('a check of a terminal: no button, but how to do it; the mode comes from the command line in the log', () => {
      const n = F.factsNext(run('', { facts: undefined }), `+ python tools/sensor_state/scene_facts.py --mode check\n${plan(3, 3)}`);
      expect(`${n.mode}|${n.build}`).toBe('check|');
      expect(n.hint).toContain('Build');
      expect(F.factsNext(run('', { facts: { mode: 'check' } }), plan(3, 3)).build).toBe('');     // the paths are not shown here: the same
    });
    it('a try: look at it, or build all (a given number stays)', () => {
      const n = F.factsNext(run('try'), `12:00:03 sequences done: 3 of 3\n${USE}`);
      expect(`${n.status}|${n.build}|${n.open.store}`).toBe('tried on 3 sequences|Build all|/s_rehearsal');
      expect(F.factsNext(run('try', { facts: { ...run('try').facts, sequences: '7' } })).build).toBe('Build');
      expect(F.factsNext(run('try')).open.store).toBe('/s_rehearsal');                            // without the log: from the options
    });
    it('a build: open it, or only use the store; a run that is not finished or not of this command: nothing', () => {
      const n = F.factsNext(run('build'));
      expect(`${n.status}|${n.build}|${n.open.store}`).toBe('||/s');
      expect(F.factsNext(run('build', { status: 'failed' }))).toBe(null);
      expect(F.factsNext(run('build', { status: 'running' }))).toBe(null);
      expect(F.factsNext(run('build', { command: 'metrics' }))).toBe(null);
      expect(F.factsNext(run('', { facts: undefined }), 'an old log')).toBe(null);
      expect(F.factsNext(run('', { facts: undefined }), USE).open).toBeTruthy();                     // the first lines of a long log are gone
    });
    it('a build with some failed sequences still opens the others and offers the rest', () => {
      const bad = { ...run('build'), status: 'failed', exit_code: 1 };
      const log = `sequences done: 324 of 340\nfailed: 16 sequence(s)\nlabelled objects in the store: 511213 in 19722 frames\n${USE}`;
      const n = F.factsNext(bad, log);
      expect(`${n.status}|${n.build}|${n.open.store}|${n.model}`).toBe(`built, 16 sequences failed|Try the rest again|${F.factsUseOf(USE).store}|true`);
      expect(F.factsOpen(bad)).toBeTruthy();
      expect(F.factsNext(bad, 'sequences done: 0 of 340')).toBe(null);                          // nothing was built
      expect(F.factsNext({ ...bad, exit_code: 2 }, log)).toBe(null);                            // the check failed: it never started
      expect(F.factsOpen({ ...bad, exit_code: 2 })).toBe(null);
    });
    it('a check whose store is being built, or was built since, does not start a second build', () => {
      const old = run('check', { name: 'c', started: 10 });
      const build = (/** @type {any} */ o) => run('build', { name: 'b', started: 20, ...o });
      const next = (/** @type {any} */ o, r = old) => F.factsNext(r, plan(5, 5), [r, build(o)]);
      const live = next({ status: 'running' });
      expect(`${live.status}|${live.build}|${live.open}`).toBe('checked, a build is running||null');
      expect(live.hint).toContain('b');
      expect(next({ status: 'starting', is_job: true, facts: { mode: 'build', store: '/s/' } }).build).toBe('');   // no run folder yet
      expect(next({ status: 'running', facts: { mode: 'build', store: '/other', data: '/d', split: 'TEST' } }).build).toBe('Build now');
      expect(next({ status: 'running' }, run('try', { started: 10 })).build).toBe('');
      const done = next({});
      expect(`${done.status}|${done.build}|${done.open.store}`).toBe('checked, built since then|Build what is missing|/s');
      expect(next({ status: 'failed' }).build).toBe('Continue the build');
      expect(next({ started: 5 }).status).toBe('checked, nothing built yet');                                   // an older build
      expect(next({ facts: { mode: 'build', store: '/s', data: '/d', split: 'TRAIN' } }).status).toBe('checked, nothing built yet');
      expect(next({}, run('check', { rerun: false, started: 10 })).build).toBe('');                             // of a terminal: no saved options
    });
    it('the runs table: "checked" for a check, an open icon for a try or build', () => {
      expect(F.factsPill(run('check')).label).toBe('checked');
      expect(F.factsPill(run('build'))).toBe(null);
      expect(F.factsPill(run('check', { status: 'failed' }))).toBe(null);
      expect(F.factsOpen(run('check'))).toBe(null);
      expect(F.factsOpen(run('try')).store).toBe('/s_rehearsal');
      expect(F.factsOpen(run('build', { facts: { mode: 'build' } }))).toBe(null);
    });
    it('Build now takes the values of that run, not those typed since, and only fields the form has', () => {
      expect(F.buildValues({ FACTS_MODE: 'check', FACTS_STORE: '', FACTS_WORKERS: 'auto' }, { FACTS_MODE: 'check', FACTS_STORE: '/s', GONE: '1' }))
        .toEqual({ FACTS_MODE: 'build', FACTS_STORE: '/s', FACTS_WORKERS: 'auto' });
    });
    it('the first sequence of the run whose recording has facts', () => {
      const have = F.withFacts([{ recording_key: 'k3', objects: 12 }, { recording_key: 'k2', objects: 4 }, { recording_key: 'k1', objects: null }, { recording_key: 'k0', objects: 0 }]);
      const seqs = [{ id: 's0', split_sha: 'k0' }, { id: 's1', split_sha: 'k1' }, { id: 's2', split_sha: 'k2' }, { id: 's3', split_sha: 'k3' }, { id: 's4' }];
      expect(F.firstWithFacts(seqs, have)).toEqual({ seq: 's2', recording: 'k2' });
      expect(F.firstWithFacts(seqs, have, 'k2')).toEqual({ seq: 's3', recording: 'k3' });
      expect(F.firstWithFacts(seqs.slice(0, 2), have)).toBe(null);
    });
  });

  describe('scene_facts.open', () => {
    /** @param {any} [o] */
    const fake = (o = {}) => {
      /** @type {any[]} */ const log = [];
      /** @type {Record<string, any>} */ const tabs = { player: {} };
      const ctx = /** @type {any} */ ({ client: { base: '', invalidate: () => log.push('invalidate') }, tabState: (/** @type {string} */ id) => tabs[id],
        data: { clearCaches: () => log.push('clear'), manifest: async () => ({ sequences: [{ id: 's1', split_sha: 'k1' }, { id: 's2', split_sha: 'k2' }] }) },
        bus: { emit: (/** @type {string} */ name, /** @type {any} */ e) => log.push([name, e]) } });
      const api = /** @type {any} */ ({ saveSettings: async (/** @type {any} */ v) => { log.push(['save', v]); }, status: async () => ({ store: { state: 'ok' }, dataset: { state: 'set' }, original_run: 'original.test' }),
        recordings: async () => ({ recordings: [{ recording_key: 'k2', objects: 3 }] }), ...o });
      return { log, tabs, ctx, api };
    };
    const use = { store: '/s', data: '/d', split: 'test' };
    it('saves the folders, then opens the original data at the first sequence with facts', async () => {
      const f = fake();
      expect(await O.openFactsInPlayer(f.ctx, use, f.api)).toBe(true);
      expect(f.log[0][1]['sensor_state.store_folder']).toBe('/s');
      expect(f.tabs.player.sensorStateOpen).toEqual({ recording_key: 'k2' });
      expect(f.log[f.log.length - 1]).toEqual(['runs-refresh', { run: 'original.test', seq: 's2', tab: 'player', fresh: true }]);
    });
    it('a recording with a frame and an object: the player opens there and selects it', async () => {
      const f = fake();
      expect(await O.showRecording(f.ctx, 'k2', f.api, null, 7, 'car')).toBe(true);
      expect(f.tabs.player.sensorStateOpen).toEqual({ recording_key: 'k2', frame_index: 7, object_key: 'car' });
    });
    it('no sequence with facts, a store that cannot be read, a refused setting: nothing is opened', async () => {
      for (const o of [{ recordings: async () => ({ recordings: [] }) }, { status: async () => ({ store: { state: 'problem', message: 'gone' } }) },
        { status: async () => ({ store: { state: 'ok' }, dataset: { state: 'missing', message: 'no folder' }, original_run: null }) }, { saveSettings: async () => { throw new Error('refused'); } }]) {
        const f = fake(o);
        expect(await O.openFactsInPlayer(f.ctx, use, f.api)).toBe(false);
        expect(f.tabs.player.sensorStateOpen).toBe(undefined);
        expect(f.log.some((x) => x[0] === 'runs-refresh')).toBe(false);
      }
    });
    it('a second click while the build is being started does not start a second one', async () => {
      const f = fake();
      let builds = 0;
      /** @type {() => void} */ let done = () => {};
      const next = O.createFactsNext(f.ctx, { canStart: () => ({ ok: true, why: '' }), build: () => { builds++; return new Promise((r) => { done = () => r(undefined); }); } });
      const [, btn] = next.actions(run('check'), F.factsNext(run('check')));
      btn.click();
      btn.click();
      expect(builds).toBe(1);
      done();
    });
    it('Build now is off, with the reason, where commands cannot be started', () => {
      const f = fake();
      const next = O.createFactsNext(f.ctx, { canStart: () => ({ ok: false, why: 'not here' }), build: async () => {} });
      const btn = next.actions(run('check'), F.factsNext(run('check')))[1];
      expect(btn.disabled).toBe(true);
      expect(btn.title).toBe('not here');
    });
  });
}
