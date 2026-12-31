// @ts-check
/**
 * Run Control, calm form (js/tabs/ext/launcher_calm_logic.js): the command that opens first, what stays in sight, what a closed part says, the
 * lines of the run card and the search in the command list; and the drawing of a line and of the list (launcher_card.js, launcher_picker.js).
 */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const C = await import(base + 'js/tabs/ext/launcher_calm_logic.js');
  const L = await import(base + 'js/tabs/ext/launcher_logic.js');
  const CARD = await import(base + 'js/tabs/ext/launcher_card.js');
  const PICK = await import(base + 'js/tabs/ext/launcher_picker.js');
  const S = await import(base + 'js/tabs/ext/launcher_setups_logic.js');
  const K = await import(base + 'js/core/keyboard.js');
  const MF = await import(base + 'js/tabs/ext/mf_bridge_logic.js');
  const P = (/** @type {any} */ o) => ({ label: o.name, kind: 'text', required: false, help: '', choices: [], advanced: false, default: '', ...o });
  const cmd = (/** @type {string} */ id, /** @type {any} */ o = {}) => ({ id, title: id, group: 'G', params: [], ...o });
  const ids = (/** @type {any[]} */ l) => l.map((x) => x.id || x.name).join();

  describe('launcher.calm', () => {
    it('last started first, then the suggested ones; hidden commands never', () => {
      const list = [cmd('dry_run'), cmd('sensors_local', { last_at: 5 }), cmd('eval_capture'), cmd('mirror', { last_at: 9 }), cmd('old', { last_at: 99, hidden: true })];
      const t = C.topCommands(list);
      expect(t.label).toBe('Recently used');
      expect(ids(t.commands)).toBe('mirror,sensors_local,eval_capture');
      expect(C.firstCommand(list)).toBe('mirror');
    });
    it('a command started on the Debug tab does not become the one Run Control opens with', () => {
      const debug = { ...cmd('debug_x'), group: 'Debug', last_at: 99 };
      expect(C.firstCommand([debug, { ...cmd('night'), last_at: 5 }])).toBe('night');
      expect(C.firstCommand([debug, cmd('eval_capture')])).toBe('eval_capture');
    });
    it('without a history: suggested; with neither: the first one', () => {
      expect(C.topCommands([cmd('a'), cmd('eval_capture')]).label).toBe('Suggested');
      expect(C.firstCommand([cmd('a'), cmd('eval_capture')])).toBe('eval_capture');
      expect(C.firstCommand([cmd('a'), cmd('b')])).toBe('a');
      expect(C.firstCommand([])).toBe('');
    });
    it('a long form keeps what the run is about; a required field is never folded; a short form folds nothing', () => {
      const ps = [P({ name: 'CFG', kind: 'config' }), P({ name: 'CK', kind: 'file' }), P({ name: 'SRC', kind: 'choice', role: 'source' }), P({ name: 'SPLIT', kind: 'split' }),
        P({ name: 'EVAL_FRAMES', kind: 'int' }), P({ name: 'SHA', kind: 'sha' }), P({ name: 'LEVEL', kind: 'choice' }), P({ name: 'NOTE', required: true })];
      const s = C.splitFields(ps);
      expect(ids(s.main)).toBe('CFG,CK,SRC,SPLIT,EVAL_FRAMES,NOTE');
      expect(ids(s.options)).toBe('SHA,LEVEL');
      expect(C.splitFields(ps.slice(0, 7)).options.length).toBe(0);
    });
    it('a closed part names only what differs from the default; compute names everything', () => {
      const ps = [P({ name: 'A', label: 'Keep points', kind: 'bool', default: '0' }), P({ name: 'B', label: 'Level', kind: 'choice', choices: ['x', 'y'], labels: ['Ex', 'Why'], default: 'x' }),
        P({ name: 'D', label: 'Python', kind: 'python' })];
      const c = cmd('c', { params: ps });
      expect(C.foldSummary(c, ps, { A: '', B: 'x', D: '' })).toBe('');
      expect(C.foldSummary(c, ps, { A: '1', B: 'y', D: '/env/bin/python' })).toBe('Keep points: on · Level: Why · Python: python');
      expect(C.foldSummary(c, ps, { A: '1', B: 'y', D: '/e/py' }, { max: 1 })).toBe('Keep points: on · 2 more');
      expect(C.foldSummary(c, ps.slice(0, 2), { A: '0', B: 'x' }, { all: true })).toBe('Keep points: off · Level: Ex');
    });
  });

  // ------------------------------------------------------------------ the run card
  const SCENE = 'EVAL_DATA=scene', LOOMY = 'EVAL_DATA!=scene';
  const EVAL = cmd('eval_capture', { params: [
    P({ name: 'EVAL_CONFIG', label: 'Config', kind: 'config', role: 'config', default: 'cfg_a' }),
    P({ name: 'EVAL_CHECKPOINT_PATH', label: 'Checkpoint', kind: 'file', role: 'checkpoint', help: 'empty = the default one' }),
    P({ name: 'EVAL_DATA', label: 'Source', kind: 'choice', role: 'source', choices: ['remote', 'local', 'mirror', 'scene'], default: 'remote' }),
    P({ name: 'EVAL_SCENE', label: 'Recording', kind: 'file', role: 'scene_file', when: SCENE }),
    P({ name: 'EVAL_SCENE_ROOT', label: 'Recording folder', kind: 'dir', when: SCENE, advanced: true }),
    P({ name: 'EVAL_SPLIT', label: 'Split', kind: 'split', role: 'split', default: 'TEST', when: LOOMY }),
    P({ name: 'EVAL_SEQUENCES', label: 'Sequences', kind: 'sequences', default: '1' }),
    P({ name: 'EVAL_FRAMES', label: 'Frames per sequence', kind: 'int', default: '20' }),
    P({ name: 'SPLIT_SHA', label: 'Split SHA(s)', kind: 'sha', role: 'split_sha', when: LOOMY }),
    P({ name: 'EVAL_LEVEL', label: 'Capture level', kind: 'choice', choices: ['explain', 'detailed'], default: 'explain' }),
    P({ name: 'EVAL_WORKERS', label: 'Data workers', kind: 'int', default: '0', setting: 'compute.workers' }),
    P({ name: 'EVAL_POINTS', label: 'Keep point clouds', kind: 'bool', default: '0' }),
    P({ name: 'EVAL_SURROUND', label: 'Surround cameras', kind: 'bool', default: '0' }),
    P({ name: 'EVAL_PATCHES', label: 'Feature patches', kind: 'bool', default: '0' }),
    P({ name: 'EVAL_SEED', label: 'Seed', kind: 'int' }),
    P({ name: 'LOCAL_DATA_ROOT', label: 'Local data root', kind: 'dir', role: 'data_root', advanced: true }),
    P({ name: 'GTVAL_PYTHON', label: 'Model Python', kind: 'python', advanced: true })] });
  const SENSORS = cmd('sensors_local', { params: [
    P({ name: 'SENSOR_CONFIG', label: 'Config', kind: 'config', role: 'config', default: 'cfg_a' }), P({ name: 'LOCAL_SPLIT', label: 'Split', kind: 'split', role: 'split', default: 'TINY_VAL' }),
    P({ name: 'LOCAL_DATA_ROOT', label: 'Local data root', kind: 'dir', role: 'data_root' }), P({ name: 'SENSOR_SEQUENCES', label: 'Sequences', kind: 'sequences' }),
    P({ name: 'SENSOR_FRAMES', label: 'Frames', kind: 'int', default: '20' }), P({ name: 'SPLIT_SHA', label: 'Split SHA(s)', kind: 'sha', role: 'split_sha' }),
    P({ name: 'SENSOR_LIDAR', label: 'Lidar', kind: 'bool' }), P({ name: 'FORCE_EXPORT', label: 'Again', kind: 'bool' })] });
  const vals = (/** @type {any} */ c, /** @type {any} */ o = {}) => ({ ...L.defaultValues(c), ...o });
  const keys = (/** @type {any[]} */ rows) => rows.map((r) => r.key).join();
  const rowOf = (/** @type {any} */ c, /** @type {any} */ v, /** @type {string} */ key) => C.runRows(c, v).find((/** @type {any} */ r) => r.key === key);
  const says = (/** @type {any} */ c, /** @type {string} */ key, /** @type {any} */ o = {}, /** @type {any} */ warns = {}) => C.rowText(c, rowOf(c, vals(c, o), key), vals(c, o), warns);

  describe('launcher.card rows', () => {
    it('a command without a config, or with a preset, keeps the plain form', () => {
      expect(C.runRows(cmd('x', { params: [P({ name: 'A' })] }), {})).toBe(null);
      expect(C.runRows(cmd('x', { params: [P({ name: 'C', kind: 'config', role: 'config' }), P({ name: 'PRE', kind: 'preset' })] }), {})).toBe(null);
    });
    it('a form without a config but with a results store: what to do, original data, results store, amount, options', () => {
      const c = cmd('scene_facts', { params: [P({ name: 'FACTS_MODE', label: 'What to do', kind: 'choice', role: 'mode', choices: ['check', 'try', 'build'], labels: ['Check', 'Try', 'Build'], default: 'check' }),
        P({ name: 'FACTS_DATA', label: 'Original data folder', kind: 'dir', role: 'data_root', required: true }), P({ name: 'FACTS_STORE', label: 'Results store folder', kind: 'path', role: 'store', required: true }),
        P({ name: 'FACTS_SPLIT', label: 'Split', kind: 'split', role: 'split', default: 'TEST' }), P({ name: 'FACTS_SEQUENCES', label: 'Number of sequences', kind: 'int' }),
        P({ name: 'FACTS_DATASET_NAME', label: 'Dataset name', kind: 'name', default: 'a', advanced: true })] });
      expect(C.runRows(c, vals(c)).map((/** @type {any} */ r) => r.label).join()).toBe('What to do,Original data,Results store,Amount,Options');
      expect(says(c, 'data').warn).toBe('Required');
      expect(says(c, 'store').text).toBe('Required');
      const v = { FACTS_DATA: '/d/set', FACTS_STORE: '/r/store', FACTS_DATASET_NAME: 'b' };
      expect(['mode', 'data', 'store', 'amount', 'options'].map((k) => says(c, k, v).text).join('|')).toBe('Check|TEST · folder set|store|all sequences|Dataset name: b');
      expect(says(c, 'amount', { FACTS_MODE: 'try' }).text).toBe('a few sequences');
      expect(says(c, 'amount', { FACTS_SEQUENCES: '7' }).text).toBe('7 sequences');
      const n = cmd('overnight', { params: [P({ name: 'C', label: 'Config', kind: 'config', role: 'config' }), ...c.params] });
      expect(keys(C.runRows(n, vals(n)))).toBe('mode,config,data,store,amount,options');
      // what happens to earlier runs belongs to the results store; the closed line says it only when it is not the usual one
      const r = cmd('overnight', { params: [...n.params, P({ name: 'NIGHT_RUNS', label: 'Earlier runs', kind: 'choice', role: 'runs', choices: ['resume', 'new'], labels: ['Go on', 'Start from the beginning'], default: 'resume' })] });
      expect(rowOf(r, vals(r), 'store').params.map((/** @type {any} */ p) => p.name).join()).toBe('FACTS_STORE,NIGHT_RUNS');
      expect(['resume', 'new'].map((NIGHT_RUNS) => says(r, 'store', { ...v, NIGHT_RUNS }).text).join('|')).toBe('store|store · Start from the beginning');
    });
    it('config, checkpoint, data, amount, options in this order', () => {
      expect(keys(C.runRows(EVAL, vals(EVAL)))).toBe('config,checkpoint,data,amount,options');
      expect(keys(C.runRows(SENSORS, vals(SENSORS)))).toBe('config,data,amount,options');
    });
    it('every shown field is in exactly one line, a hidden one in none', () => {
      for (const EVAL_DATA of ['remote', 'local', 'scene']) {
        const v = vals(EVAL, { EVAL_DATA });
        const got = C.runRows(EVAL, v).flatMap((/** @type {any} */ r) => r.params.map((/** @type {any} */ p) => p.name));
        const want = EVAL.params.filter((/** @type {any} */ p) => L.fieldShown(p, v)).map((/** @type {any} */ p) => p.name);
        expect(got.slice().sort().join()).toBe(want.slice().sort().join());
        expect(new Set(got).size).toBe(got.length);
      }
    });
    it('the data line follows the source; an advanced data root belongs to it too', () => {
      const names = (/** @type {string} */ EVAL_DATA) => ids(rowOf(EVAL, vals(EVAL, { EVAL_DATA }), 'data').params);
      expect(names('scene')).toBe('EVAL_DATA,EVAL_SCENE,LOCAL_DATA_ROOT');
      expect(names('remote')).toBe('EVAL_DATA,EVAL_SPLIT,SPLIT_SHA,LOCAL_DATA_ROOT');
    });
    it('the profiler has a line of its own before the options; a fixed one is a fact and an old value does not count', () => {
      const c = cmd('n', { params: [P({ name: 'M', label: 'What to do', kind: 'choice', role: 'mode', choices: ['night', 'tune'], default: 'night' }), P({ name: 'C', kind: 'config', role: 'config' }), P({ name: 'B', kind: 'bool' }),
        P({ name: 'LOOK', kind: 'choice', role: 'profile', choices: ['1'], labels: ['Always on'], default: '1', last: '0', when: 'M=tune' }),
        P({ name: 'PROF', kind: 'choice', role: 'profile', choices: ['basic', 'short'], labels: ['Basic', 'Short'], default: 'basic', last: '1', when: 'M!=tune' })] });
      expect(keys(C.runRows(c, vals(c)))).toBe('mode,config,profile,options');
      expect(says(c, 'profile').text + says(c, 'profile', { PROF: 'short' }).text + says(c, 'profile', { M: 'tune' }).text).toBe('BasicShortAlways on');
      expect(rowOf(c, vals(c), 'profile').label).toBe('Profiling');
      expect(L.initialValues(c, { LOOK: '0' }).LOOK + L.initialValues(c, undefined).LOOK).toBe('11');
      expect(L.initialValues(c, undefined).PROF + L.initialValues(c, { PROF: 'short' }).PROF).toBe('basicshort');   // '1' is the switch of an older version
      const one = cmd('e', { params: [P({ name: 'C', kind: 'config', role: 'config' }), P({ name: 'R', kind: 'bool', role: 'profile' })] });
      expect(says(one, 'profile').text + says(one, 'profile', { R: '1' }).text).toBe('offon');
    });
    it('a switch never gets a line of its own, a required folder does', () => {
      const c = cmd('n', { params: [P({ name: 'C', kind: 'config', role: 'config' }), P({ name: 'NIGHT_STORE', label: 'Result folder', kind: 'dir', required: true }), P({ name: 'B', kind: 'bool' })] });
      expect(keys(C.runRows(c, {}))).toBe('config,p:NIGHT_STORE,options');
      expect(C.runRows(c, {})[1].label).toBe('Result folder');
    });
  });

  describe('launcher.card texts', () => {
    it('pathTail', () => {
      expect(C.pathTail('/a/b/c.ckpt')).toBe('b/c.ckpt');
      expect(C.pathTail('C:\\x\\y.ckpt')).toBe('x/y.ckpt');
      expect(C.pathTail('c.ckpt')).toBe('c.ckpt');
      expect(C.pathTail('/a/b/c.ckpt', 1)).toBe('c.ckpt');
      expect(C.pathTail('')).toBe('');
    });
    it('amountText', () => {
      expect(C.amountText('1', '20')).toBe('1 sequence · 20 frames each');
      expect(C.amountText('', '-1')).toBe('all sequences · all frames');
      expect(C.amountText('a, b,c', '5')).toBe('3 named sequences · 5 frames each');
      expect(C.amountText('4', undefined)).toBe('4 sequences');
      expect(C.amountText('4', '')).toBe('4 sequences · default frames');
    });
    it('the checkpoint by its last two parts, the full path as tooltip; empty = the default one', () => {
      const t = says(EVAL, 'checkpoint', { EVAL_CHECKPOINT_PATH: '/m/run_0412/epoch_18.ckpt' });
      expect(`${t.text}|${t.title}|${t.warn}`).toBe('run_0412/epoch_18.ckpt|/m/run_0412/epoch_18.ckpt|');
      expect(says(EVAL, 'checkpoint').text).toBe('Default checkpoint');
      expect(says(EVAL, 'checkpoint').title).toBe('empty = the default one');
      const need = cmd('c', { params: [P({ name: 'C', kind: 'config', role: 'config' }), P({ name: 'CK', kind: 'file', role: 'checkpoint', required: true })] });
      expect(`${says(need, 'checkpoint').text}|${says(need, 'checkpoint').warn}`).toBe('Required|Required');
    });
    it('the data line: source, split, SHA, and the folder only where it is used', () => {
      expect(says(EVAL, 'data').text).toBe('Azure (remote) · TEST');
      expect(says(EVAL, 'data', { LOCAL_DATA_ROOT: '/d/testdata' }).text).toBe('Azure (remote) · TEST');
      expect(says(EVAL, 'data', { EVAL_DATA: 'local', LOCAL_DATA_ROOT: '/d/testdata' }).text).toBe('Local folder · TEST · folder testdata');
      expect(says(EVAL, 'data', { SPLIT_SHA: '1a2b3c4d5e6f7' }).text).toBe('Azure (remote) · TEST · SHA 1a2b3c4d5e');
      expect(says(EVAL, 'data', { SPLIT_SHA: '1a2b3c4d5e6f7, 2222222' }).text).toBe('Azure (remote) · TEST · 2 SHAs');
      expect(says(SENSORS, 'data', { LOCAL_DATA_ROOT: '/d/testdata' }).text).toBe('TINY_VAL · folder testdata');
    });
    it('a recording by its file name; none chosen is said', () => {
      expect(says(EVAL, 'data', { EVAL_DATA: 'scene', EVAL_SCENE: '/r/drive_01.scene' }).text).toBe('Recording (.scene) · drive_01.scene');
      expect(says(EVAL, 'data', { EVAL_DATA: 'scene' }).warn).toBe('Choose a recording');
    });
    it('options: Defaults, or the changed values; none is ever left out of text and tooltip', () => {
      expect(says(EVAL, 'options').text).toBe('Defaults');
      const t = says(EVAL, 'options', { EVAL_LEVEL: 'detailed', EVAL_POINTS: '1', EVAL_SURROUND: '1', EVAL_PATCHES: '1', EVAL_SEED: '7' });
      expect(t.text).toBe('Capture level: detailed · Keep point clouds: on · Surround cameras: on · 2 more');
      for (const x of ['Capture level', 'Keep point clouds', 'Surround cameras', 'Feature patches', 'Seed']) expect(t.title).toContain(x);
    });
    it('a problem found elsewhere is said on its own line only', () => {
      const w = { EVAL_CHECKPOINT_PATH: 'gone' };
      expect(says(EVAL, 'checkpoint', {}, w).warn).toBe('gone');
      expect(says(EVAL, 'data', {}, w).warn).toBe('');
    });
    it('a checkpoint handed over by Model Forensic stands on the closed line', () => {
      const state = /** @type {any} */ ({});
      MF.applyToLauncher(state, { checkpoint: { path: '/m/handed/over.ckpt' } });
      const v = L.initialValues(EVAL, state.values.eval_capture);
      expect(C.rowText(EVAL, rowOf(EVAL, v, 'checkpoint'), v).text).toBe('handed/over.ckpt');
    });
  });

  describe('launcher.card problems and checkpoints', () => {
    const ps = [P({ name: 'S', label: 'Split' }), P({ name: 'SHA', label: 'Split SHA(s)' }), P({ name: 'CK', label: 'Checkpoint' }), P({ name: 'PRE', label: 'Preset' }),
      P({ name: 'REC', label: 'Recording' }), P({ name: 'RECF', label: 'Recording folder (YAML only)' })];
    const of = (/** @type {string[]} */ probs) => { const x = C.problemParam(ps, probs); return x && x.param.name; };
    it('the longest label that starts the message wins', () => {
      expect(of(['Split SHA(s): SHAs of 7-128 letters / digits'])).toBe('SHA');
      expect(of(['Split: one of TEST, VAL'])).toBe('S');
      expect(of(['Checkpoint is required'])).toBe('CK');
      expect(of(['Preset drop_lidar: no lidar in this run'])).toBe('PRE');
      expect(of(['Recording is required when the Source is Recording (.scene)'])).toBe('REC');
      expect(of(['nothing known'])).toBe(null);
      expect(of([])).toBe(null);
    });
    it('"Loaded ..." with its Undo ends when another tab wrote into the form', () => {
      const values = { EVAL_CONFIG: 'c', EVAL_CHECKPOINT_PATH: '/old.ckpt' };
      expect(S.loadStands({ after: { ...values } }, values)).toBe(true);
      expect(S.loadStands({ after: { ...values } }, { ...values, EVAL_CHECKPOINT_PATH: '/new.ckpt' })).toBe(false);
      expect(S.loadStands(undefined, values)).toBe(true);
    });
    it('checkpointChoices leaves the current one out and keeps at most five', () => {
      const list = Array.from({ length: 7 }, (_, i) => `/a/b/${i}.ckpt`);
      expect(C.checkpointChoices(list, '').length).toBe(5);
      expect(C.checkpointChoices(['/a/b/c.ckpt', '/x/y.ckpt', '/x/y.ckpt'], '/x/y.ckpt')).toEqual([{ path: '/a/b/c.ckpt', name: 'c.ckpt', dir: '/a/b' }]);
      expect(C.checkpointChoices([], '').length).toBe(0);
    });
  });

  // ------------------------------------------------------------------ search
  const LIST = [
    cmd('sensors_remote', { title: 'Sensor data, remote', script: '52_sensors_remote_config.sh', group: 'Sensor data (no checkpoint)', goal: 'Sensor data of recordings on Azure, to look at in the Sensor Player', keywords: 'play player view export' }),
    cmd('scene_facts', { title: 'Build scene facts (no model)', script: '64_scene_facts.sh', group: 'Sensor data (no checkpoint)', goal: 'Facts of every object from your data, no model', keywords: 'build store' }),
    cmd('aeb_overnight', { title: 'AEB overnight screening (surrogate)', script: '58_aeb_overnight.sh', group: 'Model evaluation (checkpoint)', goal: 'Many recordings screened', keywords: 'aeb night' }),
    cmd('eval_capture', { title: 'Evaluate a checkpoint', script: '25_eval_capture.sh', group: 'Model evaluation (checkpoint)', goal: 'Recompute: run a model on your data and look at the result', keywords: 'recompute inference' }),
    cmd('overnight', { title: 'Overnight: facts, model, matches, tables', script: '63_overnight.sh', group: 'Model evaluation (checkpoint)', goal: 'The whole test set in one job: facts, model results, matches and tables', keywords: 'night batch' }),
    cmd('head_replay', { title: 'Head-only re-run', script: '27_head_replay.sh', group: 'Model evaluation (checkpoint)', goal: 'A full run again with one change', keywords: 'recompute replay' }),
    cmd('old', { title: 'Overnight old', hidden: true })];
  const first = (/** @type {string} */ q) => (C.searchCommands(LIST, q)[0] || {}).id;

  describe('launcher.search', () => {
    it('finds a command by what people call it', () => {
      expect(first('play')).toBe('sensors_remote');
      expect(first('facts')).toBe('scene_facts');
      expect(first('recompute')).toBe('eval_capture');
      expect(first('night')).toBe('overnight');
      expect(first('25_eval')).toBe('eval_capture');
    });
    it('every word must match somewhere, case does not matter, hidden commands never come', () => {
      expect(ids(C.searchCommands(LIST, 'FACTS build'))).toBe('scene_facts');
      expect(C.searchCommands(LIST, 'facts xyz').length).toBe(0);
      expect(C.searchCommands(LIST, 'old').length).toBe(0);
      expect(C.searchCommands(LIST, '???').length).toBe(0);
      expect(C.searchCommands(LIST, ' ').length).toBe(6);
    });
    it('the start of a word counts more than its middle', () => {
      const l = [cmd('mid', { title: 'Overview' }), cmd('start', { title: 'A view' })];
      expect(ids(C.searchCommands(l, 'view'))).toBe('start,mid');
    });
  });

  // ------------------------------------------------------------------ drawing
  /** @param {(host: HTMLElement) => any} fn */
  const onPage = async (fn) => { const host = document.createElement('div'); document.body.append(host); try { await fn(host); } finally { host.remove(); } };
  const press = (/** @type {Element} */ el, /** @type {string} */ key) => el.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
  const type = (/** @type {HTMLInputElement} */ el, /** @type {string} */ text) => { el.value = text; el.dispatchEvent(new Event('input', { bubbles: true })); };

  /** With the global shortcuts of the page on; the calls of play and of Esc are logged. @param {(log: string[]) => void} fn */
  const withShortcuts = (fn) => {
    /** @type {string[]} */ const log = [];
    const no = () => {};
    const off = K.installShortcuts({ step: no, jump: no, togglePlay: () => log.push('play'), layer: no, focusSearch: no, clearSelection: () => log.push('escape'), tabKey: no, bookmark: no, toggleTheme: no, help: no });
    try { fn(log); } finally { off(); }
  };

  describe('launcher.picker', () => {
    /** @param {HTMLElement} host */
    const open = (host) => {
      /** @type {string[]} */ const log = [];
      const p = PICK.commandPicker({ commands: LIST, current: 'overnight', choose: (/** @type {string} */ id) => log.push(id), close: () => log.push('closed') });
      host.append(p.el);
      p.focus();
      return { log, search: /** @type {HTMLInputElement} */ (host.querySelector('input')), titles: () => [...host.querySelectorAll('.lc-cmd')].map((x) => /** @type {HTMLElement} */ (x).dataset.command) };
    };
    it('typing shows one list with goals; Enter takes the first; arrows move', () => onPage((host) => {
      const p = open(host);
      expect(host.querySelectorAll('details').length > 0).toBe(true);
      type(p.search, 'recompute');
      expect(p.titles().join()).toBe('eval_capture,head_replay');
      expect(host.querySelectorAll('details').length).toBe(0);
      expect(host.querySelector('.lc-cmd-goal')?.textContent).toContain('Recompute');
      press(p.search, 'Enter');
      expect(p.log.join()).toBe('eval_capture');
      press(p.search, 'ArrowDown');
      press(/** @type {Element} */ (document.activeElement), 'ArrowDown');
      expect(/** @type {HTMLElement} */ (document.activeElement).dataset.command).toBe('head_replay');
      press(/** @type {Element} */ (document.activeElement), 'ArrowUp');
      press(/** @type {Element} */ (document.activeElement), 'ArrowUp');
      expect(document.activeElement).toBe(p.search);
    }));
    it('Esc clears the text first, then closes; no match says so and offers everything', () => onPage((host) => {
      const p = open(host);
      type(p.search, 'xyz');
      expect(host.textContent).toContain('No command for "xyz"');
      /** @type {HTMLElement} */ (host.querySelector('.lc-cmd-none button')).click();
      expect(p.search.value).toBe('');
      type(p.search, 'night');
      withShortcuts((keys) => {
        press(p.search, 'Escape');
        expect(p.search.value + p.log.join() + keys.join()).toBe('');
        expect(document.activeElement).toBe(p.search);             // the next Esc comes here too
      });
      press(p.search, 'Enter');                                    // nothing typed: Enter starts nothing by surprise
      expect(p.log.length).toBe(0);
      press(p.search, 'Escape');
      expect(p.log.join()).toBe('closed');
    }));
  });

  describe('launcher.card drawing', () => {
    /** The page of a test run may draw no frames: a frame is the next task here. @param {() => Promise<void>} fn */
    const withFrames = async (fn) => {
      const real = globalThis.requestAnimationFrame;
      globalThis.requestAnimationFrame = (cb) => { setTimeout(() => cb(0), 0); return 0; };
      try { await fn(); } finally { globalThis.requestAnimationFrame = real; }
    };
    /** @param {HTMLElement} host */
    const two = (host) => {
      const make = (/** @type {string} */ key) => {
        const input = document.createElement('input');
        input.type = 'text';
        input.value = `/old/${key}`;
        const f = document.createElement('div');
        f.className = 'lc-field';
        f.dataset.name = key.toUpperCase();
        f.append(input);
        return CARD.line({ cmdId: 'c', key, label: key, open: false, onToggle() {}, enterCloses: key !== 'options', says: (/** @type {any} */ v) => ({ text: v[key] || 'Required', title: 'full', warn: v[key] ? '' : 'Required' }) }, { a: 'x' }, f);
      };
      const lines = [make('a'), make('options')];
      host.append(...lines);
      return lines;
    };
    it('a click opens a line with the focus in its field; Enter and Esc close it and focus the line', () => onPage(async (host) => {
      const [a, opt] = two(host);
      await withFrames(async () => { a.querySelector('summary').click(); await new Promise((r) => setTimeout(r, 20)); });
      expect(a.open).toBe(true);
      expect(document.activeElement).toBe(a.querySelector('input'));
      press(a.querySelector('input'), 'Enter');
      expect(a.open).toBe(false);
      expect(document.activeElement).toBe(a.querySelector('summary'));
      opt.open = true;
      press(opt.querySelector('input'), 'Enter');
      expect(opt.open).toBe(true);                                 // Options stays open on Enter
      press(opt.querySelector('input'), 'Escape');
      expect(opt.open).toBe(false);
    }));
    it('Space on a line is left to the browser (it opens the line), not taken as Play', () => onPage((host) => {
      const [a] = two(host);
      withShortcuts((keys) => {
        expect(press(a.querySelector('summary'), ' ')).toBe(true);   // true = not prevented
        expect(keys.length).toBe(0);
        press(host, ' ');
        expect(keys.join()).toBe('play');
      });
    }));
    it('the closed line follows the values and shows what is missing', () => onPage((host) => {
      const [a] = two(host);
      expect(a.querySelector('.lc-fold-sum').textContent).toBe('x');
      a._sync({});
      expect(a.querySelector('.lc-fold-sum').textContent).toBe('Required');
      expect(a.classList.contains('lc-row-bad')).toBe(true);
    }));
    it('a problem opens the line, marks and focuses the field, and goes away on typing', () => onPage((host) => {
      const [a, opt] = two(host);
      opt.open = true;
      expect(CARD.showProblem(host, 'A', 'A: too short')).toBe(true);
      const input = a.querySelector('input');
      expect(a.open).toBe(true);
      expect(document.activeElement).toBe(input);
      expect(input.getAttribute('aria-invalid')).toBe('true');
      expect(a.querySelector('.lc-err').textContent).toBe('A: too short');
      type(input, 'more');
      expect(a.querySelector('.lc-err')).toBe(null);
      expect(input.hasAttribute('aria-invalid')).toBe(false);
      expect(CARD.showProblem(host, 'NOPE', 'x')).toBe(false);
    }));
    it('recent checkpoints: a button writes its path, the current one is not offered', () => onPage((host) => {
      let cur = '/m/a.ckpt';
      const el = CARD.recentCheckpoints(() => ['/m/a.ckpt', '/m/b.ckpt'], () => cur, (/** @type {string} */ p) => { cur = p; });
      host.append(el);
      expect(el.querySelectorAll('button').length).toBe(1);
      el.querySelector('button').click();
      el._sync();
      expect(cur).toBe('/m/b.ckpt');
      expect(el.querySelector('.lc-ck-name').textContent).toBe('a.ckpt');
    }));
  });
}
