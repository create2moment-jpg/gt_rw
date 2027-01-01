// @ts-check
/** Run Control tab pure logic (js/tabs/ext/launcher_logic.js) and the API client contract (W34). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/launcher_logic.js');
  const { LauncherApi } = await import(base + 'js/tabs/ext/launcher_api.js');
  const P = (/** @type {any} */ o) => ({ label: o.name, kind: 'text', required: false, help: '', choices: [], advanced: false, default: '', default_source: 'script', ...o });
  const cmd = {
    id: 'sensors_remote', script: '52_sensors_remote_config.sh', title: 'Sensor data, remote', group: 'Sensor data', description: '',
    needs: ['model_env'], duration: 'minutes', opens: 'player',
    params: [P({ name: 'SENSOR_FRAMES', kind: 'int', default: '20' }), P({ name: 'SENSOR_SEQUENCES', kind: 'sequences', default: '1', default_source: 'env.local.sh' }),
      P({ name: 'TRIFOCAL_CHECKPOINT_PATH', kind: 'file', required: true }), P({ name: 'ARG:1', kind: 'stages', default: 'S3' })],
  };

  describe('launcher.form', () => {
    it('groups commands in catalog order', () => {
      const g = L.groupCommands([{ ...cmd, id: 'a', group: 'X' }, { ...cmd, id: 'b', group: 'Y' }, { ...cmd, id: 'c', group: 'X' }]);
      expect(g.map((/** @type {any} */ x) => x.group).join()).toBe('X,Y');
      expect(g[0].commands.map((/** @type {any} */ x) => x.id).join()).toBe('a,c');
    });
    it('initial values: typed before, else default', () => {
      const v = L.initialValues(cmd, { SENSOR_FRAMES: '5' });
      expect(v.SENSOR_FRAMES).toBe('5');
      expect(v.SENSOR_SEQUENCES).toBe('1');
      expect(v.TRIFOCAL_CHECKPOINT_PATH).toBe('');
      expect(L.changedParams(cmd, v).join()).toBe('SENSOR_FRAMES');
    });
    it('int params: -1, seeds above 6 digits, bounds (mirror of the backend)', () => {
      const mk = (/** @type {any} */ extra) => ({ ...cmd, params: [P({ name: 'N', kind: 'int', ...extra })] });
      const n = (/** @type {any} */ extra, /** @type {string} */ x) => L.formProblems(mk(extra), { N: x }).length;
      expect(n({}, '-1')).toBe(1);                       // plain int: no -1
      expect(n({ minus_one: true }, '-1')).toBe(0);
      expect(n({ minus_one: true }, '-2')).toBe(1);
      expect(n({ minus_one: true }, '0')).toBe(0);
      expect(n({}, '1234567')).toBe(1);                  // 7 digits
      expect(n({ max_value: 4294967295 }, '4294967295')).toBe(0);
      expect(n({ max_value: 4294967295 }, '4294967296')).toBe(1);
      expect(n({ max_value: 4294967295 }, '12345678901')).toBe(1);
      expect(n({ max_value: 4294967295 }, '-1')).toBe(1);
      expect(n({ min_value: 1 }, '0')).toBe(1);
      expect(n({ min_value: 1 }, '5')).toBe(0);
    });
    it('quick checks', () => {
      const ok = { SENSOR_FRAMES: '20', SENSOR_SEQUENCES: '', TRIFOCAL_CHECKPOINT_PATH: '/x.ckpt', 'ARG:1': 's3, S5' };
      expect(L.formProblems(cmd, ok).length).toBe(0);
      const bad = L.formProblems(cmd, { SENSOR_FRAMES: '2x', SENSOR_SEQUENCES: 'a\nb', TRIFOCAL_CHECKPOINT_PATH: '', 'ARG:1': 'S3;S4' });
      expect(bad.length).toBe(4);
      expect(L.needsText(['gpu', 'checkpoint']).join()).toBe('GPU,checkpoint');
      const c2 = { ...cmd, params: [P({ name: 'SPLIT_SHA', kind: 'sha' }), P({ name: 'EVAL_DATA', kind: 'choice', choices: ['remote', 'local'], default: 'remote' })] };
      expect(L.formProblems(c2, { SPLIT_SHA: 'abcdef1, 0123456', EVAL_DATA: 'local' }).length).toBe(0);
      expect(L.formProblems(c2, { SPLIT_SHA: '', EVAL_DATA: 'remote' }).length).toBe(0);           // empty = whole split
      expect(L.formProblems(c2, { SPLIT_SHA: 'abc,$(x)', EVAL_DATA: 's3' }).length).toBe(2);
    });
  });

  describe('launcher.by_run', () => {
    const p = P({ name: 'HR_PRESET', kind: 'choice', choices: ['none', 'drop_lidar', 'radar_off'], labels: ['none (parity)', 'drop_lidar', 'radar_off'], by_run: 'HR_FROM_RUN', default: 'none' });
    const c = { ...cmd, params: [P({ name: 'HR_FROM_RUN', kind: 'run' }), p] };
    const info = { groups: ['camera', 'radar'], presets: { none: { ok: true, reason: '' }, drop_lidar: { ok: false, reason: 'needs a lidar input; this run has: camera, radar' }, radar_off: { ok: true, reason: '' } } };
    it('lists every choice as ok while the run is unknown', () => {
      expect(L.runChoices(p, null).every((/** @type {any} */ o) => o.ok)).toBe(true);
    });
    it('marks the choices the run cannot do, with the reason and the readable label', () => {
      const o = L.runChoices(p, info);
      expect(o.map((/** @type {any} */ x) => x.ok).join()).toBe('true,false,true');
      expect(o[1].reason).toContain('lidar');
      expect(o[0].label).toBe('none (parity)');
    });
    it('a run already in the form is asked for when the form is drawn, once', () => {
      expect(L.replayRunsToLoad(c, { HR_FROM_RUN: 'r1', HR_PRESET: 'none' }, {}, {}).join()).toBe('r1');
      expect(L.replayRunsToLoad(c, { HR_FROM_RUN: '', HR_PRESET: 'none' }, {}, {}).length).toBe(0);      // no run yet
      expect(L.replayRunsToLoad(c, { HR_FROM_RUN: 'r1' }, { r1: info }, {}).length).toBe(0);             // already known
      expect(L.replayRunsToLoad(c, { HR_FROM_RUN: 'r1' }, {}, { r1: true }).length).toBe(0);             // asked, failed: no retry loop
      expect(L.replayRunsToLoad({ ...cmd, params: [P({ name: 'X' })] }, { X: 'r1' }, {}, {}).length).toBe(0);   // no by_run field
    });
    it('quick checks refuse an unavailable choice of the chosen run, not of another', () => {
      const replay = { r1: info };
      expect(L.formProblems(c, { HR_FROM_RUN: 'r1', HR_PRESET: 'drop_lidar' }, replay).length).toBe(1);
      expect(L.formProblems(c, { HR_FROM_RUN: 'r1', HR_PRESET: 'radar_off' }, replay).length).toBe(0);
      expect(L.formProblems(c, { HR_FROM_RUN: 'r2', HR_PRESET: 'drop_lidar' }, replay).length).toBe(0);
    });
  });

  describe('launcher.kinds', () => {
    const c = { ...cmd, params: [P({ name: 'EVAL_PARALLEL', kind: 'parallel' }), P({ name: 'HR_CHANGES', kind: 'json' }), P({ name: 'HR_RUN_ID', kind: 'name' })] };
    it('accepts auto / 1-32, a JSON list and a run name', () => {
      expect(L.formProblems(c, { EVAL_PARALLEL: 'auto', HR_CHANGES: '[{"op":"top_k","value":5}]', HR_RUN_ID: 'ev__hr.1' }).length).toBe(0);
      expect(L.formProblems(c, { EVAL_PARALLEL: '8', HR_CHANGES: '', HR_RUN_ID: '' }).length).toBe(0);
    });
    it('refuses other values', () => {
      expect(L.formProblems(c, { EVAL_PARALLEL: '33', HR_CHANGES: '{"op":1}', HR_RUN_ID: '../x' }).length).toBe(3);
      expect(L.formProblems(c, { EVAL_PARALLEL: '0', HR_CHANGES: 'nope', HR_RUN_ID: '_x' }).length).toBe(3);
    });
  });

  describe('launcher.memory', () => {
    const c = { ...cmd, params: [P({ name: 'CK', kind: 'file', default: '', last: '/ck/a.ckpt', recent: ['/ck/a.ckpt', '/ck/b.ckpt'] }),
      P({ name: 'N', kind: 'int', default: '20' }), P({ name: 'S', kind: 'split', default: 'TEST', choices: ['TEST', 'VAL'], last: 'VAL', recent: [] })] };
    it('starts from the last Start, Reset goes back to the defaults', () => {
      expect(JSON.stringify(L.initialValues(c, undefined))).toBe(JSON.stringify({ CK: '/ck/a.ckpt', N: '20', S: 'VAL' }));
      expect(JSON.stringify(L.initialValues(c, { CK: '/typed.ckpt' }))).toBe(JSON.stringify({ CK: '/typed.ckpt', N: '20', S: 'VAL' }));
      expect(JSON.stringify(L.defaultValues(c))).toBe(JSON.stringify({ CK: '', N: '20', S: 'TEST' }));
    });
    it('suggests recent values first, then the choices', () => {
      expect(L.suggestions(c.params[0]).join()).toBe('/ck/a.ckpt,/ck/b.ckpt');
      expect(L.suggestions(c.params[2]).join()).toBe('TEST,VAL');
      expect(L.suggestions({ recent: ['VAL'], choices: ['TEST', 'VAL'] }).join()).toBe('VAL,TEST');
    });
  });

  describe('launcher.source', () => {
    const evalCmd = { ...cmd, id: 'eval_capture', params: [P({ name: 'EVAL_CONFIG', kind: 'config' }),
      P({ name: 'EVAL_DATA', kind: 'choice', choices: ['remote', 'local', 'mirror'] }), P({ name: 'EVAL_SPLIT', kind: 'split' }),
      P({ name: 'LOCAL_DATA_ROOT', kind: 'dir', advanced: true }), P({ name: 'SPLIT_SHA', kind: 'sha' })] };
    it('finds the Source fields of a command', () => {
      expect(JSON.stringify(L.sourceFields(evalCmd))).toBe(JSON.stringify({ source: 'EVAL_DATA', config: 'EVAL_CONFIG', split: 'EVAL_SPLIT', root: 'LOCAL_DATA_ROOT', sha: 'SPLIT_SHA', choices: ['remote', 'local', 'mirror'] }));
      expect(L.sourceFields(cmd)).toBe(null);
    });
    const info = { state: 'ready', result: {
      remote: { basepath: 'abfs://c/ds', name: 'gt', versions: { TEST: 3, TINY_VAL: null } },
      local: { basepath: '/data/gt', from: 'config', exists: true, splits: ['TINY_VAL'], flat: false, relative: false },
      mirrors: { TEST: [{ dir: '/m/a', recordings: 4, split_shas: ['abc1234'], finished_utc: '2026-12-01T10:00:00Z' }] }, mirror_root: '/m' } };
    it('says where each source is for the split', () => {
      const rows = L.sourceRows(['remote', 'local', 'mirror'], info, 'TEST');
      expect(rows.map((/** @type {any} */ r) => r.tone).join()).toBe('ok,warn,ok');
      expect(rows[0].detail).toContain('version 3');
      expect(rows[1].detail).toContain('no TEST here; has TINY_VAL');
      expect(rows[2].detail).toContain('4 recording(s)');
      expect(rows[2].path).toBe('/m/a');
      const tiny = L.sourceRows(['remote', 'local', 'mirror'], info, 'TINY_VAL');
      expect(tiny[0].detail).toContain('latest version');
      expect(tiny[1].tone).toBe('ok');
      expect(tiny[2].tone).toBe('warn');
      const sha = L.sourceRows(['mirror'], { state: 'ready', result: { ...info.result, mirrors: {}, split_shas: ['ffff000'] } }, 'TEST');
      expect(sha[0].detail).toContain('with SHA ffff000');
    });
    it('while reading or on failure', () => {
      expect(L.sourceRows(['remote'], { state: 'probing' }, 'TEST')[0].detail).toBe('reading the config…');
      expect(L.sourceRows(['local'], { state: 'error', error: 'boom' }, 'TEST')[0].detail).toContain('boom');
      expect(L.sourceRows(['local'], undefined, 'TEST', '/x')[0].path).toBe('/x');
    });
    it('the client asks the data_source route', async () => {
      /** @type {string[]} */ const urls = [];
      const api = new LauncherApi('', async (/** @type {string} */ u) => { urls.push(u); return { ok: true, text: async () => '{"state":"probing"}' }; });
      expect((await api.dataSource('cfg_a', '/d', 'abc1234', true)).state).toBe('probing');
      expect(urls[0]).toBe('/api/x/launcher/data_source?config=cfg_a&data_root=%2Fd&split_sha=abc1234&refresh=1');
    });
  });

  describe('launcher.captures', () => {
    it('uses the server\'s words, best first', () => {
      const r = { captures: ['cap_detailed', 'r5_killed'], capture_info: [
        { name: 'cap_detailed', label: 'Detailed', about: 'richest', opens: 'detections', frames: 12, sequences: 2, state: 'finished' },
        { name: 'r5_killed', label: 'Interrupted on purpose', about: 'Ctrl-C test', opens: 'detections', frames: 2, sequences: 1, state: 'failed' }] };
      const c = L.captureChoices(r);
      expect(c.map((/** @type {any} */ x) => x.label).join()).toBe('Detailed,Interrupted on purpose');
      expect(L.captureMeta(c[0])).toBe('12 frames · 2 sequences');
      expect(L.captureMeta(c[1])).toBe('2 frames · 1 sequence · failed');
    });
    it('an older server sends names only', () => {
      const c = L.captureChoices({ captures: ['a_b'] });
      expect(c.length).toBe(1);
      expect(c[0].label).toBe('a_b');
      expect(c[0].opens).toBe('detections');
      expect(L.captureMeta(c[0])).toBe('');
      expect(L.captureChoices({}).length).toBe(0);
    });
  });

  describe('launcher.preset', () => {
    const v = { ...cmd, id: 'validate', params: [
      P({ name: 'VAL_PRESET', kind: 'preset', choices: ['', 'gt_remote'], labels: ['None', 'GT, remote data'], replaces: ['VAL_CONFIG', 'VAL_SPLIT'] }),
      P({ name: 'VAL_CONFIG', kind: 'config', required: true }), P({ name: 'VAL_SPLIT', kind: 'split' }), P({ name: 'VAL_FRAMES', kind: 'int' })] };
    it('a chosen preset locks the fields it replaces', () => {
      expect(JSON.stringify(L.replacedBy(v, { VAL_PRESET: 'gt_remote' }))).toBe(JSON.stringify({ VAL_CONFIG: 'GT, remote data', VAL_SPLIT: 'GT, remote data' }));
      expect(Object.keys(L.replacedBy(v, { VAL_PRESET: '' })).length).toBe(0);
      expect(L.presetLabel(v.params[0], 'gt_remote')).toBe('GT, remote data');
    });
    it('checks only what is used: the config is required without a preset', () => {
      expect(L.formProblems(v, { VAL_PRESET: 'gt_remote', VAL_CONFIG: '', VAL_FRAMES: '20' }).length).toBe(0);
      expect(L.formProblems(v, { VAL_PRESET: '', VAL_CONFIG: '', VAL_FRAMES: '20' }).length).toBe(1);
      expect(L.formProblems(v, { VAL_PRESET: 'nope', VAL_CONFIG: 'c' }).length).toBe(1);
    });
    it('hides the old fixed set-ups from the command list', () => {
      const g = L.groupCommands([{ ...cmd, id: 'a', group: 'X' }, { ...cmd, id: 'b', group: 'X', hidden: true }]);
      expect(g[0].commands.map((/** @type {any} */ c) => c.id).join()).toBe('a');
    });
  });

  describe('launcher.configs', () => {
    const cf = { default: 'rel_b', configs: [
      { name: 'rel_a', group: 'release', builder: 'rel_a_config', module: 'pkg.model.release.model', override_registry: null, deprecated: false },
      { name: 'rel_b', group: 'release', builder: 'rel_b_config', module: 'pkg.model.release.model', override_registry: null, deprecated: false },
      { name: 'gt_ref', group: 'ground truth', builder: 'gt_config', module: 'pkg.model.gt.model', override_registry: 'override_registry_gt', deprecated: false },
      { name: 'old', group: 'release', builder: null, module: null, override_registry: null, deprecated: true, alternative: 'rel_a' },
    ] };
    it('groups every config in registry order and marks the default', () => {
      const g = L.configOptions(cf, 'rel_a');
      expect(g.map((/** @type {any} */ x) => x.label).join()).toBe('release,ground truth');
      expect(g[0].items.map((/** @type {any} */ x) => x.value).join()).toBe('rel_a,rel_b,old');
      expect(g[0].items[1].label).toBe('rel_b (default)');
      expect(g[0].items[2].label).toBe('old (deprecated)');
    });
    it('filters by words but keeps the chosen value', () => {
      const g = L.configOptions(cf, 'rel_a', 'gt');
      expect(g.flatMap((/** @type {any} */ x) => x.items.map((/** @type {any} */ i) => i.value)).join()).toBe('rel_a,gt_ref');
      expect(L.configOptions(cf, '', 'override_registry').length).toBe(0);
    });
    it('keeps a value the registry does not know', () => {
      const g = L.configOptions(cf, 'from_branch');
      expect(g[0].label).toBe('not in the config registry');
      expect(g[0].items[0].value).toBe('from_branch');
      expect(L.configOptions(null, '').length).toBe(0);
    });
    it('shows My configs first, only there, and keeps unknown favourites', () => {
      const g = L.configOptions(cf, 'rel_a', '', ['gt_ref', 'from_branch', 'gt_ref']);
      expect(g[0].label).toBe(L.MY_CONFIGS);
      expect(g[0].items.map((/** @type {any} */ x) => x.value).join()).toBe('gt_ref,from_branch');
      expect(g[0].items[1].label).toBe('from_branch (not registered)');
      expect(g.map((/** @type {any} */ x) => x.label).join()).toBe(`${L.MY_CONFIGS},release`);
      expect(L.configOptions(cf, 'from_branch', '', ['from_branch'])[0].label).toBe(L.MY_CONFIGS);  // not also "not in the registry"
      expect(L.configOptions(cf, 'rel_a', 'rel', ['gt_ref']).map((/** @type {any} */ x) => x.label).join()).toBe('release');
    });
    it('describes builder, module and overrides', () => {
      expect(L.configInfo(cf, 'gt_ref')).toBe('gt.model: gt_config · overrides: override_registry_gt');
      expect(L.configInfo(cf, 'rel_a')).toBe('release.model: rel_a_config · overrides: release-temporal (default)');
      expect(L.configInfo(cf, 'old')).toBe('deprecated: use rel_a');
      expect(L.configInfo(cf, 'nope')).toBe('');
    });
  });

  describe('launcher.runs', () => {
    it('status presentation', () => {
      expect(L.statusInfo('running').live).toBe(true);
      expect(L.statusInfo('ok').kind).toBe('tp');
      expect(L.statusInfo('interrupted').live).toBe(false);
      expect(L.statusInfo('weird').label).toBe('weird');
    });
    it('durations and elapsed', () => {
      expect(L.fmtDuration(5)).toBe('5s');
      expect(L.fmtDuration(125)).toBe('2m 05s');
      expect(L.fmtDuration(3 * 3600 + 7 * 60)).toBe('3h 07m');
      expect(L.fmtDuration(null)).toBe('—');
      expect(L.runElapsed({ status: 'running', started: 100 }, 160)).toBe(60);
      expect(L.runElapsed({ status: 'ok', started: 100, updated: 130 }, 999)).toBe(30);
      expect(L.runElapsed({ status: 'ok' }, 999)).toBe(null);
    });
    it('progress text and GPU busy', () => {
      expect(L.progressText({ frames_written: 12, last_line: '10:00:00 [heartbeat] still running: 30s elapsed', heartbeat: '10:00:00 [heartbeat] still running: 30s elapsed (group 9)' }))
        .toBe('12 frames written · ♥ still running: 30s elapsed (group 9)');
      expect(L.progressText({ last_line: '10:00:01 S2 capture: frame 3/20' })).toBe('S2 capture: frame 3/20');
      expect(L.progressText({ status: 'running', last_line: '10:00:00 [heartbeat] still running', progress_line: 'capture_standard · frame 12/40: s/11 (sequence 1/2)' }))
        .toBe('capture_standard · frame 12/40: s/11 (sequence 1/2)');
      expect(L.progressText({ status: 'ok', last_line: '10:09:00 finished: exit 0', progress_line: 'frame 40/40' })).toBe('finished: exit 0');
      expect(L.busyGpu([{ gpu: false, status: 'running' }, { gpu: true, status: 'ok' }])).toBe(null);
      expect(L.busyGpu([{ gpu: true, status: 'running', name: 'r' }]).name).toBe('r');
    });
    it('log line classes', () => {
      expect(L.logLineKind('10:00 [heartbeat] still running')).toBe('hb');
      expect(L.logLineKind('Traceback (most recent call last):')).toBe('err');
      expect(L.logLineKind('BLOCKED: 13 pilot-blocking failure(s)')).toBe('err');
      expect(L.logLineKind('WARN F-94 not set')).toBe('warn');
      expect(L.logLineKind('S7 PASS')).toBe('ok');
      expect(L.logLineKind('plain line')).toBe('');
      expect(L.logLineKind('22:07:50 [S2] ▶ step 3: capture_cap_standard - capture: ...')).toBe('step');
      expect(L.logLineKind('22:07:23 === S1 data')).toBe('step');
      expect(L.logLineKind('[capture split-filter] iterator 0: 2260 recordings -> 1')).toBe('data');
    });
  });

  describe('nav.sections', () => {
    it('orders each section the way you work (2026-12-05 redesign)', async () => {
      const R = await import(base + 'js/tabs/registry.js');
      const by = Object.fromEntries(R.navSections().map((/** @type {any} */ g) => [g.section.id, g.tabs.map((/** @type {any} */ t) => t.id)]));
      expect(by.debug.slice(0, 3).join()).toBe('investigation,explain,whatif');
      expect(by.results[0]).toBe('scorecard');
      expect(by.workbench[0]).toBe('docs');
      const all = R.navSections().flatMap((/** @type {any} */ g) => g.tabs.map((/** @type {any} */ t) => t.id));
      expect(all.length).toBe(R.TABS.length);                       // every tab once
      expect(new Set(all).size).toBe(R.TABS.length);
    });
    it('every tab sits in one known section; Run Control first with Debug under it, Workbench last at the bottom', async () => {
      const R = await import(base + 'js/tabs/registry.js');
      const { EMOJI } = await import(base + 'js/core/labels.js');
      const ids = R.SECTIONS.map((/** @type {any} */ s) => s.id);
      for (const t of R.TABS) expect(ids.includes(t.section)).toBe(true);
      const groups = R.navSections();
      expect(groups.length).toBe(R.SECTIONS.length);           // no empty section
      expect(groups[0].tabs.map((/** @type {any} */ t) => t.id).join()).toBe('launcher,performance,debug_runs');
      expect(groups[groups.length - 1].section.bottom).toBe(true);
      expect(groups.reduce((n, /** @type {any} */ g) => n + g.tabs.length, 0)).toBe(R.TABS.length);
      for (const t of R.TABS) {
        expect(typeof EMOJI[t.id]).toBe('string');               // sidebar icon
        expect(/^[A-Z]{2}$/.test(t.short)).toBe(true);           // letter tile
      }
    });
  });

  describe('launcher.runmanager', () => {
    const rows = [
      { name: '20261201_120000_20_quick', title: 'Quick validation', status: 'running', started: 1000, progress_line: 'frame 5/20: s/4' },
      { name: '20261201_110000_52_sensors', title: 'Sensor data, remote', status: 'ok', started: 900, export_run: 'sens_a', updated: 960 },
      { name: '20261201_100000_21_full', title: 'Full validation', status: 'failed', started: 800, updated: 950, captures: ['r0_standard'] },
      { name: '20261201_090000_00_dry', title: 'Dry run', status: 'interrupted', started: 700, updated: 710 },
    ];
    it('counts, filters and searches', () => {
      const c = L.statusCounts(rows);
      expect([c.all, c.live, c.ok, c.failed, c.stopped].join()).toBe('4,1,1,1,1');
      expect(L.filterRuns(rows, { status: 'failed' }).map((r) => r.title).join()).toBe('Full validation');
      expect(L.filterRuns(rows, { q: 'sens_a' }).length).toBe(1);
      expect(L.filterRuns(rows, { q: 'validation r0' }).map((r) => r.title).join()).toBe('Full validation');
    });
    it('sorts and formats', () => {
      expect(L.sortRuns(rows, 'started', 'asc', 2000).map((r) => r.started).join()).toBe('700,800,900,1000');
      expect(L.sortRuns(rows, 'title', 'asc', 2000)[0].title).toBe('Dry run');
      expect(L.relTime(1000, 1010)).toBe('just now');
      expect(L.relTime(1000, 1000 + 2 * 3600)).toBe('2 h ago');
      expect(L.relTime(null, 5)).toBe('—');
      expect(L.progressFrac(rows[0])).toBe(0.25);
      expect(L.progressFrac(rows[1])).toBe(null);
      expect(L.fmtSize(512)).toBe('512 B');
      expect(L.fmtSize(1536)).toBe('1.5 KB');
      expect(L.fmtSize(5 * 1024 ** 3)).toBe('5.0 GB');
    });
    it('jobs without a run folder are rows; the log follows a job into its folder', () => {
      const jobs = [{ job: 'a1', script: '20_quick.sh', title: 'Quick validation', status: 'starting', started: 1500, group: 77, last_line: 'x', output: 'a\nb' },
        { job: 'b2', script: '52_sensors.sh', status: 'failed', started: 1400, exit_code: 2 }];
      const all = L.withJobs(rows, jobs);
      expect(all.length).toBe(6);
      expect(all.slice(0, 2).map((r) => r.name).join()).toBe('job:a1,job:b2');   // jobs first, newest first
      expect(all[0].is_job && all[0].group === 77 && all[0].title === 'Quick validation').toBe(true);
      expect(all[1].title).toBe('52_sensors.sh');
      expect(L.statusCounts(all).live).toBe(2);                                  // a starting job counts as running
      const runs = [{ name: '20261201_130000_20_quick', job: 'a1' }];
      expect(L.runOfJob(runs, 'job:a1').name).toBe('20261201_130000_20_quick');
      expect(L.runOfJob(runs, 'job:zz')).toBe(null);
      expect(L.runOfJob(runs, '20261201_130000_20_quick')).toBe(null);
    });
  });

  describe('core.maximize', () => {
    it('one element at a time; Esc and the same toggle restore; release on unmount', async () => {
      const M = await import(base + 'js/core/maximize.js');
      const a = document.createElement('div'), b = document.createElement('div');
      /** @type {boolean[]} */ const seen = [];
      expect(M.toggleMaximize(a, (on) => seen.push(on))).toBe(true);
      expect(a.classList.contains('is-maximized') && M.isMaximized(a)).toBe(true);
      M.toggleMaximize(b);                                    // another one: a is restored first
      expect(a.classList.contains('is-maximized')).toBe(false);
      expect(seen.join()).toBe('true,false');
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      expect(M.isMaximized(b) || b.classList.contains('is-maximized')).toBe(false);
      M.toggleMaximize(a);
      M.releaseMaximize(a);
      expect(M.isMaximized(a) || document.documentElement.classList.contains('has-maximized')).toBe(false);
    });
  });

  describe('launcher.scene', () => {
    const sceneCmd = { ...cmd, id: 'eval_capture', params: [P({ name: 'EVAL_CONFIG', kind: 'config' }),
      P({ name: 'EVAL_DATA', kind: 'choice', choices: ['remote', 'local', 'mirror', 'scene'], default: 'remote' }),
      P({ name: 'EVAL_SCENE', kind: 'file', when: 'EVAL_DATA=scene', browse: 'scene' }), P({ name: 'EVAL_SCENE_START', kind: 'int', when: 'EVAL_DATA=scene' }),
      P({ name: 'EVAL_SPLIT', kind: 'split', when: 'EVAL_DATA!=scene' })] };
    it('a field with when is used only for its Source', () => {
      const [scene, start, split] = [2, 3, 4].map((i) => sceneCmd.params[i]);
      expect(L.fieldShown(scene, { EVAL_DATA: 'scene' })).toBe(true);
      expect(L.fieldShown(scene, { EVAL_DATA: 'remote' })).toBe(false);
      expect(L.fieldShown(start, {})).toBe(false);
      expect(L.fieldShown(split, { EVAL_DATA: 'scene' })).toBe(false);
      expect(L.fieldShown(split, { EVAL_DATA: 'mirror' })).toBe(true);
      expect(L.fieldShown(P({ name: 'X' }), {})).toBe(true);
    });
    it('Recording is required only for Source = Recording; hidden fields are not checked', () => {
      expect(L.formProblems(sceneCmd, { EVAL_DATA: 'remote', EVAL_SCENE: '', EVAL_SCENE_START: 'abc' }).length).toBe(0);
      expect(L.formProblems(sceneCmd, { EVAL_DATA: 'scene', EVAL_SCENE: '' }).join()).toContain('Recording is required');
      expect(L.formProblems(sceneCmd, { EVAL_DATA: 'scene', EVAL_SCENE: '/rec/x.scene', EVAL_SCENE_START: 'abc' }).join()).toContain('whole number');
      expect(L.formProblems(sceneCmd, { EVAL_DATA: 'scene', EVAL_SCENE: '/rec/x.scene', EVAL_SCENE_START: '10' }).length).toBe(0);
    });
    it('a Source change that crosses Recording redraws the form; a malformed rule never hides a field', () => {
      expect(L.crossesScene('remote', 'scene')).toBe(true);
      expect(L.crossesScene('scene', 'local')).toBe(true);
      expect(L.crossesScene('remote', 'local')).toBe(false);
      expect(L.crossesScene('scene', 'scene')).toBe(false);
      expect(L.crossesScene(undefined, 'scene')).toBe(true);
      const store = P({ name: 'NIGHT_STORE', when: 'NIGHT_MODE!=tune' });   // Tune needs no results folder: its line goes when the mode is chosen
      expect(L.shownChanges([store], { NIGHT_MODE: 'night' }, { NIGHT_MODE: 'tune' })).toBe(true);
      // the run is named after its config, with what the user adds; another config keeps the addition
      const cmd = /** @type {any} */ ({ params: [{ name: 'C', role: 'config', kind: 'config', default: 'gt' }, { name: 'N', role: 'run_name', kind: 'name', default: 'night' }] });
      expect(L.initialValues(cmd, undefined)).toEqual({ C: 'gt', N: 'gt' });
      expect(L.runNamed(cmd, { C: 'gt', N: 'full_run_old' }).N).toBe('gt');   // Run the night from a rehearsal with an older name
      expect(L.initialValues(cmd, { C: 'gt', N: 'gt_new lidar' }).N).toBe('gt_new_lidar');
      expect(L.withConfig(cmd, { C: 'gt', N: 'gt_a' }, 'gt_light')).toEqual({ C: 'gt_light', N: 'gt_light_a' });
      expect(`${L.runNameOf('gt', ' _../x ')}|${L.runNameOf('gt', '')}|${L.nameSuffix('other_a', 'gt')}`).toBe('gt_x|gt|');
      expect(L.shownChanges([store], { NIGHT_MODE: 'night' }, { NIGHT_MODE: 'rehearse' })).toBe(false);
      // what kind of run it is stands before the name, so another mode draws the form again
      expect(`${L.typedName('rehearse', 'gt')}|${L.typedName('night', 'gt_a')}`).toBe('rehearse_gt|nightly_gt_a');
      expect(L.shownChanges([store, P({ name: 'NIGHT_MODE', role: 'mode' }), P({ name: 'N', role: 'run_name' })], { NIGHT_MODE: 'night' }, { NIGHT_MODE: 'rehearse' })).toBe(true);
      expect(L.fieldShown(P({ name: 'X', when: 'EVAL_DATA' }), {})).toBe(true);
      expect(L.fieldShown(P({ name: 'X', when: 'A=b=c' }), {})).toBe(true);
    });
    it('the Source panel has a Recording row without a reference path', () => {
      const rows = L.sourceRows(['remote', 'scene'], { state: 'probing' }, 'TEST');
      const r = rows.find((/** @type {any} */ x) => x.value === 'scene');
      expect(r.title).toBe('Recording (.scene)');
      expect(r.detail).toContain('no ground truth');
      expect(JSON.stringify(L.sourceFields(sceneCmd).choices)).toBe(JSON.stringify(['remote', 'local', 'mirror', 'scene']));
    });
  });

  describe('launcher.api', () => {
    it('builds urls, sends JSON, maps error envelopes', async () => {
      /** @type {any[]} */ const calls = [];
      const fake = async (/** @type {string} */ url, /** @type {any} */ init) => {
        calls.push({ url, init });
        if (url.includes('/start')) return new Response(JSON.stringify({ error: { message: 'a GPU command is already running (x)', code: 'bad_request' } }), { status: 400 });
        return new Response(JSON.stringify({ ok: 1 }), { status: 200 });
      };
      const api = new LauncherApi('http://127.0.0.1:8765/', /** @type {any} */ (fake));
      await api.log('20261130_101010_52_sensors_remote_config', -1);
      expect(calls[0].url).toBe('http://127.0.0.1:8765/api/x/launcher/log?run=20261130_101010_52_sensors_remote_config&offset=-1');
      await api.stop('r1');
      expect(calls[1].init.method).toBe('POST');
      expect(calls[1].init.headers['Content-Type']).toBe('application/json');
      expect(JSON.parse(calls[1].init.body).run).toBe('r1');
      let err = null;
      try { await api.start('full_trifocal_remote', {}); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).status).toBe(400);
      expect(/already running/.test(/** @type {any} */ (err).message)).toBe(true);
      expect(api.url('file', { run: 'a b', path: 'report/x.md' })).toBe('http://127.0.0.1:8765/api/x/launcher/file?run=a%20b&path=report%2Fx.md');
    });
  });
}
