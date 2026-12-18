// @ts-check
/** Run Control Recent setups: pure logic (launcher_setups_logic.js) and the API client URLs (launcher_api.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const S = await import(base + 'js/tabs/ext/launcher_setups_logic.js');
  const { LauncherApi } = await import(base + 'js/tabs/ext/launcher_api.js');
  const P = (/** @type {any} */ o) => ({ label: o.name, kind: 'text', required: false, help: '', choices: [], advanced: false, default: '', default_source: 'script', ...o });
  const SPLITS = ['TEST', 'VAL', 'TRAIN'];
  const evalCmd = {
    id: 'eval_capture', title: 'Evaluate a checkpoint', script: 'x.sh', group: 'G', description: '', needs: [], duration: '', opens: '',
    params: [P({ name: 'EVAL_CONFIG', kind: 'config', role: 'config' }), P({ name: 'EVAL_CHECKPOINT_PATH', kind: 'file', role: 'checkpoint' }),
      P({ name: 'EVAL_DATA', kind: 'choice', role: 'source', choices: ['remote', 'local', 'mirror'], default: 'remote' }),
      P({ name: 'EVAL_SPLIT', kind: 'split', role: 'split', choices: SPLITS, default: 'TEST' }), P({ name: 'SPLIT_SHA', kind: 'sha', role: 'split_sha' }),
      P({ name: 'LOCAL_DATA_ROOT', kind: 'dir', role: 'data_root' }), P({ name: 'EVAL_FRAMES', kind: 'int', default: '20' })],
  };
  const valCmd = {
    ...evalCmd, id: 'validate', title: 'Validate a checkpoint',
    params: [P({ name: 'VAL_PRESET', kind: 'preset', choices: ['', 'gt_remote'], replaces: ['VAL_CONFIG', 'VAL_DATA', 'VAL_SPLIT'] }),
      P({ name: 'VAL_CONFIG', kind: 'config', role: 'config' }), P({ name: 'VAL_CHECKPOINT_PATH', kind: 'file', role: 'checkpoint' }),
      P({ name: 'VAL_DATA', kind: 'choice', role: 'source', choices: ['remote', 'local'], default: 'remote' }),
      P({ name: 'VAL_SPLIT', kind: 'split', role: 'split', choices: SPLITS, default: 'TEST' }), P({ name: 'LOCAL_DATA_ROOT', kind: 'dir', role: 'data_root' })],
  };
  const headCmd = { ...evalCmd, id: 'head_replay', title: 'Head-only re-run',
    params: [P({ name: 'HR_FROM_RUN', kind: 'run' }), P({ name: 'EVAL_CHECKPOINT_PATH', kind: 'file', role: 'checkpoint', advanced: true })] };
  const sensorsLocal = { ...evalCmd, id: 'sensors_local', title: 'Sensor data, local',
    params: [P({ name: 'SENSOR_CONFIG', kind: 'config', role: 'config' }), P({ name: 'LOCAL_SPLIT', kind: 'split', role: 'split', choices: SPLITS }),
      P({ name: 'LOCAL_DATA_ROOT', kind: 'dir', role: 'data_root' })] };
  const setup = (/** @type {any} */ o = {}) => ({ id: 'a1', config: 'cfg_a', checkpoint: '/ck/a.ckpt', checkpoint_role: true, source: 'local', data_root: '/data/x', split: 'VAL',
    split_sha: 'abcdef1', commands: ['eval_capture'], first_at: 100, last_at: 200, uses: 2, pinned: false, fits: true, why: '',
    status: { checkpoint: 'ok', data_root: 'ok' }, ...o });
  const blank = (/** @type {any} */ c) => Object.fromEntries(c.params.map((/** @type {any} */ p) => [p.name, p.default || '']));

  describe('launcher.setups.scene', () => {
    const sceneCmd = { ...evalCmd, params: [...evalCmd.params.map((/** @type {any} */ p) => (p.name === 'EVAL_DATA' ? { ...p, choices: ['remote', 'local', 'mirror', 'scene'] } : p)),
      P({ name: 'EVAL_SCENE', kind: 'file', role: 'scene_file' })] };
    const sceneSetup = (/** @type {any} */ o = {}) => setup({ source: 'scene', data_root: '', scene: '/rec/fake.scene', split: '', split_sha: '', status: { checkpoint: 'ok', data_root: 'n/a', scene: 'ok' }, ...o });
    it('Load fills the recording of a scene setup', () => {
      const r = S.applySetup(sceneCmd, blank(sceneCmd), sceneSetup());
      expect(r.values.EVAL_DATA).toBe('scene');
      expect(r.values.EVAL_SCENE).toBe('/rec/fake.scene');
      expect(r.skipped.length).toBe(0);
    });
    it('a recording that is gone is skipped with a reason; a command without Recording skips the source', () => {
      const gone = S.applySetup(sceneCmd, blank(sceneCmd), sceneSetup({ status: { checkpoint: 'ok', data_root: 'n/a', scene: 'missing' } }));
      expect(gone.skipped.some((/** @type {any} */ x) => x.role === 'scene_file')).toBe(true);
      expect(gone.values.EVAL_SCENE).toBe('');
      const plain = S.applySetup(valCmd, blank(valCmd), sceneSetup());
      expect(plain.skipped.some((/** @type {any} */ x) => x.role === 'source')).toBe(true);
    });
    it('the row says Recording and shows the file', () => {
      const l = S.setupLabel(sceneSetup());
      expect(l.text).toContain('Recording (.scene)');
      expect(l.title).toContain('recording: /rec/fake.scene');
    });
  });

  describe('launcher.setups.apply', () => {
    it('fills every role of an evaluate form and leaves the other fields alone', () => {
      const r = S.applySetup(evalCmd, { ...blank(evalCmd), EVAL_FRAMES: '7' }, setup());
      expect(r.values).toEqual({ EVAL_CONFIG: 'cfg_a', EVAL_CHECKPOINT_PATH: '/ck/a.ckpt', EVAL_DATA: 'local', EVAL_SPLIT: 'VAL', SPLIT_SHA: 'abcdef1',
        LOCAL_DATA_ROOT: '/data/x', EVAL_FRAMES: '7' });
      expect(r.skipped.length).toBe(0);
      expect(r.filled.map((/** @type {any} */ f) => f.role).join()).toBe('config,checkpoint,source,data_root,split,split_sha');
    });
    it('never fills a checkpoint or a data folder that no longer exists', () => {
      const r = S.applySetup(evalCmd, { ...blank(evalCmd), EVAL_CHECKPOINT_PATH: '/mine.ckpt', LOCAL_DATA_ROOT: '/mine' },
        setup({ status: { checkpoint: 'missing', data_root: 'missing' } }));
      expect(r.values.EVAL_CHECKPOINT_PATH).toBe('/mine.ckpt');
      expect(r.values.LOCAL_DATA_ROOT).toBe('/mine');
      expect(r.values.EVAL_CONFIG).toBe('cfg_a');
      expect(r.skipped.map((/** @type {any} */ s) => s.role).join()).toBe('checkpoint,data_root');
    });
    it('an unknown status (slow disk) still fills', () => {
      const r = S.applySetup(evalCmd, blank(evalCmd), setup({ status: { checkpoint: 'unknown', data_root: 'unknown' } }));
      expect(r.values.EVAL_CHECKPOINT_PATH).toBe('/ck/a.ckpt');
    });
    it('a mirror setup is skipped for Validate, which has no mirror', () => {
      const r = S.applySetup(valCmd, { ...blank(valCmd), VAL_DATA: 'local' }, setup({ source: 'mirror', data_root: '' }));
      expect(r.values.VAL_DATA).toBe('local');
      expect(r.values.VAL_CONFIG).toBe('cfg_a');
      expect(r.skipped.map((/** @type {any} */ s) => s.role).join()).toBe('source');
      expect(r.skipped[0].why).toBe('Validate a checkpoint has no Mirror source');
    });
    it('a chosen preset is cleared when the setup fills what it replaces', () => {
      const r = S.applySetup(valCmd, { ...blank(valCmd), VAL_PRESET: 'gt_remote' }, setup());
      expect(r.values.VAL_PRESET).toBe('');
      expect(r.values.VAL_CONFIG).toBe('cfg_a');
      expect(r.notes.length).toBe(1);
      const none = S.applySetup(valCmd, blank(valCmd), setup());
      expect(none.notes.length).toBe(0);
    });
    it('a split the command does not list is skipped', () => {
      const r = S.applySetup(evalCmd, { ...blank(evalCmd), EVAL_SPLIT: 'TEST' }, setup({ split: 'TINY_VAL' }));
      expect(r.values.EVAL_SPLIT).toBe('TEST');
      expect(r.skipped.map((/** @type {any} */ s) => s.role).join()).toBe('split');
    });
    it('Head-only re-run takes the checkpoint only', () => {
      const r = S.applySetup(headCmd, { HR_FROM_RUN: 'run_a', EVAL_CHECKPOINT_PATH: '' }, setup());
      expect(r.values).toEqual({ HR_FROM_RUN: 'run_a', EVAL_CHECKPOINT_PATH: '/ck/a.ckpt' });
    });
    it('a remote setup leaves the data root alone', () => {
      const r = S.applySetup(evalCmd, { ...blank(evalCmd), LOCAL_DATA_ROOT: '/mine' }, setup({ source: 'remote', data_root: '' }));
      expect(r.values.LOCAL_DATA_ROOT).toBe('/mine');
      expect(r.values.EVAL_DATA).toBe('remote');
    });
    it('an empty checkpoint: the env.local.sh default clears the field, no checkpoint field at all leaves it alone', () => {
      const cur = { ...blank(evalCmd), EVAL_CHECKPOINT_PATH: '/mine.ckpt' };
      const def = S.applySetup(evalCmd, cur, setup({ checkpoint: '', checkpoint_role: true }));
      expect(def.values.EVAL_CHECKPOINT_PATH).toBe('');
      expect(def.filled.some((/** @type {any} */ f) => f.role === 'checkpoint')).toBe(true);
      const none = S.applySetup(evalCmd, cur, setup({ checkpoint: '', checkpoint_role: false }));
      expect(none.values.EVAL_CHECKPOINT_PATH).toBe('/mine.ckpt');
      expect(S.applySetup(evalCmd, cur, setup({ checkpoint: '' , checkpoint_role: undefined })).values.EVAL_CHECKPOINT_PATH).toBe('/mine.ckpt');
    });
    it('the row of a default-checkpoint setup is current only while the checkpoint is empty', () => {
      const s = setup({ checkpoint: '', checkpoint_role: true });
      const v = S.applySetup(evalCmd, blank(evalCmd), s).values;
      expect(S.setupMatches(evalCmd, v, s)).toBe(true);
      expect(S.setupMatches(evalCmd, { ...v, EVAL_CHECKPOINT_PATH: '/mine.ckpt' }, s)).toBe(false);
    });
    it('the automatic overlay never fills an advanced checkpoint (Head-only re-run), a manual Load still does', () => {
      const cur = { HR_FROM_RUN: 'run_a', EVAL_CHECKPOINT_PATH: '' };
      expect(S.applySetup(headCmd, cur, setup(), { auto: true }).filled.length).toBe(0);
      expect(S.applySetup(headCmd, cur, setup()).values.EVAL_CHECKPOINT_PATH).toBe('/ck/a.ckpt');
      expect(S.applySetup(evalCmd, blank(evalCmd), setup(), { auto: true }).values.EVAL_CONFIG).toBe('cfg_a');
    });
    it('a local setup with the config\'s own path clears the data root', () => {
      const r = S.applySetup(evalCmd, { ...blank(evalCmd), LOCAL_DATA_ROOT: '/mine' }, setup({ data_root: '' }));
      expect(r.values.LOCAL_DATA_ROOT).toBe('');
    });
    it('a command with a fixed source reads only the setups of that source (data root of local)', () => {
      const r = S.applySetup(sensorsLocal, blank(sensorsLocal), setup());
      expect(r.values.LOCAL_DATA_ROOT).toBe('/data/x');
      expect(r.values.SENSOR_CONFIG).toBe('cfg_a');
      const rem = S.applySetup(sensorsLocal, { ...blank(sensorsLocal), LOCAL_DATA_ROOT: '/mine' }, setup({ source: 'remote', data_root: '' }));
      expect(rem.values.LOCAL_DATA_ROOT).toBe('/mine');
    });
    it('matches: the row of the current values is marked, preset-replaced fields are ignored', () => {
      const s = setup();
      expect(S.setupMatches(evalCmd, S.applySetup(evalCmd, blank(evalCmd), s).values, s)).toBe(true);
      expect(S.setupMatches(evalCmd, { ...S.applySetup(evalCmd, blank(evalCmd), s).values, EVAL_SPLIT: 'TEST' }, s)).toBe(false);
      expect(S.setupMatches(evalCmd, blank(evalCmd), s)).toBe(false);
      const v = { ...S.applySetup(valCmd, blank(valCmd), s).values, VAL_PRESET: 'gt_remote', VAL_CONFIG: 'other', VAL_DATA: 'remote', VAL_SPLIT: 'TEST' };
      expect(S.setupMatches(valCmd, v, s)).toBe(true);    // config / source / split come from the preset: ignored
      expect(S.setupMatches(valCmd, { ...v, VAL_CHECKPOINT_PATH: '/other.ckpt' }, s)).toBe(false);   // the checkpoint is not replaced
    });
  });

  describe('launcher.setups.default', () => {
    const a = setup({ id: 'a', last_at: 300 });
    const b = setup({ id: 'b', last_at: 500 });
    it('the newest fitting setup wins when it is newer than the command\'s own last Start', () => {
      expect(S.pickDefault(valCmd, {}, 400, [a, b]).id).toBe('b');
      expect(S.pickDefault(valCmd, {}, null, [a, b]).id).toBe('b');            // never started: older than anything
      expect(S.pickDefault(valCmd, {}, 500, [a, b])).toBeNull();               // equal: its own Start was the newest
      expect(S.pickDefault(valCmd, {}, 900, [a, b])).toBeNull();
    });
    it('no automatic setup for Head-only re-run, none whose checkpoint is gone', () => {
      expect(S.pickDefault(headCmd, {}, null, [setup({ last_at: 900 })])).toBeNull();
      const gone = setup({ id: 'g', last_at: 900, status: { checkpoint: 'missing' } });
      expect(S.pickDefault(valCmd, {}, null, [gone, a]).id).toBe('a');
      expect(S.pickDefault(valCmd, {}, null, [gone])).toBeNull();
      expect(S.pickDefault(valCmd, {}, null, [{ ...gone, checkpoint: '', checkpoint_role: true }]).id).toBe('g');   // the default is not a file
    });
    it('setups that do not fit are not offered, nor after a preset Start', () => {
      expect(S.pickDefault(valCmd, {}, 100, [{ ...b, fits: false }, a]).id).toBe('a');
      expect(S.pickDefault(valCmd, {}, 100, [{ ...b, fits: false }])).toBeNull();
      expect(S.pickDefault(valCmd, { VAL_PRESET: 'gt_remote' }, 100, [a, b])).toBeNull();
      expect(S.pickDefault(valCmd, { VAL_PRESET: '' }, 100, [a, b]).id).toBe('b');
      expect(S.pickDefault(valCmd, {}, 100, [])).toBeNull();
    });
  });

  describe('launcher.setups.text', () => {
    it('shortens paths in the middle and keeps everything in the tooltip', () => {
      const long = '/mnt/data/experiments/very/long/folder/name/that/goes/on/checkpoints/epoch_0042.ckpt';
      const t = S.shortenMiddle(long, 40);
      expect(t.length).toBe(40);
      expect(t.includes('…')).toBe(true);
      expect(t.endsWith('epoch_0042.ckpt')).toBe(true);
      expect(S.shortenMiddle('/a/b.ckpt', 40)).toBe('/a/b.ckpt');
      const l = S.setupLabel(setup({ checkpoint: long }));
      expect(l.text.startsWith('cfg_a · ')).toBe(true);
      expect(l.text.includes('Local folder: /data/x')).toBe(true);
      expect(l.title.includes(long)).toBe(true);
      expect(l.title.includes('split SHA: abcdef1')).toBe(true);
      expect(S.setupLabel(setup({ checkpoint: '', source: 'remote', data_root: '' })).title.includes('default of env.local.sh; Load clears the field')).toBe(true);
      expect(S.setupLabel(setup({ checkpoint: '', checkpoint_role: false })).title.includes('not used by the command')).toBe(true);
    });
    it('age in words', () => {
      expect(S.setupAge(1000, 1030)).toBe('just now');
      expect(S.setupAge(1000, 1000 + 600)).toBe('10 min ago');
      expect(S.setupAge(1000, 1000 + 7200)).toBe('2 h ago');
      expect(S.setupAge(1000, 1000 + 3 * 86400)).toBe('3 d ago');
    });
  });

  describe('launcher.setups.suggestions', () => {
    it('checkpoints of the recent setups, the same config first, none that are gone', () => {
      const ck = evalCmd.params[1];
      const list = [setup({ id: '1', config: 'cfg_b', checkpoint: '/ck/b.ckpt' }), setup({ id: '2', config: 'cfg_a', checkpoint: '/ck/a.ckpt' }),
        setup({ id: '3', config: 'cfg_a', checkpoint: '/ck/gone.ckpt', status: { checkpoint: 'missing' } }), setup({ id: '4', config: 'cfg_a', checkpoint: '' }),
        setup({ id: '5', config: 'cfg_a', checkpoint: '/ck/a.ckpt', source: 'remote' })];
      expect(S.checkpointSuggestions(ck, list, 'cfg_a').join()).toBe('/ck/a.ckpt,/ck/b.ckpt');
      expect(S.checkpointSuggestions(evalCmd.params[0], list, 'cfg_a').length).toBe(0);
    });
  });

  describe('launcher.setups.migration', () => {
    it('moves the browser\'s Source memory once, keeping only valid entries', () => {
      expect(S.migrationPayload(null)).toBeNull();
      expect(S.migrationPayload('')).toBeNull();
      expect(S.migrationPayload('{not json')).toBeNull();
      expect(S.migrationPayload('[1]')).toBeNull();
      expect(S.migrationPayload('{}')).toBeNull();
      expect(S.migrationPayload('{"cfg a":"local","cfg_b":"ftp","cfg_c":3}')).toBeNull();
      expect(S.migrationPayload('{"cfg_a":"local","cfg_b":"mirror","bad name":"remote","cfg_c":"ftp"}')).toEqual({ source_by_config: { cfg_a: 'local', cfg_b: 'mirror' } });
      const big = JSON.stringify(Object.fromEntries(Array.from({ length: 300 }, (_x, i) => [`c${i}`, 'local'])));
      expect(Object.keys(S.migrationPayload(big)?.source_by_config || {}).length).toBe(200);
    });
  });

  describe('launcher.setups.api', () => {
    it('urls and bodies', async () => {
      /** @type {{url: string, init: any}[]} */ const calls = [];
      const api = new LauncherApi('', /** @type {any} */ (async (/** @type {string} */ url, /** @type {any} */ init) => { calls.push({ url, init }); return { ok: true, text: async () => '{"ok":true}' }; }));
      await api.setups('validate');
      await api.pinSetup('a1', true);
      await api.forgetSetup('a1');
      await api.forgetSetup({ all: true });
      await api.importSources({ cfg_a: 'local' });
      expect(calls[0].url).toBe('/api/x/launcher/setups?command=validate');
      expect(calls[0].init.method).toBe('GET');
      expect(calls[1].url).toBe('/api/x/launcher/setups/pin');
      expect(JSON.parse(calls[1].init.body)).toEqual({ id: 'a1', pinned: true });
      expect(JSON.parse(calls[2].init.body)).toEqual({ id: 'a1' });
      expect(JSON.parse(calls[3].init.body)).toEqual({ all: true, pinned_too: false });
      expect(calls[4].url).toBe('/api/x/launcher/setups/import');
      expect(JSON.parse(calls[4].init.body)).toEqual({ source_by_config: { cfg_a: 'local' } });
    });
  });
}
