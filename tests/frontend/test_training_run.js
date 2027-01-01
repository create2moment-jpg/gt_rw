// @ts-check
/** "Training run id" of Run Control: what the box says, why Start is off, and which checkpoint gets into the form. The bridge is a fake: no network. */
import { describe, it, expect } from './runner.js';

const assert = (/** @type {any} */ ok, /** @type {any} */ why = '') => { if (!ok) throw new Error(`not so: ${why}`); };
const assertEqual = (/** @type {any} */ got, /** @type {any} */ want, /** @type {any} */ _why = '') => expect(got).toEqual(want);
const OK = { enabled: true, available: true, runnable: true, launch_allowed: true, needs_confirm: true, confirmed: true, program: '/mf', single_file: true };
const LAST = { path: '/c/r1/last.ckpt', rel_path: 'outputs/last.ckpt', size: 10 }, STEP = { path: '/c/r1/epoch=1-step=20.ckpt', rel_path: 'outputs/epoch=1-step=20.ckpt', size: 10 };
const FOUND = { run: 'r1', run_id: 'r1', checkpoint: LAST, checkpoints: [STEP, LAST] };
const wait = async (/** @type {() => boolean} */ test) => { for (let i = 0; i < 200 && !test(); i++) await new Promise((r) => setTimeout(r, 20)); assert(test(), 'it did not come'); };

/** @param {string} base */
export async function register(base) {
  const { bridgeProblem, chosenFile, emptyState, remoteCheckpoints, trainingText, trainingView } = await import(base + 'js/tabs/ext/training_run_logic.js');
  const { createTrainingRun } = await import(base + 'js/tabs/ext/training_run.js');
  const { checkpointWords, plainName, shortRun } = await import(base + 'js/tabs/ext/result_layers_logic.js');
  const { identityText } = await import(base + 'js/tabs/ext/identity.js');
  const { rowMeta } = await import(base + 'js/tabs/ext/result_layers_model.js');
  const state = (o = {}) => ({ ...emptyState('r1', OK), asked: true, ...o });

  describe('training run id', () => {
    it('nothing typed: a file as before, Start is free', () => {
      assertEqual(trainingView(null, '', '/x/a.ckpt'), { text: '', kind: '', actions: [], blocked: '' });
    });

    it('a wrong id is said and never asked for', () => {
      for (const bad of ['../x', '-x', 'a b', 'a/b', '--path=x', 'a:b:c', 'x'.repeat(129)]) assert(trainingView(null, bad, '').blocked.startsWith('A run id has letters'), bad);
    });

    it('last.ckpt is taken, a checkpoint of the run that was chosen stays', () => {
      assertEqual(chosenFile(state({ found: FOUND }), ''), LAST.path);
      assertEqual(chosenFile(state({ found: FOUND }), STEP.path), STEP.path);
      assertEqual(chosenFile(state({ found: FOUND }), '/other/last.ckpt'), LAST.path);
      assertEqual(chosenFile(state(), '/other/last.ckpt'), '');
    });

    it('Start is off until the file is a checkpoint of this run', () => {
      assertEqual(trainingView(state({ found: FOUND }), 'r1', LAST.path).blocked, '');
      assert(trainingView(state({ found: FOUND }), 'r1', '/other/last.ckpt').blocked.includes('not a checkpoint of this training run'));
      assert(trainingView(state(), 'r1', '/other/last.ckpt').blocked.includes('download its checkpoint first'));
      assert(trainingView(state({ found: FOUND }), 'r2', LAST.path).blocked, 'the answer is about another run');
    });

    it('not here yet: one button; while it loads: how far, and Cancel', () => {
      assertEqual(trainingView(state(), 'r1', '').actions, ['download', 'others']);
      assertEqual(trainingView(state({ status: { ...OK, single_file: false } }), 'r1', '').actions, ['download']);
      const job = { id: 'j', run: 'r1', state: 'running', steps: ['checkpoint_only'], elapsed_s: 5 };
      const v = trainingView(state({ job }), 'r1', '');
      assert(v.text.includes('downloading') && v.blocked, v.text);
      assertEqual(v.actions, ['cancel']);
    });

    it('Model Forensic missing, off, not confirmed or closed: one sentence and its page', () => {
      for (const st of [{ enabled: false }, { enabled: true, available: false, reason: 'x' }, { ...OK, confirmed: false }, { ...OK, launch_allowed: false }]) {
        const v = trainingView(state({ status: st }), 'r1', '');
        assert(bridgeProblem(st) && v.text === bridgeProblem(st) && v.blocked, JSON.stringify(v));
        assertEqual(v.actions, ['setup']);
      }
      assertEqual(trainingView(state({ status: { ...OK, confirmed: false }, found: FOUND }), 'r1', LAST.path).blocked, '', 'a file that is here needs no program');
    });

    it('a failed download says why and can be started again', () => {
      const v = trainingView(state({ job: { id: 'j', run: 'r1', state: 'failed', finished: true, error: 'no space', steps: ['checkpoint_only'] } }), 'r1', '');
      assertEqual([v.text, v.kind, v.actions[0]], ['no space', 'warn', 'download']);
    });

    it('only checkpoints that are not here are offered from the list', () => {
      const files = [{ ref: 'r1::a/last.ckpt', path: 'a/last.ckpt', stage: '', cached: true }, { ref: 'r1::a/step=5.ckpt', path: 'a/step=5.ckpt', stage: '' }, { ref: 'r1::a/log.txt', path: 'a/log.txt', stage: '' }];
      assertEqual(remoteCheckpoints(state({ remote: files })).map((/** @type {any} */ f) => f.ref), ['r1::a/step=5.ckpt']);
    });

    it('the box downloads, fills the form and frees Start', async () => {
      let run = 'r1', file = '', here = false, polls = 0;
      /** @type {string[]} */ const calls = [];
      const api = {
        status: async () => OK, jobs: async () => ({ jobs: [] }),
        resolve: async (/** @type {string} */ r) => { calls.push(`resolve ${r}`); if (!here) throw Object.assign(new Error('not downloaded'), { status: 404 }); return FOUND; },
        start: async (/** @type {string} */ r, /** @type {string} */ profile) => { calls.push(`start ${r} ${profile}`); return { id: 'j', run: r, state: 'running', steps: [profile], elapsed_s: 0 }; },
        job: async () => { polls++; here = true; return { id: 'j', run: 'r1', state: 'done', finished: true, steps: ['checkpoint_only'] }; },
      };
      const box = createTrainingRun(/** @type {any} */ ({ client: {}, navigate: () => {} }), { run: () => run, file: () => file, fill: (/** @type {string} */ p) => { file = p; box.sync(); }, changed: () => {} }, /** @type {any} */ (api));
      box.sync();
      assert(box.blocked(), 'still looking');
      await wait(() => !!box.el.querySelector('.btn-primary'));
      assert(!calls.some((c) => c.startsWith('start')), 'nothing is downloaded without the button');
      /** @type {HTMLButtonElement} */ (box.el.querySelector('.btn-primary')).click();
      await wait(() => file !== '');
      assertEqual([file, box.blocked(), polls], [LAST.path, '', 1]);
      assert(calls.includes('start r1 checkpoint_only'));
      assertEqual(box.text(), 'r1 · last.ckpt');
      run = '';
      box.sync();
      assertEqual([box.blocked(), box.el.hidden], ['', true]);
      box.unmount();
    });

    it('the config of the training: into the form when the run was just chosen, only offered when a form is opened again', async () => {
      const api = { status: async () => OK, jobs: async () => ({ jobs: [] }), resolve: async () => ({ ...FOUND, config_name: 'gt_light' }) };
      /** @param {string[]} list @param {boolean} typed */
      const open = async (list, typed) => {
        const f = { config: 'gt', file: LAST.path };
        const box = createTrainingRun(/** @type {any} */ ({ client: {}, navigate: () => {} }), { run: () => 'r1', file: () => f.file, fill: (p) => { f.file = p; }, changed: () => {},
          config: () => f.config, hasConfig: (c) => list.includes(c), fillConfig: (c) => { f.config = c; box.sync(); } }, /** @type {any} */ (api));
        if (typed) box.typed();
        box.sync();
        await wait(() => !!box.el.querySelector('.lc-training-config'));
        return { box, f, said: () => box.el.querySelector('.lc-training-config')?.textContent || '' };
      };
      const chosen = await open(['gt', 'gt_light'], true);
      assertEqual([chosen.f.config, chosen.said()], ['gt_light', 'Trained with the config above.']);
      const again = await open(['gt', 'gt_light'], false);
      assertEqual(again.f.config, 'gt', 'a config chosen on purpose stays');
      /** @type {HTMLButtonElement} */ (again.box.el.querySelector('.lc-training-config button')).click();
      assertEqual([again.f.config, again.said()], ['gt_light', 'Trained with the config above.']);
      const branch = await open(['gt'], true);
      assert(branch.f.config === 'gt' && branch.said().includes('does not have'), branch.said());
      for (const x of [chosen, again, branch]) x.box.unmount();
    });
  });

  describe('a start without a look at the form', () => {
    /** @param {any} o the bridge: status, resolve @param {{file?: string}} [form] */
    const boxOf = (o, form = {}) => {
      const f = { run: 'r1', file: form.file ?? LAST.path };
      const api = { status: async () => OK, jobs: async () => ({ jobs: [] }), resolve: async () => FOUND, ...o };
      const box = createTrainingRun(/** @type {any} */ ({ client: {}, navigate: () => {} }), { run: () => f.run, file: () => f.file, fill: (/** @type {string} */ p) => { f.file = p; box.sync(); }, changed: () => {} }, /** @type {any} */ (api));
      return { box, f };
    };

    it('waits for the look into the downloads; then the pair is known', async () => {
      const { box } = boxOf({});
      box.sync();
      assert(box.blocked(), 'right after a reload nothing is known');
      assertEqual([await box.ready(), box.blocked()], ['', '']);
      box.unmount();
    });

    it('no id: nothing to wait for', async () => {
      const { box, f } = boxOf({ status: async () => { throw new Error('asked'); } });
      f.run = '';
      assertEqual(await box.ready(), '');
      box.unmount();
    });

    it('no answer in time, a failed look and a file of another training are a no with the reason', async () => {
      const slow = boxOf({ resolve: () => new Promise(() => {}) });
      assert((await slow.box.ready(60)).includes('could not be looked up within'), 'bounded');
      assert(slow.box.blocked(), 'and Start stays off');
      let broken = true;
      const bad = boxOf({ resolve: async () => { if (broken) throw new Error('disk gone'); return FOUND; } });
      assert((await bad.box.ready()).includes('disk gone'));
      broken = false;
      assertEqual(await bad.box.ready(), '', 'the next press looks again');
      const other = boxOf({}, { file: '/other/last.ckpt' });
      assert((await other.box.ready()).includes('/other/last.ckpt) is not one of this training run'), 'another file in its place is another model');
      const none = boxOf({ resolve: async () => { throw Object.assign(new Error('x'), { status: 404 }); } });
      assert((await none.box.ready()).includes('download its checkpoint first'));
      for (const x of [slow, bad, other, none]) x.box.unmount();
    });

    /** Run Control on a page of its own with a night that ended early. @param {string} file its checkpoint @param {(started: any[], said: string[]) => boolean} until */
    const pressContinue = async (file, until) => {
      const { mount } = await import(base + 'js/tabs/ext/launcher.js');
      const { NIGHT_COMMAND } = await import(base + 'js/tabs/ext/overnight_logic.js');
      const p = (/** @type {string} */ name, o = {}) => ({ name, label: name, kind: 'text', default: '', help: '', ...o });
      const night = { id: NIGHT_COMMAND, title: 'Overnight', group: 'g', script: 'x.sh', daily: true, needs: [], description: 'd', duration: '1 min', params: [p('NIGHT_MODE', { default: 'night' }), p('NIGHT_TRAINING_RUN', { role: 'training_run' }), p('NIGHT_CHECKPOINT', { role: 'checkpoint' })] };
      const values = { NIGHT_MODE: 'night', NIGHT_TRAINING_RUN: 'r1', NIGHT_CHECKPOINT: file };
      const row = { name: 'n1', command: NIGHT_COMMAND, status: 'failed', exit_code: 1, started: 1, facts: { mode: 'night', store: '/s' } };
      /** @type {any[]} */ const started = [];
      /** @type {string[]} */ const said = [];
      const answers = /** @type {Record<string, any>} */ ({ 'launcher/catalog': { commands: [night], can_launch: true, reason: '', migrated: { source_by_config_local: true } }, 'launcher/runs': { runs: [row], jobs: [] },
        'launcher/log': { text: 'overnight.py\n', offset: 13 }, 'launcher/run_values': { run: 'n1', command: NIGHT_COMMAND, values }, 'launcher/setups': { items: [], max: 5, pin_max: 5 },
        'mf_bridge/status': OK, 'mf_bridge/downloads': { jobs: [] }, 'launcher/start': { job: 'j1', group: 7 }, 'launcher/job': { text: '' } });
      const real = window.fetch, onError = (/** @type {any} */ e) => said.push(String((e.reason && e.reason.stack) || e.reason));
      window.fetch = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => {
        const path = String(u).split('/api/x/')[1].split('?')[0];
        if (path === 'launcher/start') started.push(JSON.parse(o.body));
        const doc = answers[path] || (path.startsWith('mf_bridge/') ? FOUND : {});
        return new Response(JSON.stringify(doc), { status: 200, headers: { 'Content-Type': 'application/json' } });
      });
      const host = document.createElement('div'), states = /** @type {any} */ ({ launcher: { run: 'n1', auto: false } });
      document.body.append(host);
      const { bus } = await import(base + 'js/core/events.js'), off = bus.on('toast', (/** @type {any} */ m) => said.push(m.message));
      window.addEventListener('unhandledrejection', onError);
      const ctx = /** @type {any} */ ({ client: { base: '' }, tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}), bus: { emit: (/** @type {string} */ _k, /** @type {any} */ m) => said.push(m.message), on: () => () => {} }, navigate: () => {} });
      const page = mount(host, ctx);
      const button = () => /** @type {HTMLButtonElement | undefined} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'Continue'));
      try {
        try { await wait(() => !!button()); } catch { throw new Error(`no button: ${said.join(' | ')}`); }
        /** @type {HTMLButtonElement} */ (button()).click();
        try { await wait(() => until(started, said)); } catch { throw new Error(`said: ${said.join(' | ')}`); }
      } finally { page.unmount(); off(); window.removeEventListener('unhandledrejection', onError); window.fetch = real; host.remove(); }
      return { started, said };
    };

    it('"Continue" in Run Control starts the pair of that run', async () => {
      const { started } = await pressContinue(LAST.path, (s) => s.length > 0);
      assertEqual([started.length, started[0].params.NIGHT_TRAINING_RUN, started[0].params.NIGHT_CHECKPOINT], [1, 'r1', LAST.path]);
    });

    it('"Continue" never starts with a checkpoint of another training, and says why', async () => {
      const { started } = await pressContinue('/other/last.ckpt', (_s, said) => said.some((t) => t.includes('Not started. Training run id')));
      assertEqual(started, []);
    });
  });

  describe('the training in the names of a model', () => {
    const meta = { training_run: 'team:3f9a12c0-4b7e-4c11-9a55-0d6f7e8b9a01', checkpoint_name: 'last.ckpt', checkpoint_sha256: '0123456789ab', config_name: 'cfg' };
    it('short id, file and hash everywhere', () => {
      assertEqual(shortRun(meta.training_run), '3f9a12c0');
      assertEqual(shortRun('lane_v7'), 'lane_v7');
      assertEqual(shortRun('x'.repeat(80)).length, 24);
      assertEqual(checkpointWords(meta), 'training 3f9a12c0, last.ckpt (0123456789ab)');
      assertEqual(checkpointWords({ checkpoint_sha256: '0123456789ab' }), 'checkpoint 0123456789ab');
      assertEqual(plainName({ name: 'night', meta }), 'cfg + training 3f9a12c0, last.ckpt (01234567)');
      assert(identityText({ id: 'a', name: 'model_a', meta }).startsWith('model_a · training 3f9a12c0, last.ckpt (0123456789ab) · cfg'));
      assert(rowMeta({ name: 'model_a', meta }).some((/** @type {any} */ x) => x.text === 'training 3f9a12c0, last.ckpt (01234567)'));
      assertEqual(trainingText(meta.training_run, ''), '3f9a12c0 · no checkpoint yet');
    });
    it('another file with the same name is said', () => {
      const twice = { ...meta, other_file: true };
      assert(identityText({ id: 'a', name: 'model_a', meta: twice }).includes('another last.ckpt of this training is in this store'));
      assert(rowMeta({ name: 'night', meta: twice }).some((/** @type {any} */ x) => x.key === 'other_file'));
    });
  });
}
