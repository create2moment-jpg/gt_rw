// @ts-check
/** Model Forensic bridge tab (js/tabs/ext/mf_bridge*.js): pure logic, the API client, the hand-over to Run Control and the mounted tab with a stubbed backend. */
import { describe, it, expect } from './runner.js';

/** @param {any} body @param {number} [status] */
function jsonRes(body, status = 200) {
  return { ok: status < 400, status, statusText: 'x', headers: { get: () => 'application/json' }, text: async () => JSON.stringify(body) };
}

const STATUS = { enabled: true, found: true, available: true, runnable: true, path: '/data/model_forensic_pipeline_v2', source: 'sibling folder', reason: '', version: '1.0.0rc2',
  command: ['/data/model_forensic_pipeline_v2/.venv/bin/mf'], command_source: 'the .venv of the Model Forensic folder', cache_dir: '/data/mf/.mf/artifacts', cache_source: 'default .mf', timeout_s: 7200 };
const RUN = { run: 'ws1:sleepy_1', backend: 'ws1', run_id: 'sleepy_1', updated_at: '2026-12-20T10:00:00+00:00',
  checkpoint: { rel_path: 'stage_output/checkpoints/last.ckpt', path: '/data/mf/.mf/artifacts/runs/ws1/sleepy_1/stage_output/checkpoints/last.ckpt', size: 5.2e9 },
  checkpoints: [], configs: [{ name: 'train', rel_path: 'summaries/train/composed_config.yaml', path: '/data/mf/x/train/composed_config.yaml', size: 10 },
    { name: 'evaluate_torch_offline', rel_path: 'summaries/evaluate_torch_offline/composed_config.yaml', path: '/data/mf/x/eval/composed_config.yaml', size: 10 }] };

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/mf_bridge_logic.js');
  const A = await import(base + 'js/tabs/ext/mf_bridge_api.js');
  const tab = await import(base + 'js/tabs/ext/mf_bridge.js');
  const R = await import(base + 'js/tabs/registry.js');
  const P = await import(base + 'js/tabs/probe.js');
  const SL = await import(base + 'js/tabs/settings_logic.js');

  describe('model forensic bridge registration', () => {
    it('the tab is registered in Training after the training timeline, lazy, with a probe so it stays hidden without Model Forensic', () => {
      expect(R.TAB_IDS.includes('mf_bridge')).toBe(true);
      expect(typeof tab.mount).toBe('function');
      const def = R.tabDef('mf_bridge');
      expect(def.section).toBe('training');
      expect(def.probe).toBe('/api/x/mf_bridge/status');
      expect(def.probeKey).toBe('enabled');          // shown while switched on, also when Model Forensic is not found (the Setup card)
      const tr = R.navSections().find((/** @type {any} */ g) => g.section.id === 'training').tabs.map((/** @type {any} */ t) => t.id);
      expect(tr.indexOf('mf_bridge')).toBe(tr.indexOf('trainprobe') + 1);
      expect(R.TAB_IDS.includes('mf_bridge')).toBe(true);                // Settings only renders an action whose tab is registered
      expect(R.TABS.filter((/** @type {any} */ t) => t.probe).map((/** @type {any} */ t) => t.id)).toEqual(['mf_bridge', 'storage']);
    });
  });

  describe('model forensic bridge logic', () => {
    it('run ids: the same rule as the backend', () => {
      for (const ok of ['a', 'sleepy_bread_4kz9', 'ws-1:run.2_x']) expect(L.runIdProblem(ok)).toBe('');
      for (const bad of ['', '  ', '-rf', 'a b', 'a;b', '$(id)', '../x', '.x', 'a/b', 'ws:', 'a:b:c', 'x'.repeat(129), null, 5]) expect(L.runIdProblem(bad) !== '').toBe(true);
      expect(L.runIdProblem('  padded_id  ')).toBe('');
    });
    it('elapsed time and sizes read well', () => {
      expect(L.elapsedText(5)).toBe('5 s');
      expect(L.elapsedText(125)).toBe('2 min 05 s');
      expect(L.elapsedText(7260)).toBe('2 h 01 min');
      expect(L.elapsedText('x')).toBe('0 s');
      expect(L.sizeText(5.2e9)).toBe('5.2 GB');
      expect(L.sizeText(12)).toBe('12 B');
      expect(L.sizeText(-1)).toBe('—');
    });
    it('status view: found and runnable, found but not runnable, not found', () => {
      const ok = L.statusView(STATUS);
      expect(ok.usable).toBe(true);
      expect(ok.headline).toBe('Model Forensic 1.0.0rc2 found.');
      expect(ok.lines.join('\n')).toContain('Download folder: /data/mf/.mf/artifacts');
      expect(ok.lines.join('\n')).toContain('Azure sign-in is done in Model Forensic itself');
      const nr = L.statusView({ ...STATUS, runnable: false, command: null, reason: "no 'mf' program" });
      expect(nr.usable).toBe(false);
      expect(nr.lines.join('\n')).toContain("Cannot be started: no 'mf' program");
      const none = L.statusView({ available: false, found: false, reason: 'no Model Forensic folder: set mf.path' });
      expect(none.usable).toBe(false);
      expect(none.lines[0]).toContain('set mf.path');
      expect(none.lines.join('\n')).toContain('Choose the Model Forensic folder in Setup');
      expect(L.statusView({ enabled: false, available: false }).headline).toContain('switched off');
      expect(L.statusView(null).usable).toBe(false);
    });
    it('job view: running with a step, finished, failed with the error, cancel only while active', () => {
      const run = L.jobView({ id: 'j', run: 'ws1:r', state: 'running', finished: false, step: 2, steps: ['checkpoint_only', 'configs'], elapsed_s: 125, summary: {} });
      expect(run.active).toBe(true);
      expect(run.text).toBe('ws1:r: downloading (step 2 of 2: configs), 2 min 05 s');
      const done = L.jobView({ run: 'r', state: 'done', finished: true, steps: ['configs'], step: 1, elapsed_s: 3, summary: { files: 2, cached: 1 } });
      expect(done.active).toBe(false);
      expect(done.kind).toBe('tp');
      expect(done.text).toBe('r: finished, 3 s, 2 file(s), 1 already cached');
      const bad = L.jobView({ run: 'r', state: 'failed', finished: true, steps: [], elapsed_s: 1, error: 'run not found [not_found]' });
      expect(bad.kind).toBe('fp');
      expect(bad.error).toBe('run not found [not_found]');
      expect(L.jobView({ run: 'r', state: 'timeout', finished: true, steps: [], elapsed_s: 9 }).text).toContain('stopped: time limit');
      expect(L.jobView(null).active).toBe(false);
    });
    it('the log is shown as text with a note when lines were dropped', () => {
      expect(L.logText({ log: ['a', 'b'], log_total: 2 })).toBe('a\nb');
      expect(L.logText({ log: ['b'], log_total: 5 })).toContain('4 earlier line(s) not shown\nb');
      expect(L.logText(null)).toBe('');
    });
    it('rows of the downloaded runs: checkpoint size, config names, "use" only with a checkpoint', () => {
      const rows = L.runRows({ runs: [RUN, { run: 'ws1:cfg_only', checkpoint: null, configs: [], updated_at: '' }] });
      expect(rows.length).toBe(2);
      expect(rows[0].checkpoint).toBe('last.ckpt (5.2 GB)');
      expect(rows[0].configs.map((/** @type {any} */ c) => c.name)).toEqual(['train', 'evaluate_torch_offline']);
      expect(rows[0].updated).toBe('2026-12-20 10:00');
      expect(rows[0].canUse).toBe(true);
      expect(rows[1].canUse).toBe(false);
      expect(rows[1].checkpoint).toBe('none');
      expect(L.runRows(null)).toEqual([]);
    });
    it('use for recompute fills the checkpoint of "Evaluate a checkpoint" in the launcher state and keeps other values', () => {
      const st = /** @type {any} */ ({ command: 'validate', values: { eval_capture: { EVAL_FRAMES: '40' } } });
      const r = L.applyToLauncher(st, RUN);
      expect(r.ok).toBe(true);
      expect(st.command).toBe('eval_capture');
      expect(st.values.eval_capture).toEqual({ EVAL_FRAMES: '40', EVAL_CHECKPOINT_PATH: RUN.checkpoint.path });
      expect(st.touched.eval_capture).toBe(true);
      expect(r.message).toContain('The config of its training is not known here');
      const empty = /** @type {any} */ ({});
      expect(L.applyToLauncher(empty, RUN).ok).toBe(true);
      expect(empty.values.eval_capture.EVAL_CHECKPOINT_PATH).toBe(RUN.checkpoint.path);
      const none = /** @type {any} */ ({});
      expect(L.applyToLauncher(none, { run: 'x', checkpoint: null, configs: [] }).ok).toBe(false);
      expect(none.command).toBe(undefined);
    });
  });

  describe('model forensic bridge api', () => {
    it('uses the extension routes, POSTs JSON and turns an error envelope into an ApiError', async () => {
      /** @type {any[]} */ const calls = [];
      const ok = new A.MfBridgeApi('http://h/', async (/** @type {string} */ u, /** @type {any} */ o) => { calls.push([u, o]); return jsonRes({ ok: 1 }); });
      await ok.status();
      await ok.start('ws1:r 1', 'both');
      await ok.job('mf-1', 50);
      await ok.cancel('mf-1');
      await ok.runs();
      await ok.resolve('ws1:r 1');
      expect(calls.map((c) => c[0])).toEqual(['http://h/api/x/mf_bridge/status', 'http://h/api/x/mf_bridge/downloads', 'http://h/api/x/mf_bridge/downloads/mf-1?tail=50',
        'http://h/api/x/mf_bridge/downloads/mf-1/cancel', 'http://h/api/x/mf_bridge/runs', 'http://h/api/x/mf_bridge/resolve?run=ws1%3Ar%201']);
      expect(calls[1][1].method).toBe('POST');
      expect(calls[1][1].body).toBe('{"run_id":"ws1:r 1","profile":"both"}');
      const bad = new A.MfBridgeApi('', async () => jsonRes({ error: { code: 'not_found', message: 'Model Forensic not found: x' } }, 404));
      let err = null;
      try { await bad.runs(); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).message).toBe('Model Forensic not found: x');
      expect(/** @type {any} */ (err).code).toBe('not_found');
      expect(/** @type {any} */ (err).status).toBe(404);
    });
  });

  describe('model forensic bridge tab', () => {
    /** @param {(u: string, o: any) => any} responder @param {(root: HTMLElement, ctx: any) => Promise<void>} body @param {(ctx: any) => void} [pre] */
    async function withTab(responder, body, pre) {
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => {
        if (u.endsWith('/search') && o && o.method === 'POST') { const r = responder(u, o); return r && r.status !== 404 ? r : jsonRes({ runs: [], query: '', elapsed_s: 0.1 }); }
        return responder(u, o);
      });
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {any} */ const states = {};
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}), navigate(/** @type {string} */ t) { ctx.nav = t; },
        store: { getState: () => ({}), subscribe: () => () => {} } };
      try {
        if (pre) pre(ctx);
        const inst = tab.mount(root, ctx);
        await body(root, ctx);
        inst.unmount();
        expect(root.childNodes.length).toBe(0);
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    }
    const wait = async (/** @type {() => boolean} */ cond) => { for (let k = 0; k < 80 && !cond(); k++) await new Promise((r) => setTimeout(r, 40)); };
    const button = (/** @type {HTMLElement} */ root, /** @type {string} */ text) => /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((b) => b.textContent === text));
    const role = (/** @type {HTMLElement} */ root, /** @type {string} */ r) => /** @type {HTMLButtonElement} */ (root.querySelector(`[data-role="${r}"]`));
    /** Type a run id into the search box and press Enter: it becomes the selected run. @param {HTMLElement} root @param {string} id */
    const openRun = (root, id) => {
      const input = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run'));
      input.value = id;
      input.dispatchEvent(new Event('input'));
      const again = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run'));
      again.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    };

    it('without Model Forensic it says why and offers no download', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes({ available: false, found: false, enabled: true, reason: 'no Model Forensic folder: set mf.path or GTDEBUG_MF_PATH' });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!role(root, 'setup-failed'));
        expect(role(root, 'state').dataset.state).toBe('no_folder');                    // the badge says the truth, from the fields of an older backend too
        expect(role(root, 'state').textContent).toBe('not set up');
        expect(root.textContent).toContain('Model Forensic was not found. Choose its folder.');
        expect(!!button(root, 'Try again')).toBe(true);                                // the setup answer did not come: said, with the way out
        expect(role(root, 'fetch')).toBeNull();
        expect(role(root, 'search')).toBeNull();
        expect(root.querySelector('[data-role="setup"]') !== null).toBe(true);         // the Setup card is the fix
      });
    });

    /** A not-found status and a setup answer that follows what was saved. @param {{saves: any[], tests?: any[]}} rec */
    function setupResponder(rec) {
      let found = false;
      const status = () => (found ? { ...STATUS, path: '/data/mf_x', source: 'setting mf.path' } : { enabled: true, found: false, available: false, runnable: false, reason: 'no Model Forensic folder: x', launch_allowed: true, bind_host: '127.0.0.1' });
      const doc = () => ({ workspace: '/w/gt_rw', sibling: '/w/model_forensic_pipeline_v2', local_file: '/w/gt_rw/config/mf.local.toml', local: { path: found ? '/data/mf_x' : '', command: '', cache_dir: '' }, local_error: '',
        locations: [{ what: 'sibling folder model_forensic_pipeline_v2', value: '/w/model_forensic_pipeline_v2', state: 'missing', used: false, overridden: false }], shadowed: {}, env: [{ name: 'MF_HOME', set: false, value: '', note: 'n' }],
        candidates: found ? [{ id: 'folder_venv', label: 'the .venv of the MF folder', program: '/data/mf_x/.venv/bin/mf', exists: true, selected: false }] : [], candidates_for: '', cache_auto: { path: '/data/mf_x/.mf/artifacts', source: 'default .mf', exists: false },
        cache_dir_exists: false, status: status(), launch_allowed: true, bind_host: '127.0.0.1' });
      return (/** @type {string} */ u, /** @type {any} */ o) => {
        if (u.endsWith('/status')) return jsonRes(status());
        if (u.endsWith('/setup') && o && o.method === 'POST') { rec.saves.push(o.body); found = true; return jsonRes(doc()); }
        if (u.endsWith('/setup')) return jsonRes(doc());
        if (u.endsWith('/setup/test') && o && o.method === 'POST') { (rec.tests || []).push(o.body); return jsonRes({ ok: true, exit_code: 0, timed_out: false, elapsed_s: 1.2, output: 'Usage: mf [OPTIONS]', command: ['/data/mf_x/.venv/bin/mf'] }); }
        if (u.endsWith('/setup/detect')) return jsonRes({ folders: [{ path: '/home/me/model_forensic_x', version: '1.0', current: false }], searched: ['/home/me'], timed_out: false, truncated: false });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      };
    }

    it('not found: the Setup card shows every place looked at, detects folders, saves a folder, then the tab is ready without a reload', async () => {
      /** @type {{saves: any[], tests: any[]}} */ const rec = { saves: [], tests: [] };
      await withTab(setupResponder(rec), async (root) => {
        await wait(() => (root.textContent || '').includes('/w/model_forensic_pipeline_v2'));
        expect(root.textContent).toContain('sibling folder model_forensic_pipeline_v2');
        expect(root.textContent).toContain('missing');
        button(root, 'Detect folders').click();
        await wait(() => (root.textContent || '').includes('/home/me/model_forensic_x'));
        const input = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-pathin'));
        expect(input.getAttribute('aria-label')).toBe('Model Forensic folder');
        input.value = '/data/mf_x';
        button(root, 'Use this folder').click();
        await wait(() => rec.saves.length === 1 && !!role(root, 'search'));
        expect(rec.saves).toEqual(['{"path":"/data/mf_x"}']);
        expect(root.textContent).toContain('version 1.0.0rc2');
        expect(role(root, 'state').textContent).toBe('ready');
        role(root, 'setup-toggle').click();
        await wait(() => !!root.querySelector('[data-role="setup"]'));
        await wait(() => !!root.querySelector('[data-env="folder"] [data-role="test"]'));
        expect(role(root, 'search')).toBeNull();                                        // Setup is a view of its own, not a wall under the runs
        /** @type {HTMLButtonElement} */ (root.querySelector('[data-env="folder"] [data-role="test"]')).click();
        await wait(() => (root.textContent || '').includes('Usage: mf [OPTIONS]'));
        expect(rec.tests).toEqual(['{"command_id":"folder_venv"}']);
        expect(root.textContent).toContain('Starts fine');
      });
    });

    it('the command is only ever sent as a candidate id, never as text', async () => {
      /** @type {{saves: any[]}} */ const rec = { saves: [] };
      await withTab(setupResponder(rec), async (root) => {
        await wait(() => !!root.querySelector('.mfb-pathin'));
        /** @type {HTMLInputElement} */ (root.querySelector('.mfb-pathin')).value = '/data/mf_x';
        button(root, 'Use this folder').click();
        await wait(() => rec.saves.length === 1 && !!role(root, 'setup-toggle'));
        role(root, 'setup-toggle').click();
        await wait(() => !!root.querySelector('[data-env="folder"] input[type="radio"]:not(:disabled)'));
        const radio = /** @type {HTMLInputElement} */ (root.querySelector('[data-env="folder"] input[type="radio"]'));
        radio.checked = true;
        radio.dispatchEvent(new Event('change'));                                        // the row is the choice
        await wait(() => rec.saves.length === 2);
        expect(root.querySelectorAll('.mfb-env').length).toBe(3);                       // always three: Model Forensic folder, project root, another one
        expect(rec.saves[1]).toBe('{"command_id":"folder_venv"}');
        expect(root.querySelector('input[aria-label="command"]')).toBeNull();
      });
    });

    it('the Python environment folder: a broken candidate is marked and cannot be used, a typed folder is sent as venv, never as a command', async () => {
      /** @type {any[]} */ const saves = [];
      const cands = [
        { id: 'folder_venv', label: 'the .venv of the MF folder', program: '/data/mf/.venv/bin/mf', exists: true, broken: 'interpreter /old/.venv/bin/python missing', venv: '/data/mf/.venv', selected: false },
        { id: 'parent_venv_1a2b3c4d', label: 'the .venv of /data', program: '/data/.venv/bin/mf', exists: true, broken: '', venv: '/data/.venv', selected: true }];
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, command: ['/data/.venv/bin/mf'] });
        if (u.endsWith('/setup') && o && o.method === 'POST') { saves.push(o.body); return jsonRes({ workspace: '/w', sibling: '/s', local_file: '/w/config/mf.local.toml', local: { path: '', command: '', cache_dir: '', venv: '/data/.venv' }, local_error: '', locations: [], shadowed: {}, env: [], candidates: cands, venv_problem: '', status: STATUS }); }
        if (u.endsWith('/setup')) return jsonRes({ workspace: '/w', sibling: '/s', local_file: '/w/config/mf.local.toml', local: { path: '', command: '', cache_dir: '', venv: '' }, local_error: '', locations: [], shadowed: {}, env: [], candidates: cands, venv_problem: '', status: STATUS });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!role(root, 'setup-toggle'));
        role(root, 'setup-toggle').click();
        await wait(() => !!root.querySelector('[data-env="folder"]'));
        const folder = /** @type {HTMLElement} */ (root.querySelector('[data-env="folder"]'));
        expect(folder.dataset.state).toBe('broken');
        expect(folder.textContent).toContain('interpreter /old/.venv/bin/python missing');     // why, once, in the row
        expect(/** @type {HTMLInputElement} */ (folder.querySelector('input[type="radio"]')).disabled).toBe(true);                       // broken: cannot be chosen
        expect(root.querySelector('[data-env="root"]')?.classList.contains('on')).toBe(true);
        role(root, 'edit-venv').click();
        const input = /** @type {HTMLInputElement} */ (root.querySelector('input[aria-label="Python environment folder"]'));
        expect(!!input).toBe(true);
        input.value = '/data/.venv';
        button(root, 'Use this environment').click();
        await wait(() => saves.length === 1);
        expect(saves).toEqual(['{"venv":"/data/.venv"}']);
        await wait(() => !!role(root, 'env-auto'));
        expect(role(root, 'env-auto').textContent).toBe('Back to automatic');           // a choice made by hand can be dropped again
      });
    });

    it('a LAN-bound backend: the reason and the exact shell step are shown and the actions are off', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, launch_allowed: false, bind_host: '0.0.0.0' });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('[data-role="lan"]'));
        expect(root.textContent).toContain('listens on 0.0.0.0');
        expect(root.textContent).toContain('GTWB_ALLOW_LAUNCH=1');
        expect(role(root, 'search').disabled).toBe(true);
        openRun(root, 'ws1:r');
        await wait(() => !!role(root, 'fetch'));
        expect(role(root, 'fetch').disabled).toBe(true);
      });
    });

    it('a program chosen in Setup must be confirmed: the full path is shown, the actions are off until Confirm and allow', async () => {
      /** @type {any[]} */ const confirms = [];
      let confirmed = false;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, needs_confirm: true, confirmed, program: '/data/mf_x/.venv/bin/mf' });
        if (u.endsWith('/setup/confirm') && o && o.method === 'POST') { confirms.push(o.body); confirmed = true; return jsonRes({ local: {}, status: STATUS }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('[data-role="confirm"]'));
        expect(root.textContent).toContain('/data/mf_x/.venv/bin/mf');
        expect(role(root, 'search').disabled).toBe(true);
        expect(button(root, 'Check Azure sign-in').disabled).toBe(true);
        button(root, 'Confirm and allow').click();
        await wait(() => confirms.length === 1 && !root.querySelector('[data-role="confirm"]'));
        expect(confirms).toEqual(['{}']);
        await wait(() => !role(root, 'search').disabled);
        expect(role(root, 'search').disabled).toBe(false);
      });
      expect(L.confirmNeeded({ needs_confirm: true, confirmed: false, program: '/x' })).toBe('/x');
      expect(L.confirmNeeded({ needs_confirm: true, confirmed: true, program: '/x' })).toBe('');
      expect(L.confirmNeeded({ needs_confirm: false, program: '/x' })).toBe('');
      expect(L.confirmNeeded(null)).toBe('');
    });

    it('an unreadable mf.local.toml offers to move it aside', async () => {
      /** @type {string[]} */ const posts = [];
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ enabled: true, found: false, available: false, reason: 'x', launch_allowed: true });
        if (u.endsWith('/setup/repair') && o && o.method === 'POST') { posts.push(u); return jsonRes({ workspace: '/w', sibling: '/s', local_file: '/w/config/mf.local.toml', local: { path: '', command: '', cache_dir: '' }, local_error: '', locations: [], shadowed: {}, env: [], candidates: [], status: {} }); }
        if (u.endsWith('/setup')) return jsonRes({ workspace: '/w', sibling: '/s', local_file: '/w/config/mf.local.toml', local: { path: '', command: '', cache_dir: '' }, local_error: '/w/config/mf.local.toml: UnicodeDecodeError: x', locations: [], shadowed: {}, env: [], candidates: [], status: {} });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Move the unreadable file aside'));
        button(root, 'Move the unreadable file aside').click();
        await wait(() => posts.length === 1);
        expect(posts[0].endsWith('/setup/repair')).toBe(true);
      });
    });

    it('a cache mismatch error offers one button that sets the download folder', async () => {
      /** @type {any[]} */ const saves = [];
      const job = { id: 'mf-3', run: 'ws1:r', state: 'failed', finished: true, step: 1, steps: ['configs'], elapsed_s: 3, summary: {}, log: [], log_total: 0,
        error: 'Model Forensic downloaded to /other/art, but the bridge looks in /data/mf/.mf/artifacts: set mf.cache_dir to /other/art' };
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/setup') && o && o.method === 'POST') { saves.push(o.body); return jsonRes({ local: {}, status: STATUS }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-3')) return jsonRes(job);
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!role(root, 'fail-fix'));
        expect(role(root, 'fail-hint').querySelector('[data-full="/other/art"]') !== null).toBe(true);
        expect(role(root, 'fail-fix').textContent).toBe('Use it as download folder');
        role(root, 'fail-fix').click();
        await wait(() => saves.length === 1);
        expect(saves).toEqual(['{"cache_dir":"/other/art"}']);
        await wait(() => (root.textContent || '').includes('Download folder changed'));
      }, (ctx) => { ctx.tabState('mf_bridge').job = job; });
      expect(L.cacheFixFromError(job.error)).toBe('/other/art');
      expect(L.failureHint(job).kind).toBe('cache');
    });

    it('exit code 127 / 126 are explained, with the first log line and the last lines, and a button that opens Setup', async () => {
      const job = { id: 'mf-4', run: 'doctor', state: 'failed', finished: true, step: 1, steps: ['doctor_live'], elapsed_s: 0, summary: {}, exit_code: 127,
        log: ['/home/u/dev/mf/.venv/bin/mf: line 2: /old/place/.venv/bin/python: No such file or directory', 'second', 'third'], log_total: 3,
        error: 'Model Forensic exited with code 127 (see the log)' };
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-4')) return jsonRes(job);
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        if (u.endsWith('/setup')) return jsonRes({ workspace: '/w', sibling: '/s', local_file: '/w/config/mf.local.toml', local: { path: '', command: '', cache_dir: '', venv: '' }, local_error: '', locations: [], shadowed: {}, env: [], candidates: [], status: STATUS });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Choose environment'));
        expect(role(root, 'fail-hint').textContent).toContain('The Python environment could not start Model Forensic (exit code 127).');
        const out = /** @type {HTMLDetailsElement} */ (/** @type {any} */ (role(root, 'output')));
        expect(out.open).toBe(false);                                                  // the program's own words are there once, behind "Output"
        expect(out.textContent || '').toContain('/old/place/.venv/bin/python: No such file or directory');
        expect(out.textContent || '').toContain('third');
        expect(((root.textContent || '').match(/No such file or directory/g) || []).length).toBe(1);
        button(root, 'Choose environment').click();
        await wait(() => !!root.querySelector('[data-role="setup"]'));
        expect(!!root.querySelector('[data-role="setup"]')).toBe(true);
      }, (ctx) => { ctx.tabState('mf_bridge').job = job; });
    });

    it('lists downloaded runs as text in the run list; picking one shows its files and "Use for recompute" fills the launcher checkpoint', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [{ ...RUN, run: 'ws1:<img src=x onerror=alert(1)>', run_id: '<img src=x onerror=alert(1)>' }, RUN] });
        if (u.includes('/resolve?run=ws1%3Asleepy_1')) return jsonRes({ run: 'ws1:sleepy_1', ...RUN });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, ctx) => {
        await wait(() => root.querySelectorAll('.mfb-item').length === 2);
        expect(root.textContent).toContain('<img src=x onerror=alert(1)>');       // shown as text, never parsed as markup
        expect(root.querySelector('img')).toBeNull();
        /** @type {HTMLButtonElement} */ (root.querySelector('.mfb-item[data-run="ws1:sleepy_1"]')).click();
        await wait(() => (root.querySelector('[data-role="run-title"]')?.textContent || '') === 'ws1:sleepy_1');
        expect(root.textContent).toContain('last.ckpt');
        expect(root.textContent).toContain('Config evaluate_torch_offline');
        expect(root.querySelector('.mfb-item.on')?.getAttribute('data-run')).toBe('ws1:sleepy_1');
        button(root, 'Use for recompute').click();
        await wait(() => ctx.nav === 'launcher');
        const ls = ctx.tabState('launcher');
        expect(ls.command).toBe('eval_capture');
        expect(ls.values.eval_capture.EVAL_CHECKPOINT_PATH).toBe(RUN.checkpoint.path);
      });
    });

    it('a downloaded checkpoint goes to the night with its training run, or to any other command that takes one', async () => {
      const field = (/** @type {string} */ name, /** @type {string} */ role) => ({ name, role });
      const catalog = { commands: [{ id: 'eval_capture', title: 'Evaluate a checkpoint', params: [field('EVAL_CHECKPOINT_PATH', 'checkpoint')] }, { id: 'overnight', title: 'Overnight', params: [field('NIGHT_CHECKPOINT', 'checkpoint'), field('NIGHT_TRAINING_RUN', 'training_run'), { ...field('NIGHT_CONFIG', 'config'), choices: ['gt', 'gt_light'] }, field('NIGHT_RUN_NAME', 'run_name')] },
        { id: 'validate', title: 'Validate a checkpoint', params: [field('VAL_CHECKPOINT_PATH', 'checkpoint')] }, { id: 'facts', title: 'Facts', params: [field('FACTS_DATA', 'data_root')] }, { id: 'old', title: 'Old', hidden: true, params: [field('X', 'checkpoint')] }] };
      let trained = 'gt_light';
      const answers = (/** @type {string} */ u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [RUN] });
        if (u.includes('/resolve?run=')) return jsonRes({ ...RUN, run: 'ws1:sleepy_1', config_name: trained });
        if (u.endsWith('/launcher/catalog')) return jsonRes(catalog);
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      };
      const open = async (/** @type {HTMLElement} */ root) => {
        await wait(() => !!root.querySelector('.mfb-item'));
        /** @type {HTMLButtonElement} */ (root.querySelector('.mfb-item')).click();
        await wait(() => !!button(root, 'Use for a night run'));
      };
      await withTab(answers, async (root, ctx) => {
        await open(root);
        button(root, 'Use for a night run').click();
        await wait(() => ctx.nav === 'launcher');
        const ls = ctx.tabState('launcher');
        expect(ls.command).toBe('overnight');
        expect(ls.values.overnight).toEqual({ NIGHT_STORE: '/mine', NIGHT_CHECKPOINT: RUN.checkpoint.path, NIGHT_TRAINING_RUN: 'ws1:sleepy_1', NIGHT_CONFIG: 'gt_light', NIGHT_RUN_NAME: 'gt_light' });
        expect(ls.recentNote.overnight.text).toContain('(gt_light) is filled in too');
      }, (ctx) => { ctx.tabState('launcher').values = { overnight: { NIGHT_STORE: '/mine' } }; });
      trained = 'gt_on_a_branch';
      await withTab(answers, async (root, ctx) => {
        await open(root);
        button(root, 'Use for a night run').click();
        await wait(() => ctx.nav === 'launcher');
        expect('NIGHT_CONFIG' in ctx.tabState('launcher').values.overnight).toBe(false);
        expect(ctx.tabState('launcher').recentNote.overnight.text).toContain('does not have: switch the project to its branch');
      });
      await withTab(answers, async (root, ctx) => {
        await open(root);
        const pick = /** @type {HTMLSelectElement} */ (root.querySelector('[data-role="use-other"]'));
        expect([...pick.options].map((o) => o.value).join()).toBe(',validate');
        pick.value = 'validate';
        pick.dispatchEvent(new Event('change'));
        await wait(() => ctx.nav === 'launcher');
        expect(ctx.tabState('launcher').values.validate).toEqual({ VAL_CHECKPOINT_PATH: RUN.checkpoint.path });
      });
    });

    const CK = (/** @type {string} */ rel, /** @type {number} */ size, /** @type {any} */ extra = {}) => ({ rel_path: rel, path: `/data/mf/art/runs/ws1/funny/${rel}`, size, mtime: 1766224800, ...extra });
    const PIPE = { run: 'ws1:funny', backend: 'ws1', run_id: 'funny', updated_at: '2026-12-20T10:00:00+00:00', configs: [], checkpoints_total: 4,
      stages: [{ stage: 'train', folder: '8d3b3a73-aaaa', backend: 'ws1' }],
      checkpoint: CK('stages/train/stage_output/checkpoints/last.ckpt', 9.39e7),
      checkpoints: [CK('stages/train/stage_output/checkpoints/epoch=0-step=100.ckpt', 9e7), CK('stages/train/stage_output/checkpoints/epoch=2-step=300.ckpt', 9.2e7),
        CK('stages/train/stage_output/checkpoints/last.ckpt', 9.39e7), CK('stages/train/stage_output/checkpoints/epoch=1-step=200.ckpt', 9.1e7)] };

    it('the checkpoint picker lists every epoch with last.ckpt preselected, remembers the choice and "Use for recompute" acts on it', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [PIPE] });
        if (u.includes('/resolve?run=')) return jsonRes(PIPE);
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, ctx) => {
        await wait(() => !!root.querySelector('select.mfb-ckpt'));                   // the only downloaded run is selected at once
        const sel = /** @type {HTMLSelectElement} */ (root.querySelector('select.mfb-ckpt'));
        const opts = Array.from(sel.options).map((o) => o.textContent || '');
        expect(opts.length).toBe(4);
        expect(opts[0]).toContain('last.ckpt');
        expect(opts[1]).toContain('epoch 2 · step 300');
        expect(sel.value.endsWith('/last.ckpt')).toBe(true);
        expect(root.querySelector('[data-role="ckpt-path"]')?.textContent || '').toContain('last.ckpt');
        expect(root.textContent).toContain('train = 8d3b3a73-aaaa');
        expect(root.textContent).toContain('✓ checkpoints 4');
        sel.value = Array.from(sel.options)[1].value;
        sel.dispatchEvent(new Event('change'));
        await wait(() => (root.querySelector('[data-role="ckpt-path"]')?.textContent || '').includes('epoch=2-step=300'));
        expect(ctx.tabState('mf_bridge').ckptChoice['ws1:funny'].endsWith('epoch=2-step=300.ckpt')).toBe(true);
        button(root, 'Use for recompute').click();
        await wait(() => ctx.nav === 'launcher');
        expect(ctx.tabState('launcher').values.eval_capture.EVAL_CHECKPOINT_PATH.endsWith('epoch=2-step=300.ckpt')).toBe(true);
      });
    });

    it('a truncated listing is announced in the tab', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [PIPE], truncated: true });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('[data-role="truncated"]'));
        expect(root.querySelector('[data-role="truncated"]')?.textContent).toContain('List truncated');
      });
    });

    it('the run search: index runs are listed with status and metric, a downloaded one is marked, picking one shows it, "Update from Azure" runs mf sync', async () => {
      /** @type {string[]} */ const posts = [];
      const found = { runs: [{ run: 'ws1:sleepy_1', backend: 'ws1', run_id: 'sleepy_1', name: 'sleepy bread', experiment: 'sparse', status: 'Completed', user: 'me', created_at: '2026-12-01T10:00:00', metric: { name: 'NDS', value: 0.6123 } },
        { run: 'ws1:keen_2', backend: 'ws1', run_id: 'keen_2', name: 'keen_2', experiment: 'sparse', status: 'Failed', user: 'you', created_at: '2026-12-02T10:00:00', metric: null }], query: 'sparse', elapsed_s: 0.4 };
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/search') && o && o.method === 'POST') { posts.push(`search ${o.body}`); return jsonRes(found); }
        if (u.endsWith('/sync') && o && o.method === 'POST') { posts.push('sync'); return jsonRes({ id: 'mf-s1', run: 'index', profile: 'sync', state: 'running', finished: false, step: 1, steps: ['sync'], elapsed_s: 1, summary: {}, log: [], log_total: 0 }); }
        if (u.includes('/downloads/mf-s1')) return jsonRes({ id: 'mf-s1', run: 'index', profile: 'sync', state: 'done', finished: true, step: 1, steps: ['sync'], elapsed_s: 2, summary: {}, log: ['indexed 2 runs'], log_total: 1 });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [RUN] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => posts.length === 1 && root.querySelectorAll('.mfb-item').length === 3);
        expect(posts[0]).toBe('search {"query":""}');                                    // the newest runs when the tab opens
        const keen = /** @type {HTMLElement} */ (root.querySelector('.mfb-item[data-run="ws1:keen_2"]'));
        expect(keen.textContent).toContain('failed');
        const sleepy = Array.from(root.querySelectorAll('.mfb-item[data-run="ws1:sleepy_1"]'));
        expect(sleepy.length).toBe(2);                                                   // on this machine, and in the index marked as downloaded
        expect(sleepy[1].textContent).toContain('NDS 0.612');
        expect(sleepy[1].textContent).toContain('✓ checkpoint');
        keen.click();
        await wait(() => (root.querySelector('[data-role="run-title"]')?.textContent || '') === 'ws1:keen_2');
        expect(root.textContent).toContain('not downloaded');
        expect(role(root, 'local')).toBeNull();                                          // no empty card for a run that is not here
        expect(!!role(root, 'fetch')).toBe(true);
        const input = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run'));
        input.value = 'sparse';
        role(root, 'search').click();
        await wait(() => posts.length === 2);
        expect(posts[1]).toBe('search {"query":"sparse"}');
        await wait(() => !role(root, 'sync').disabled);
        role(root, 'sync').click();
        await wait(() => posts.length === 4);
        expect(posts[2]).toBe('sync');
        expect(posts[3]).toBe('search {"query":"sparse"}');                             // a finished index update searches again
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 20; });
    });

    it('a failed search says why in the list', async () => {
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/search') && o && o.method === 'POST') return jsonRes({ error: { code: 'bad_request', message: 'not signed in [auth]' } }, 400);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('[data-role="search-error"]'));
        expect(root.querySelector('[data-role="search-error"]')?.textContent).toContain('not signed in [auth]');
      });
    });

    const F = (/** @type {string} */ path, /** @type {string} */ stage, /** @type {number} */ size, /** @type {any} */ x = {}) => ({ path, ref: `ws1:r-${stage}::${path}`, stage, size, kind: 'x', cached: false, ...x });
    const CKP = 'stage_output/checkpoints/';
    const FILES = [F('user_logs/std_log.txt', 'train', 9), F(`${CKP}epoch=0-step=100.ckpt`, 'train', 4e7), F(`${CKP}epoch=2-step=300.ckpt`, 'train', 4e7, { cached: true }), F(`${CKP}last.ckpt`, 'train', 4.1e7),
      F('stage_output/summaries/train/composed_config.yaml', 'train', 500), F(`${CKP}last.ckpt`, 'evaluate', 4.1e7), F('stage_output/summaries/eval/composed_config.yaml', 'evaluate', 500)];
    const listJob = (/** @type {any} */ x = {}) => ({ id: 'mf-l1', run: 'ws1:r', profile: 'list', state: 'done', finished: true, step: 1, steps: ['list'], elapsed_s: 1, summary: {}, log: [], log_total: 0, result: { listed: FILES.length, total: FILES.length, truncated: false }, ...x });

    it('"Fetch file list" only lists the run: last.ckpt and the training config are preselected; nothing is downloaded until Download is pressed, which sends exactly the ticked files', async () => {
      /** @type {string[]} */ const posts = [];
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, single_file: true });
        if (u.endsWith('/list') && o && o.method === 'POST') { posts.push(`list ${o.body}`); return jsonRes(listJob({ state: 'running', finished: false })); }
        if (u.includes('/downloads/mf-l1')) return jsonRes(listJob());
        if (u.includes('/files?run=')) return jsonRes({ run: 'ws1:r', files: FILES, total: FILES.length, truncated: false });
        if (u.endsWith('/download_files') && o && o.method === 'POST') { posts.push(`get ${o.body}`); return jsonRes({ ...listJob(), id: 'mf-d1', profile: 'paths', steps: ['paths'], state: 'running', finished: false, paths: JSON.parse(o.body).paths }); }
        if (u.endsWith('/downloads') && o && o.method === 'POST') { posts.push(`profile ${o.body}`); return jsonRes({}); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('.mfb-run'));
        openRun(root, 'ws1:r');
        await wait(() => !!role(root, 'fetch'));
        expect(role(root, 'download-selected')).toBeNull();                              // nothing to download before the list is fetched
        role(root, 'fetch').click();
        await wait(() => !!role(root, 'ckpt-pick'));
        expect(posts).toEqual(['list {"run_id":"ws1:r"}']);                               // listed only: nothing downloaded yet
        await new Promise((r) => setTimeout(r, 150));
        expect(posts.length).toBe(1);
        expect(root.querySelector('[data-role="preselect-note"]')?.textContent).toContain('last.ckpt and the training composed_config.yaml');
        const stages = Array.from(root.querySelectorAll('.mfb-stage')).map((el) => /** @type {HTMLElement} */ (el).dataset.stage);
        expect(stages).toEqual(['train', 'evaluate']);
        const train = /** @type {HTMLElement} */ (root.querySelector('.mfb-stage[data-stage="train"]'));
        const labels = Array.from(train.querySelectorAll('.mfb-file')).map((el) => el.textContent || '');
        expect(labels[0]).toContain('last.ckpt (latest save)');
        expect(labels[1]).toContain('epoch 2 · step 300');
        expect(labels[1]).toContain('already downloaded');
        expect(labels[2]).toContain('epoch 0 · step 100');
        expect((train.textContent || '').includes('std_log')).toBe(false);                       // other files only via the filter
        const pick = /** @type {HTMLSelectElement} */ (/** @type {any} */ (role(root, 'ckpt-pick')));
        expect(pick.options[pick.selectedIndex].textContent || '').toContain('train · last.ckpt (latest save)');
        expect(Array.from(pick.options).length).toBe(1 + 4);                          // "no checkpoint" + 3 train + 1 evaluate
        const boxes = Array.from(root.querySelectorAll('[data-role="all-files"] .mfb-file input')).map((b) => /** @type {HTMLInputElement} */ (b).checked);
        expect(boxes.filter(Boolean).length).toBe(2);
        expect(role(root, 'picked').textContent).toContain('2 file(s)');
        expect(role(root, 'download-selected').textContent).toBe('Download');
        pick.value = 'ws1:r-train::stage_output/checkpoints/epoch=2-step=300.ckpt';          // choose another epoch instead of last.ckpt
        pick.dispatchEvent(new Event('change'));
        await wait(() => (role(root, 'picked').textContent || '').startsWith('2 file(s)') && /** @type {any} */ (role(root, 'ckpt-pick')).value.includes('epoch=2'));
        role(root, 'download-selected').click();
        await wait(() => posts.length === 2);
        expect(posts[1]).toBe('get {"run_id":"ws1:r","paths":["ws1:r-train::stage_output/summaries/train/composed_config.yaml","ws1:r-train::stage_output/checkpoints/epoch=2-step=300.ckpt"]}');
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 30; });
    });

    it('"All checkpoints + configs" ticks every checkpoint and config; up to 50 files they go as single files, beyond that as the whole-run download', async () => {
      /** @type {string[]} */ const posts = [];
      let files = FILES;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/list') && o && o.method === 'POST') return jsonRes(listJob({ state: 'running', finished: false }));
        if (u.includes('/downloads/mf-l1')) return jsonRes(listJob());
        if (u.includes('/files?run=')) return jsonRes({ run: 'ws1:r', files, total: files.length, truncated: false });
        if (u.endsWith('/download_files') && o && o.method === 'POST') { posts.push(`get ${JSON.parse(o.body).paths.length}`); return jsonRes({ ...listJob(), id: 'mf-d1', steps: ['paths'], state: 'done', finished: true, paths: [] }); }
        if (u.endsWith('/downloads') && o && o.method === 'POST') { posts.push(`profile ${o.body}`); return jsonRes({ ...listJob(), id: 'mf-d2', profile: 'both', steps: ['checkpoint_only', 'configs'], state: 'running', finished: false }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('.mfb-run'));
        openRun(root, 'ws1:r');
        await wait(() => !!role(root, 'fetch'));
        role(root, 'fetch').click();
        await wait(() => !!role(root, 'select-all'));
        role(root, 'select-all').click();
        await wait(() => (role(root, 'picked').textContent || '').startsWith('6 file(s)'));
        role(root, 'download-selected').click();
        await wait(() => posts.length === 1);
        expect(posts[0]).toBe('get 6');
        // a run with 60 checkpoints: more than one single-file request may carry
        files = Array.from({ length: 60 }, (_, k) => F(`${CKP}epoch=${k}-step=${k * 10}.ckpt`, 'train', 1e6));
        await wait(() => !!role(root, 'fetch') && !role(root, 'fetch').disabled);
        role(root, 'fetch').click();
        await wait(() => !!role(root, 'select-all'));
        role(root, 'select-all').click();
        await wait(() => (role(root, 'picked').textContent || '').startsWith('60 file(s)'));
        expect(role(root, 'download-selected').disabled).toBe(false);
        role(root, 'download-selected').click();
        await wait(() => posts.length === 2);
        expect(posts[1]).toBe('profile {"run_id":"ws1:r","profile":"both"}');
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 30; });
    });

    it('with a Model Forensic that has no single-file download the Download… button is off and says what to do', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, single_file: false });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!role(root, 'fetch'));
        expect(role(root, 'fetch').disabled).toBe(true);
        expect(role(root, 'old-mf').textContent).toContain('needs `mf download --path`');
      }, (ctx) => { ctx.tabState('mf_bridge').sel = 'ws1:r'; });
    });

    it('an empty download folder offers the folder Model Forensic last wrote to, and "Use MF\'s folder" saves it as the download folder', async () => {
      /** @type {string[]} */ const saved = [];
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, mf_wrote_to: '/data/mf/.mf/other/artifacts' });
        if (u.endsWith('/setup') && o && o.method === 'POST') { saved.push(o.body); return jsonRes({ status: STATUS }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '/data/workbench/dl', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('[data-role="other-folder"]'));
        expect(root.querySelector('[data-role="other-folder"]')?.textContent).toContain('/data/mf/.mf/other/artifacts');
        button(root, "Use MF's folder").click();
        await wait(() => saved.length === 1);
        expect(saved[0]).toBe('{"cache_dir":"/data/mf/.mf/other/artifacts"}');
      });
    });

    const EXP_RUN = { ...RUN, run: 'ws1:keen_1', run_id: 'keen_1', checkpoints: [{ rel_path: 'stages/train/stage_output/checkpoints/last.ckpt', path: '/mf/art/runs/ws1/keen_1/stages/train/stage_output/checkpoints/last.ckpt', size: 9e7, mtime: 1766224800, stage: 'train', name: 'last.ckpt' }],
      checkpoints_total: 1, stages: [] };
    EXP_RUN.checkpoint = EXP_RUN.checkpoints[0];
    const expJob = (/** @type {any} */ ex, /** @type {any} */ x = {}) => ({ id: 'mf-x1', run: 'ws1:keen_1', profile: 'export', state: 'done', finished: true, step: 1, steps: ['export'], elapsed_s: 1, summary: {}, log: [], log_total: 0, paths: [], result: { export: ex }, ...x });

    it('"Place in checkpoint folder" places the selected checkpoint; a clash asks Replace / Keep both; the placed path is offered for recompute', async () => {
      /** @type {string[]} */ const posts = [];
      let n = 0;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, checkpoint_dir: '/home/u/ckpts' });
        if (u.endsWith('/export') && o && o.method === 'POST') {
          posts.push(o.body);
          n++;
          const how = JSON.parse(o.body).on_conflict;
          return jsonRes(how === 'ask' ? expJob({ state: 'clash', name: 'keen_1_last.ckpt', target: '/home/u/ckpts/keen_1_last.ckpt', size: 9e7, existing_size: 5, why: 'another file with this name' })
            : expJob({ state: 'placed', name: 'keen_1_last.ckpt', target: '/home/u/ckpts/keen_1_last.ckpt', how: 'link', size: 9e7 }));
        }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [EXP_RUN] });
        if (u.includes('/resolve?run=')) return jsonRes(EXP_RUN);
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, ctx) => {
        await wait(() => !!role(root, 'export'));
        role(root, 'export').click();
        await wait(() => !!role(root, 'clash'));
        expect(posts[0]).toBe('{"run_id":"ws1:keen_1","path":"/mf/art/runs/ws1/keen_1/stages/train/stage_output/checkpoints/last.ckpt","on_conflict":"ask"}');
        expect(role(root, 'clash').textContent).toContain('keen_1_last.ckpt');
        button(root, 'Replace').click();
        await wait(() => !!role(root, 'exported'));
        expect(JSON.parse(posts[1]).on_conflict).toBe('replace');
        expect(role(root, 'exported').querySelector('[data-full="/home/u/ckpts/keen_1_last.ckpt"]')?.textContent).toBe('checkpoints/keen_1_last.ckpt');   // short, relative to a named folder
        expect(root.textContent).toContain('a link to Model Forensic\'s copy');
        role(root, 'use-exported').click();
        await wait(() => ctx.nav === 'launcher');
        expect(ctx.tabState('launcher').values.eval_capture.EVAL_CHECKPOINT_PATH).toBe('/home/u/ckpts/keen_1_last.ckpt');
        expect(n).toBe(2);
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 30; });
    });

    it('without a checkpoint folder there is no place button and no place option', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [EXP_RUN] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Use for recompute'));
        expect(role(root, 'export')).toBeNull();
        expect(role(root, 'place-after')).toBeNull();
        expect(!!role(root, 'fetch')).toBe(true);
      });
    });

    it('with a checkpoint folder, Download then places the downloaded checkpoint of that name and stage there', async () => {
      /** @type {string[]} */ const posts = [];
      const files = [F(`${CKP}last.ckpt`, 'train', 9e7), F(`${CKP}last.ckpt`, 'evaluate', 9e7), F('stage_output/summaries/train/composed_config.yaml', 'train', 500)];
      const dl = { id: 'mf-d1', run: 'ws1:keen_1', profile: 'paths', state: 'done', finished: true, step: 1, steps: ['paths'], elapsed_s: 1, summary: { files: 2 }, log: [], log_total: 0,
        paths: [], result: { run: 'ws1:keen_1', checkpoint: null, configs: [], checkpoints: [
          { rel_path: 'evaluate/stage_output/checkpoints/last.ckpt', path: '/mf/art/runs/ws1/keen_1/evaluate/last.ckpt', size: 9e7, stage: 'evaluate', name: 'last.ckpt' },
          { rel_path: 'train/stage_output/checkpoints/last.ckpt', path: '/mf/art/runs/ws1/keen_1/train/last.ckpt', size: 9e7, stage: 'train', name: 'last.ckpt' }] } };
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, checkpoint_dir: '/home/u/ckpts' });
        if (u.endsWith('/list') && o && o.method === 'POST') return jsonRes(listJob({ run: 'ws1:keen_1', state: 'running', finished: false }));
        if (u.includes('/downloads/mf-l1')) return jsonRes(listJob({ run: 'ws1:keen_1' }));
        if (u.includes('/files?run=')) return jsonRes({ run: 'ws1:keen_1', files, total: 3, truncated: false });
        if (u.endsWith('/download_files') && o && o.method === 'POST') { posts.push(`dl ${o.body}`); return jsonRes({ ...dl, state: 'running', finished: false }); }
        if (u.includes('/downloads/mf-d1')) return jsonRes(dl);
        if (u.endsWith('/export') && o && o.method === 'POST') { posts.push(`ex ${o.body}`); return jsonRes(expJob({ state: 'placed', name: 'keen_1_last.ckpt', target: '/home/u/ckpts/keen_1_last.ckpt', how: 'link', size: 9e7 })); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('.mfb-run'));
        openRun(root, 'ws1:keen_1');
        await wait(() => !!role(root, 'fetch'));
        role(root, 'fetch').click();
        await wait(() => !!role(root, 'place-after'));
        expect(/** @type {HTMLInputElement} */ (/** @type {any} */ (role(root, 'place-after'))).checked).toBe(true);
        role(root, 'download-selected').click();
        await wait(() => posts.length === 2);
        expect(posts[0].startsWith('dl ')).toBe(true);
        expect(JSON.parse(posts[0].slice(3)).paths.length).toBe(2);
        expect(posts[1]).toBe('ex {"run_id":"ws1:keen_1","path":"/mf/art/runs/ws1/keen_1/train/last.ckpt","on_conflict":"ask"}');
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 30; });
    });

    it('a download that ends with failed files offers "Retry failed files", which starts the same download again', async () => {
      /** @type {string[]} */ const posts = [];
      const job = { id: 'mf-3', run: 'ws1:r', profile: 'checkpoint_only', state: 'failed', finished: true, step: 1, steps: ['checkpoint_only'], elapsed_s: 3, summary: { files: 21, cached: 0, failed: 1 }, log: ['21 files (0 already cached, 1 failed)'], log_total: 1,
        error: '1 file(s) failed to download (see the log); run it again to retry them' };
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads') && o && o.method === 'POST') { posts.push(o.body); return jsonRes({ ...job, id: 'mf-4', state: 'running', finished: false }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-3')) return jsonRes(job);
        if (u.includes('/downloads/mf-4')) return jsonRes({ ...job, id: 'mf-4', state: 'done', finished: true, summary: { files: 21, cached: 20, failed: 0 } });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Retry failed files'));
        button(root, 'Retry failed files').click();
        await wait(() => posts.length === 1);
        expect(posts).toEqual(['{"run_id":"ws1:r","profile":"checkpoint_only"}']);
        await wait(() => !button(root, 'Retry failed files'));
        expect(button(root, 'Retry failed files')).toBe(undefined);
      }, (ctx) => { ctx.tabState('mf_bridge').job = job; });
    });

    it('a bad run id is never offered as a run; a finished download refreshes the downloaded runs', async () => {
      let runsCalls = 0;
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-1')) return jsonRes({ id: 'mf-1', run: 'ws1:r1', state: 'done', finished: true, step: 2, steps: ['checkpoint_only', 'configs'], elapsed_s: 4, summary: { files: 3, cached: 0 }, log: ['3 files (0 already cached, 0 failed)'], log_total: 1 });
        if (u.endsWith('/runs')) { runsCalls++; return jsonRes({ cache_dir: STATUS.cache_dir, runs: runsCalls > 1 ? [RUN] : [] }); }
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('.mfb-run'));
        const input = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run'));
        input.value = '-rf';
        input.dispatchEvent(new Event('input'));
        expect(root.querySelector('.mfb-item-open')).toBeNull();
        const again = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run'));
        again.value = 'ws1:r1';
        again.dispatchEvent(new Event('input'));
        expect(root.querySelector('.mfb-item-open')?.getAttribute('data-run')).toBe('ws1:r1');
        await wait(() => (root.textContent || '').includes('ws1:r1: finished'));
        await wait(() => runsCalls > 1 && !!root.querySelector('.mfb-item[data-run="ws1:sleepy_1"]'));
        expect((root.textContent || '').includes('null')).toBe(false);          // an empty slot never shows as the text "null"
        expect(runsCalls).toBeGreaterThan(1);
      }, (ctx) => { ctx.tabState('mf_bridge').job = { id: 'mf-1', run: 'ws1:r1', state: 'running', finished: false, step: 1, steps: ['checkpoint_only', 'configs'], elapsed_s: 1, log: [], log_total: 0, summary: {} }; ctx.tabState('mf_bridge').pollMs = 20; });
    });

    it('shows the backend message of a refused download', async () => {
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/list') && o && o.method === 'POST') return jsonRes({ error: { code: 'conflict', message: 'a download is already running (ws1:x, job mf-9)' } }, 409);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!role(root, 'fetch'));
        role(root, 'fetch').click();
        await wait(() => (root.querySelector('.mfb-problem')?.textContent || '') !== '');
        expect(root.querySelector('.mfb-problem')?.textContent).toContain('a download is already running');
        expect(role(root, 'fetch').disabled).toBe(false);
      }, (ctx) => { ctx.tabState('mf_bridge').sel = 'abc'; });
    });

    it('follows a download that is already running when the tab opens', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [{ id: 'mf-7', run: 'ws1:busy', state: 'running', finished: false }] });
        if (u.includes('/downloads/mf-7')) return jsonRes({ id: 'mf-7', run: 'ws1:busy', state: 'running', finished: false, step: 1, steps: ['checkpoint_only'], elapsed_s: 70, log: ['starting'], log_total: 1, summary: {} });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('ws1:busy: downloading'));
        expect(root.textContent).toContain('1 min 10 s');
        expect(root.textContent).toContain('starting');
        expect(role(root, 'fetch').disabled).toBe(true);
        expect(button(root, 'Cancel').disabled).toBe(false);
      }, (ctx) => { ctx.tabState('mf_bridge').sel = 'ws1:other'; });
    });

    it('a failed poll is retried and never marks the job finished; after the retries it says contact was lost', async () => {
      let polls = 0;
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-2')) {
          polls++;
          if (polls <= 2) return jsonRes({ error: { code: 'internal_error', message: 'hiccup' } }, 500);
          return jsonRes({ id: 'mf-2', run: 'ws1:r2', state: 'done', finished: true, step: 1, steps: ['configs'], elapsed_s: 5, summary: { files: 1, cached: 0 }, log: ['ok'], log_total: 1 });
        }
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('ws1:r2: finished'));
        expect(root.textContent).toContain('ws1:r2: finished');
        expect(polls).toBe(3);
      }, (ctx) => { ctx.tabState('mf_bridge').job = { id: 'mf-2', run: 'ws1:r2', state: 'running', finished: false, step: 1, steps: ['configs'], elapsed_s: 1, log: [], log_total: 0, summary: {} }; ctx.tabState('mf_bridge').pollMs = 15; });
      let calls = 0;
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-3')) { calls++; return jsonRes({ error: { code: 'internal_error', message: 'backend down' } }, 500); }
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Lost contact'));
        expect(root.textContent).toContain('Lost contact with the backend (backend down)');
        expect(root.textContent).toContain('ws1:r3: downloading');          // still shown as running: only the backend can say it ended
        expect(button(root, 'Cancel').disabled).toBe(false);
        expect(calls).toBe(6);                                              // the first look when the tab opens, then 5 polls
      }, (ctx) => { ctx.tabState('mf_bridge').job = { id: 'mf-3', run: 'ws1:r3', state: 'running', finished: false, step: 1, steps: ['configs'], elapsed_s: 1, log: [], log_total: 0, summary: {} }; ctx.tabState('mf_bridge').pollMs = 15; });
    });

    const MFDIR = '/home/user/dev/project/tools/model_forensic_pipeline_v2';
    /** The three environments as the backend sends them. @param {string} sel the selected id @param {any} [x] per id overrides */
    const ENVS = (sel, x = {}) => [
      { id: 'folder', title: 'Model Forensic folder', path: `${MFDIR}/.venv`, state: 'ready', detail: '', missing: [], fix: '', selected: sel === 'folder', automatic: false, command_id: 'folder_venv', ...(x.folder || {}) },
      { id: 'root', title: 'Project root', path: '/home/user/dev/project/.venv', state: 'ready', detail: '', missing: [], fix: '', selected: sel === 'root', automatic: false, command_id: 'parent_venv_1a2b3c4d', ...(x.root || {}) },
      { id: 'custom', title: 'Another environment', path: '', state: 'unset', detail: '', missing: [], fix: '', selected: false, automatic: false, command_id: '', ...(x.custom || {}) }];
    const SETUP = (/** @type {any} */ status, /** @type {any[]} */ environments, /** @type {any} */ local = {}) => ({ workspace: '/home/user/dev/project/gt_rw', sibling: MFDIR, local_file: '/home/user/dev/project/gt_rw/config/mf.local.toml',
      local: { path: '', command: '', cache_dir: '', venv: '', ...local }, local_error: '', locations: [], shadowed: {}, env: [], environments, cache_dir_exists: true, status,
      candidates: [{ id: 'folder_venv', label: 'the .venv of the MF folder', program: `${MFDIR}/.venv/bin/mf`, exists: true, broken: '', venv: `${MFDIR}/.venv`, selected: false },
        { id: 'parent_venv_1a2b3c4d', label: 'the .venv of the project', program: '/home/user/dev/project/.venv/bin/mf', exists: true, broken: '', venv: '/home/user/dev/project/.venv', selected: false },
        { id: 'path', label: 'mf on the PATH', program: '/usr/local/bin/mf', exists: true, broken: '', venv: '', selected: false }] });

    it('a broken environment: the badge is not "ready", the reason is said once with the button that fixes it, and nothing is started', async () => {
      /** @type {string[]} */ const calls = [];
      const WHY = 'Its Python is gone: /home/user/dev/oldname/.venv/bin/python';
      const broken = { ...STATUS, path: MFDIR, runnable: false, state: 'broken', state_text: 'The chosen Python environment cannot start Model Forensic. Choose another one.', environment: { id: 'folder', path: `${MFDIR}/.venv`, how: 'mf' } };
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(broken);
        if (u.endsWith('/search')) { calls.push('search'); return jsonRes({ error: { code: 'bad_request', message: WHY } }, 400); }
        if (u.endsWith('/setup') && !(o && o.method === 'POST')) return jsonRes(SETUP(broken, ENVS('folder', { folder: { state: 'broken', detail: WHY, command_id: '', fix: `uv venv --allow-existing ${MFDIR}/.venv` } })));
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [RUN] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!role(root, 'state-problem') && !!button(root, 'Use for recompute'));
        expect(role(root, 'state').dataset.state).toBe('broken');
        expect(role(root, 'state').textContent).toBe('not working');                     // never "ready" from `available`
        const said = (/** @type {string} */ t) => ((root.textContent || '').split(t).length - 1);
        expect(said('The chosen Python environment cannot start Model Forensic.')).toBe(1);
        expect(root.querySelectorAll('[role="alert"]').length).toBe(1);
        expect(calls).toEqual([]);                                                       // a search that cannot work is not tried, so its error is not a second notice
        expect(role(root, 'search').disabled).toBe(true);
        expect(role(root, 'search-off').textContent).toBe('Not available until a Python environment can start Model Forensic.');
        expect(role(root, 'blocked').textContent).toBe('Not available until a Python environment can start Model Forensic.');
        expect(role(root, 'fetch').disabled).toBe(true);
        expect(button(root, 'Use for recompute').disabled).toBe(false);                  // what is on this machine stays usable
        button(root, 'Open setup').click();
        await wait(() => !!root.querySelector('[data-env="folder"]'));
        expect(role(root, 'state-problem')).toBeNull();                                  // in Setup the row says it, next to its fix
        const row = /** @type {HTMLElement} */ (root.querySelector('[data-env="folder"]'));
        expect(row.classList.contains('on')).toBe(true);
        expect(row.textContent).toContain(WHY);
        expect(said(WHY)).toBe(1);
        expect(row.querySelector('.badge-fp')?.textContent).toBe('broken');
        expect(!!row.querySelector('[data-role="copy-fix"]')).toBe(true);
        expect(role(root, 'search')).toBeNull();
      });
    });

    it('the Python environment: always three rows; a row is chosen by its id, another folder by its path, and "Back to automatic" drops the choice', async () => {
      /** @type {string[]} */ const saves = [];
      let sel = 'folder';
      /** @type {any} */ let custom = {};
      const doc = () => SETUP(STATUS, ENVS(sel, { folder: { automatic: sel === 'folder' && !saves.length }, root: { state: 'packages', missing: ['typer'], detail: 'Model Forensic is not installed there.', fix: 'uv pip install -e x', command_id: 'parent_venv_1a2b3c4d' }, custom }), saves.length && sel !== 'folder' ? { command: 'x' } : {});
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, path: MFDIR, state: 'ready', state_text: '' });
        if (u.endsWith('/setup') && o && o.method === 'POST') {
          saves.push(o.body);
          const b = JSON.parse(o.body);
          if (b.venv) { custom = { path: b.venv, state: 'ready', selected: true }; sel = 'custom'; } else if (b.command_id === 'auto') { sel = 'folder'; custom = {}; } else sel = b.command_id === 'folder_venv' ? 'folder' : 'root';
          return jsonRes(doc());
        }
        if (u.endsWith('/setup')) return jsonRes(doc());
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => root.querySelectorAll('.mfb-env').length === 3);
        const rows = () => Array.from(root.querySelectorAll('.mfb-env')).map((el) => /** @type {HTMLElement} */ (el));
        expect(rows().map((el) => el.dataset.env)).toEqual(['folder', 'root', 'custom']);
        expect(rows().map((el) => el.querySelector('.mfb-env-title')?.firstChild?.textContent)).toEqual(['Model Forensic folder', 'Project root', 'Another environment']);
        expect(rows()[0].textContent).toContain('in use · automatic');
        expect(rows()[1].textContent).toContain('missing typer');
        expect(rows()[0].querySelector('.mfb-path')?.getAttribute('data-full')).toBe(`${MFDIR}/.venv`);           // short on the page, in full on hover and with Copy
        expect(rows()[0].querySelector('.mfb-path')?.textContent).toBe('Model Forensic/.venv');
        expect(root.textContent).toContain('The code that runs is always Model Forensic\'s own.');
        expect(role(root, 'env-auto')).toBeNull();                                       // nothing was chosen by hand yet
        expect(root.querySelector('[data-role="other-programs"]')?.textContent).toContain('mf on the PATH');       // any other program: under Advanced
        expect(root.querySelector('input[aria-label="command"]')).toBeNull();
        const pick = (/** @type {number} */ i) => { const r = /** @type {HTMLInputElement} */ (rows()[i].querySelector('input[type="radio"]')); r.checked = true; r.dispatchEvent(new Event('change')); };
        pick(1);
        await wait(() => saves.length === 1 && rows()[1].classList.contains('on'));
        expect(saves[0]).toBe('{"command_id":"parent_venv_1a2b3c4d"}');
        role(root, 'edit-venv').click();
        const input = /** @type {HTMLInputElement} */ (root.querySelector('input[aria-label="Python environment folder"]'));
        input.value = '/home/user/envs/mf/.venv';
        button(root, 'Use this environment').click();
        await wait(() => saves.length === 2 && rows()[2].classList.contains('on'));
        expect(saves[1]).toBe('{"venv":"/home/user/envs/mf/.venv"}');
        role(root, 'env-auto').click();
        await wait(() => saves.length === 3 && rows()[0].classList.contains('on'));
        expect(saves[2]).toBe('{"command_id":"auto"}');
      }, (ctx) => { ctx.tabState('mf_bridge').setupOpen = true; });
    });

    it('a test of a program that is not allowed yet shows its full path first; "Confirm and test" allows it and starts it', async () => {
      /** @type {string[]} */ const posts = [];
      let allowed = false;
      const st = { ...STATUS, path: MFDIR, state: 'ready', state_text: '' };
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(st);
        if (u.endsWith('/setup/test')) { posts.push(`test ${o.body}`); return allowed ? jsonRes({ ok: true, exit_code: 0, timed_out: false, elapsed_s: 1, output: 'Usage: mf', command: ['mf'] }) : jsonRes({ error: { code: 'conflict', message: 'confirm the program first' } }, 409); }
        if (u.endsWith('/setup/confirm')) { posts.push(`confirm ${o.body}`); allowed = true; return jsonRes(SETUP(st, ENVS('folder'))); }
        if (u.endsWith('/setup')) return jsonRes(SETUP(st, ENVS('folder')));
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!root.querySelector('[data-env="root"] [data-role="test"]'));
        /** @type {HTMLButtonElement} */ (root.querySelector('[data-env="root"] [data-role="test"]')).click();
        await wait(() => !!role(root, 'confirm-test'));
        expect(role(root, 'confirm-test').textContent).toContain('/home/user/dev/project/.venv/bin/mf');          // the full program path, as text
        expect(posts).toEqual(['test {"command_id":"parent_venv_1a2b3c4d"}']);
        button(root, 'Confirm and test').click();
        await wait(() => !!role(root, 'test-result'));
        expect(posts.slice(1)).toEqual(['confirm {"command_id":"parent_venv_1a2b3c4d"}', 'test {"command_id":"parent_venv_1a2b3c4d"}']);
        expect(role(root, 'test-result').textContent).toContain('Starts fine');
      }, (ctx) => { ctx.tabState('mf_bridge').setupOpen = true; });
    });

    it('switched off: one sentence and the way to Settings, nothing else', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes({ enabled: false, found: false, available: false, runnable: false, state: 'off', state_text: 'Switched off in Settings.' });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, ctx) => {
        await wait(() => !!role(root, 'state-problem'));
        expect(role(root, 'state').textContent).toBe('off');
        expect(role(root, 'state-problem').textContent).toContain('Switched off in Settings.');
        expect(role(root, 'setup')).toBeNull();
        button(root, 'Open Settings').click();
        expect(ctx.nav).toBe('settings');
      });
    });

    it('an unverifiable process is a note without a Kill button', () => {
      const t = L.orphanView({ orphan: null, orphan_unverified: { pid: 77, run: 'ws1:x' } });
      expect(t).toContain('process 77');
      expect(t).toContain('check it yourself');
      expect(L.orphanView({ orphan: null, orphan_unverified: null })).toBe('');
    });

    it('reports a download left by an earlier backend and kills it on request', async () => {
      let killed = 0;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes({ ...STATUS, orphan: killed ? null : { pid: 4242, run: 'ws1:old', started: 1 } });
        if (u.endsWith('/downloads/kill_orphan') && o && o.method === 'POST') { killed++; return jsonRes({ killed: { pid: 4242 } }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('process 4242'));
        expect(root.textContent).toContain('from an earlier backend is still running');
        button(root, 'Kill it').click();
        await wait(() => killed === 1 && !(root.textContent || '').includes('process 4242'));
        expect(killed).toBe(1);
        expect((root.textContent || '').includes('process 4242')).toBe(false);
      });
    });

    it('a stage checkpoint is shown under the run name (run id first), not under the stage uuid folder', () => {
      const c = (/** @type {string} */ n) => ({ rel_path: `stages/train/stage_output/checkpoints/${n}`, path: `/m/runs/ws/8d3b-uuid/stage_output/checkpoints/${n}`, run_path: `/m/runs/ws/funny/stages/train/stage_output/checkpoints/${n}`, size: 1, mtime: 1 });
      for (const ckpts of [[c('last.ckpt')], [c('last.ckpt'), c('epoch=1-step=10.ckpt')]]) {
        const row = L.runRows({ runs: [{ run: 'ws:funny', checkpoint: ckpts[0], checkpoints: ckpts, configs: [] }] })[0];
        expect(row.checkpointShown).toBe('/m/runs/ws/funny/stages/train/stage_output/checkpoints/last.ckpt');
        expect(row.checkpointPath).toBe('/m/runs/ws/8d3b-uuid/stage_output/checkpoints/last.ckpt');             // the real file, used for export
      }
    });

    it('run list logic: a bare id picks the downloaded run, sameRun matches bare and full ids, a typed unknown id is offered', () => {
      const doc = { runs: [RUN] };
      expect(L.runKey('sleepy_1', doc)).toBe('ws1:sleepy_1');
      expect(L.runKey('other', doc)).toBe('other');
      expect(L.sameRun('ws1:a', 'a')).toBe(true);
      expect(L.sameRun('ws1:a', 'ws2:a')).toBe(false);
      expect(L.sameRun('', 'a')).toBe(false);
      const l = L.runList(doc, { runs: [{ run: 'ws1:sleepy_1', run_id: 'sleepy_1', backend: 'ws1', status: 'Completed' }] }, '');
      expect(l.local.length).toBe(1);
      expect(l.remote[0].local).toBe(true);
      expect(L.runList(doc, null, 'ws9:new_run').open).toBe('ws9:new_run');
      expect(L.runList(doc, null, 'sleepy_1').open).toBe('');
      expect(L.runList(doc, null, 'a b').open).toBe('');
    });
  });

  describe('model forensic page state, paths and environments', () => {
    it('the badge comes from `state`, never from `available`; an older backend is read from its old fields', () => {
      const v = L.stateView({ available: true, found: true, runnable: false, state: 'broken', state_text: 'The chosen Python environment cannot start Model Forensic. Choose another one.' });
      expect([v.state, v.label, v.kind, v.fix, v.ready]).toEqual(['broken', 'not working', 'err', 'setup', false]);
      expect(v.text).toContain('Choose another one.');
      expect(L.stateView({ available: true, state: 'confirm' }).label).toBe('needs confirming');
      expect(L.stateView({ available: true, state: 'no_program' }).label).toBe('not set up');
      expect(L.stateView({ available: true, runnable: true, state: 'ready' }).ready).toBe(true);
      expect(L.stateView({ enabled: false }).state).toBe('off');
      expect(L.stateView({ enabled: true, found: false, available: false }).state).toBe('no_folder');
      expect(L.stateView({ ...STATUS, runnable: false }).state).toBe('broken');
      expect(L.stateView({ ...STATUS, runnable: false, command: null }).state).toBe('no_program');
      expect(L.stateView({ ...STATUS, needs_confirm: true, confirmed: false, program: '/x/mf' }).state).toBe('confirm');
      expect(L.stateView(STATUS).state).toBe('ready');
      expect(L.stateView({ ...STATUS, state: 'something new' }).state).toBe('ready');          // an unknown word is not trusted: the old fields decide
      expect(L.stateView(null).state).toBe('unknown');
      expect(L.stateView(null).ready).toBe(false);
    });
    it('what the lower parts say while nothing can start, and which one notice is shown', () => {
      expect(L.blockedText(STATUS)).toBe('');
      expect(L.blockedText({ ...STATUS, state: 'broken' })).toBe('Not available until a Python environment can start Model Forensic.');
      expect(L.blockedText({ ...STATUS, state: 'confirm' })).toBe('Not available until the program is confirmed.');
      expect(L.blockedText({ ...STATUS, launch_allowed: false })).toBe('Not available: view only.');
      expect(L.blockedText(null)).toContain('no answer');
      const conf = { ...STATUS, state: 'confirm', needs_confirm: true, confirmed: false, program: '/x/mf' };
      expect(L.noticeKind({ ...conf, launch_allowed: false, orphan: { pid: 1 } }, false)).toBe('lan');       // one at a time, by priority
      expect(L.noticeKind({ ...conf, orphan: { pid: 1 } }, false)).toBe('confirm');
      expect(L.noticeKind(conf, true)).toBe('confirm');                                          // the confirmation is on top in Setup too
      expect(L.noticeKind({ ...STATUS, state: 'broken', orphan: { pid: 1 } }, false)).toBe('state');
      expect(L.noticeKind({ ...STATUS, state: 'broken' }, true)).toBe('');                       // in Setup the card says it
      expect(L.noticeKind({ enabled: false, state: 'off' }, true)).toBe('state');
      expect(L.noticeKind({ ...STATUS, orphan: { pid: 1, run: 'r' } }, false)).toBe('orphan');
      expect(L.noticeKind(STATUS, false)).toBe('');
      expect(L.noticeKind(null, false)).toBe('');
      const lan = L.lanParts({ launch_allowed: false, bind_host: '0.0.0.0' });
      expect(lan && lan.text).toContain('listens on 0.0.0.0');
      expect(lan && lan.fix).toContain('GTWB_ALLOW_LAUNCH=1');
      expect(L.lanParts({})).toBeNull();
    });
    it('paths are short: relative to a named folder, else the middle folders go; the file name always stays', () => {
      const long = '/home/user/dev/project/tmp/scripts_collection/_tooling/azure_tooling/model_forensic_pipeline_v2/.mf/artifacts/runs/demo/funny_parrot/stages/train/stage_output/checkpoints/last.ckpt';
      const roots = [{ name: 'downloads', path: '/home/user/dev/project/tmp/scripts_collection/_tooling/azure_tooling/model_forensic_pipeline_v2/.mf/artifacts' }, { name: 'Model Forensic', path: '/home/user/dev/project/tmp/scripts_collection/_tooling/azure_tooling/model_forensic_pipeline_v2/' }];
      expect(L.shortPath('/data/mf/last.ckpt')).toBe('/data/mf/last.ckpt');
      expect(L.shortPath(long, { roots, max: 56 })).toBe('downloads/…/train/stage_output/checkpoints/last.ckpt');       // the longest matching folder names it
      expect(L.shortPath(long, { max: 44 })).toBe('/home/…/stage_output/checkpoints/last.ckpt');
      expect(L.shortPath(`${roots[1].path}.venv`, { roots })).toBe('Model Forensic/.venv');
      expect(L.shortPath(roots[0].path, { roots })).toBe('downloads');
      expect(L.shortPath(`${roots[0].path}x/a.ckpt`, { roots, max: 200 })).toBe('Model Forensic/.mf/artifactsx/a.ckpt');   // a folder is a prefix only at a separator
      for (const p of [long, 'C:\\Users\\user\\dev\\project\\model_forensic_pipeline_v2\\.mf\\artifacts\\runs\\demo\\funny\\last.ckpt', `/a/${'x'.repeat(300)}.ckpt`]) {
        for (const max of [20, 44, 56]) {
          const s = L.shortPath(p, { max });
          expect(s.length <= max).toBe(true);
          expect(s.endsWith('.ckpt')).toBe(true);
        }
      }
      expect(L.shortPath('C:\\Data\\MF\\.mf\\artifacts\\runs\\a\\last.ckpt', { roots: [{ name: 'downloads', path: 'c:/data/mf/.mf/artifacts' }] })).toBe('downloads/runs/a/last.ckpt');
      expect(L.shortPath('')).toBe('');
      expect(L.shortPath(null)).toBe('');
      expect(L.pathRoots({ cache_dir: '/c', path: '/m' }).map((/** @type {any} */ r) => r.name)).toEqual(['downloads', 'Model Forensic']);
      expect(L.pathRoots(null)).toEqual([]);
    });
    it('the environments: always three rows in order; missing fields are filled; what is sent is an id or a folder, never a command', () => {
      const rows = L.environmentRows({ environments: [
        { id: 'root', title: 'Project root', path: '/p/.venv', state: 'packages', detail: 'not installed', missing: ['typer', 'a', 'b', 'c'], fix: 'uv pip install x', selected: false, automatic: false, command_id: 'parent_venv_1' },
        { id: 'folder', path: '/p/mf/.venv', state: 'ready', selected: true, automatic: true, command_id: 'folder_venv' }],
      candidates: [{ id: 'folder_venv', label: 'l', program: '/p/mf/.venv/bin/mf', exists: true, venv: '/p/mf/.venv' }, { id: 'path', label: 'mf on PATH', program: '/usr/bin/mf', exists: true }] });
      expect(rows.map((/** @type {any} */ r) => r.id)).toEqual(['folder', 'root', 'custom']);
      expect(rows[0].title).toBe('Model Forensic folder');
      expect(rows[0].program).toBe('/p/mf/.venv/bin/mf');                           // the full path that a confirmation shows
      expect([rows[0].selected, rows[0].automatic]).toEqual([true, true]);
      expect(rows[2].state).toBe('unset');
      expect(L.envStateView(rows[0])).toEqual({ word: 'ready', kind: 'tp' });
      expect(L.envStateView(rows[1])).toEqual({ word: 'missing typer, a, b +1', kind: 'warn' });
      expect(L.envStateView(rows[2]).word).toBe('not chosen');
      expect(L.envStateView({ ...rows[1], state: 'broken' }).kind).toBe('fp');
      expect(L.envStateView({ ...rows[1], state: 'missing' }).word).toBe('not found');
      expect(L.envChoice(rows[0])).toEqual({ command_id: 'folder_venv' });
      expect(L.envChoice({ ...rows[0], commandId: '' })).toBeNull();
      expect(L.envChoice(rows[2])).toBeNull();
      expect(L.envChoice({ ...rows[2], path: '/e/.venv', state: 'ready', commandId: 'x' })).toEqual({ venv: '/e/.venv' });
      expect(L.envChoice({ ...rows[2], path: '/e/.venv', state: 'broken' })).toBeNull();
      expect(L.otherPrograms({ environments: [{ id: 'folder', path: '/p/mf/.venv', command_id: 'folder_venv' }], candidates: [{ id: 'folder_venv', program: 'a', venv: '/p/mf/.venv' }, { id: 'path', program: '/usr/bin/mf' }] }).map((/** @type {any} */ c) => c.id)).toEqual(['path']);
      expect(L.environmentRows(null).map((/** @type {any} */ r) => r.state)).toEqual(['missing', 'missing', 'unset']);
      expect(L.environmentRows({ environments: [{ id: 'folder', state: 'weird' }] })[0].state).toBe('missing');
    });
    it('the configs of a run: one per real step; a copy that a later stage repeats is not a second config, and nothing is dropped', () => {
      const S = 'stage_output/summaries/';
      const f = (/** @type {string} */ path, /** @type {string} */ stage, /** @type {string} */ run = `ws:${stage}-1`) => ({ path, ref: `${run}::${path}`, stage, size: 10, cached: false });
      const names = (/** @type {any[]} */ xs) => xs.map((x) => `${x.stage}|${x.path.split('/').slice(-2)[0]}`);
      // a plain run: the evaluate stage lists the training config again
      const plain = [f(`${S}train/composed_config.yaml`, 'train'), f('stage_output/checkpoints/last.ckpt', 'train'), f(`${S}train/composed_config.yaml`, 'evaluate_torch'), f(`${S}evaluate_torch/composed_config.yaml`, 'evaluate_torch')];
      const p = L.mainConfigs(plain);
      expect(names(p.main)).toEqual(['train|train', 'evaluate_torch|evaluate_torch']);
      expect(names(p.others)).toEqual(['evaluate_torch|train']);                            // still reachable under "All files"
      expect(p.main.map((/** @type {any} */ x) => L.configLabel(x, p.main))).toEqual(['train · composed_config.yaml', 'evaluate_torch · composed_config.yaml']);
      expect(L.defaultFileSelection(plain).refs).toEqual([plain[1].ref, plain[0].ref]);
      // inside a stage the config directly in summaries/<folder>/ is the one; a deeper one is kept apart
      const deep = [f(`${S}train/composed_config.yaml`, 'train'), f(`${S}train/hydra/composed_config.yaml`, 'train'), f('outputs/composed_config.yaml', 'export')];
      expect(names(L.mainConfigs(deep).main)).toEqual(['train|train', 'export|outputs']);     // a stage without a direct one keeps what it has
      expect(L.mainConfigs(deep).others.length).toBe(1);
      // fine-tune, as two stages (the second repeats the first one's config) and as two folders of one stage
      const ft = [f(`${S}train/composed_config.yaml`, 'train'), f(`${S}train/composed_config.yaml`, 'train_finetune'), f(`${S}train_finetune/composed_config.yaml`, 'train_finetune')];
      expect(names(L.mainConfigs(ft).main)).toEqual(['train|train', 'train_finetune|train_finetune']);
      const one = [f(`${S}train/composed_config.yaml`, 'train'), f(`${S}train_finetune/composed_config.yaml`, 'train')];
      const o = L.mainConfigs(one);
      expect(o.main.length).toBe(2);
      expect(o.main.map((/** @type {any} */ x) => L.configLabel(x, o.main))).toEqual(['train · train · composed_config.yaml', 'train · train_finetune · composed_config.yaml']);
      expect(L.defaultFileSelection(one).refs).toEqual([one[0].ref]);
      // what Azure really holds: every stage saves its config twice, in outputs/ and in summaries/<folder>/
      const real = [f('outputs/composed_config.yaml', 'train'), f(`${S}train/composed_config.yaml`, 'train'), f('outputs/composed_config.yaml', 'evaluate_torch'), f(`${S}evaluate_torch_offline/composed_config.yaml`, 'evaluate_torch')];
      expect(names(L.mainConfigs(real).main)).toEqual(['train|train', 'evaluate_torch|evaluate_torch_offline']);
      expect(L.mainConfigs(real).others.length).toBe(2);
      // pretrain and train_finetune are both a training step: both write summaries/train, both are real, in the evaluation it is a copy
      const two = [f(`${S}train/composed_config.yaml`, 'pretrain'), f(`${S}train/composed_config.yaml`, 'train_finetune'), f(`${S}train/composed_config.yaml`, 'evaluate_torch'), f(`${S}evaluate_torch_offline/composed_config.yaml`, 'evaluate_torch')];
      expect(names(L.mainConfigs(two).main)).toEqual(['pretrain|train', 'train_finetune|train', 'evaluate_torch|evaluate_torch_offline']);
      // whichever stage the listing names first
      expect(names(L.mainConfigs([plain[2], plain[3], plain[0]]).main)).toEqual(['evaluate_torch|evaluate_torch', 'train|train']);
      // a repeated step: the same stage and path under another run id; both are real and told apart by the run id
      const rep = [f(`${S}train/composed_config.yaml`, 'train', 'ws:olden_ear_aaa111'), f(`${S}train/composed_config.yaml`, 'train', 'ws:olden_ear_bbb222')];
      const r = L.mainConfigs(rep);
      expect(r.main.length).toBe(2);
      expect(r.others.length).toBe(0);
      expect(r.main.map((/** @type {any} */ x) => L.configLabel(x, r.main))).toEqual(['train · aaa111 · composed_config.yaml', 'train · bbb222 · composed_config.yaml']);
      expect(L.mainConfigs([])).toEqual({ main: [], others: [] });
      expect(L.mainConfigs(/** @type {any} */ (null))).toEqual({ main: [], others: [] });
      expect(L.configLabel({ path: 'composed_config.yaml', stage: '' }, [])).toBe('composed_config.yaml');
    });
    it('downloaded configs follow the same rule: the copy of another stage is not listed as a second config', () => {
      const c = (/** @type {string} */ rel) => ({ name: rel.split('/').slice(-2)[0], rel_path: rel, path: `/c/runs/ws/r/${rel}` });
      const both = L.localConfigs([c('stages/train/stage_output/summaries/train/composed_config.yaml'), c('stages/evaluate_torch/stage_output/summaries/train/composed_config.yaml'), c('stages/evaluate_torch/stage_output/summaries/evaluate_torch/composed_config.yaml')]);
      expect(both.main.map((x) => x.label)).toEqual(['train', 'evaluate_torch']);
      expect(both.others.map((x) => x.path)).toEqual(['/c/runs/ws/r/stages/evaluate_torch/stage_output/summaries/train/composed_config.yaml']);
      expect(L.localConfigs(RUN.configs).main.map((x) => x.label)).toEqual(['train', 'evaluate_torch_offline']);
      const rows = L.runRows({ runs: [{ run: 'ws:r', checkpoint: null, configs: [c('stages/train/stage_output/summaries/train/composed_config.yaml'), c('stages/evaluate_torch/stage_output/summaries/train/composed_config.yaml')] }] });
      expect([rows[0].configs.length, rows[0].moreConfigs.length]).toEqual([1, 1]);
      expect(L.localConfigs(null)).toEqual({ main: [], others: [] });
    });
    it('an older backend without `environments`: the rows are read from its candidates', () => {
      const old = { local: { venv: '/e/.venv' }, venv_problem: '', candidates: [
        { id: 'folder_venv', label: 'a', program: '/m/.venv/bin/mf', exists: true, broken: 'interpreter missing', venv: '/m/.venv', selected: false },
        { id: 'parent_venv_9', label: 'b', program: '/p/.venv/bin/mf', exists: true, broken: '', venv: '/p/.venv', selected: true },
        { id: 'custom_venv', label: 'c', program: '/e/.venv/bin/mf', exists: true, broken: '', venv: '/e/.venv', selected: false }] };
      const rows = L.environmentRows(old);
      expect(rows.map((/** @type {any} */ r) => [r.state, r.selected, r.commandId])).toEqual([['broken', false, ''], ['ready', true, 'parent_venv_9'], ['ready', false, '']]);
      expect(rows[0].detail).toBe('interpreter missing');
      expect(rows[2].path).toBe('/e/.venv');
      expect(L.environmentRows({ ...old, local: { venv: '/p/.venv' } })[2].state).toBe('unset');                  // the project root is not listed a second time
    });
  });

  describe('model forensic failure hints and setup logic', () => {
    it('each failure maps to a fix: cache, files, timeout, start, auth; nothing for success or cancel', () => {
      const f = (/** @type {any} */ x) => L.failureHint({ finished: true, state: 'failed', log: [], ...x });
      expect(f({ error: 'x: set mf.cache_dir to C:\\art\\mf' }).path).toBe('C:\\art\\mf');
      expect(f({ error: 'the download finished but its files cannot be found: x' }).kind).toBe('files');
      expect(f({ state: 'timeout', error: 'stopped after the time limit' }).kind).toBe('timeout');
      expect(f({ error: 'could not start Model Forensic: No such file' }).kind).toBe('start');
      const auth = f({ error: 'Model Forensic exited with code 2', log: ['error: DefaultAzureCredential failed to retrieve a token: please run az login'] });
      expect(auth.kind).toBe('auth');
      expect(auth.text).toContain('az login');
      expect(f({ error: 'weird' }).kind).toBe('');
      expect(L.failureHint({ finished: true, state: 'done' }).kind).toBe('');
      expect(L.failureHint({ finished: true, state: 'cancelled', error: 'cancelled' }).kind).toBe('');
      expect(L.failureHint(null).kind).toBe('');
    });
    it('checkpoint names: epoch, step and stage are read from the path; last.ckpt first, then the highest step; the default is last.ckpt, else the highest step', () => {
      expect(L.parseCkptName('stages/train/stage_output/checkpoints/epoch=3-step=1200.ckpt')).toEqual({ name: 'epoch=3-step=1200.ckpt', epoch: 3, step: 1200, stage: 'train' });
      expect(L.parseCkptName('stage_output/checkpoints/last.ckpt')).toEqual({ name: 'last.ckpt', epoch: null, step: null, stage: '' });
      expect(L.parseCkptName('stages\\eval\\epoch=12-step=7-v1.ckpt').step).toBe(7);
      const mk = (/** @type {string} */ rel, /** @type {any} */ x = {}) => ({ rel_path: rel, path: `/p/${rel}`, size: 1, ...x });
      const run = { checkpoints: [mk('c/epoch=0-step=100.ckpt'), mk('c/epoch=9-step=900.ckpt'), mk('c/other.ckpt', { mtime: 5 }), mk('c/last.ckpt'), mk('c/epoch=4-step=400.ckpt')] };
      expect(L.ckptList(run).map((/** @type {any} */ c) => c.name)).toEqual(['last.ckpt', 'epoch=9-step=900.ckpt', 'epoch=4-step=400.ckpt', 'epoch=0-step=100.ckpt', 'other.ckpt']);
      expect(L.pickCheckpoint(L.ckptList(run), undefined).name).toBe('last.ckpt');
      expect(L.pickCheckpoint(L.ckptList(run), '/p/c/epoch=4-step=400.ckpt').step).toBe(400);
      expect(L.pickCheckpoint(L.ckptList(run), '/p/gone.ckpt').name).toBe('last.ckpt');                 // a choice that is no longer listed
      const noLast = { checkpoints: [mk('c/epoch=0-step=100.ckpt'), mk('c/epoch=9-step=900.ckpt')] };
      expect(L.pickCheckpoint(L.ckptList(noLast)).step).toBe(900);
      expect(L.pickCheckpoint([])).toBeNull();
      expect(L.ckptList({ checkpoint: mk('x/last.ckpt') }).length).toBe(1);                              // an older backend: just the one
      expect(L.ckptLabel(L.ckptList(run)[1])).toContain('epoch 9 · step 900');
    });
    it('a choice made before is kept in the rows; "use" hands the chosen checkpoint to Run Control', () => {
      const mk = (/** @type {string} */ rel) => ({ rel_path: rel, path: `/p/${rel}`, size: 1 });
      const r = { run: 'w:r', checkpoint: mk('last.ckpt'), checkpoints: [mk('last.ckpt'), mk('epoch=1-step=10.ckpt')], configs: [], checkpoints_total: 30 };
      const rows = L.runRows({ runs: [r] }, { 'w:r': '/p/epoch=1-step=10.ckpt' });
      expect(rows[0].selected).toBe('/p/epoch=1-step=10.ckpt');
      expect(rows[0].total).toBe(30);
      expect(L.runRows({ runs: [r] })[0].selected).toBe('/p/last.ckpt');
      const st = /** @type {any} */ ({});
      expect(L.applyToLauncher(st, r, '/p/epoch=1-step=10.ckpt').message).toContain('epoch=1-step=10.ckpt');
      expect(st.values.eval_capture.EVAL_CHECKPOINT_PATH).toBe('/p/epoch=1-step=10.ckpt');
      const st2 = /** @type {any} */ ({});
      L.applyToLauncher(st2, r, '/elsewhere/evil.ckpt');                                                  // not one of the run's checkpoints: the default
      expect(st2.values.eval_capture.EVAL_CHECKPOINT_PATH).toBe('/p/last.ckpt');
    });
    it('"use" without an explicit choice passes no path, and an orphaned plan is named a plan', () => {
      expect(L.chosenPath({}, 'w:r')).toBe('');
      expect(L.chosenPath({ 'w:r': '/p/x.ckpt' }, 'w:r')).toBe('/p/x.ckpt');
      expect(L.orphanView({ orphan: { run: 'w:r', pid: 7, kind: 'plan' } })).toContain('A plan of w:r (process 7)');
      expect(L.orphanView({ orphan: { run: 'w:r', pid: 7 } })).toContain('A download of w:r');
    });
    it('files of a run are grouped by stage, checkpoints best first; the preselection is last.ckpt and the training config; picks are summed', () => {
      const f = (/** @type {string} */ path, /** @type {string} */ stage, /** @type {any} */ size = 10, /** @type {any} */ x = {}) => ({ path, ref: `r-${stage}::${path}`, stage, size, cached: false, ...x });
      const C = 'stage_output/checkpoints/';
      const files = [f(`${C}epoch=1-step=200.ckpt`, 'train'), f(`${C}last.ckpt`, 'train'), f(`${C}epoch=9-step=900.ckpt`, 'train'), f('stage_output/summaries/train/composed_config.yaml', 'train'),
        f('user_logs/a.txt', 'train'), f(`${C}last.ckpt`, 'evaluate'), f('stage_output/summaries/eval/composed_config.yaml', 'evaluate')];
      const g = L.fileGroups(files);
      expect(g.map((x) => x.stage)).toEqual(['train', 'evaluate']);
      expect(g[0].checkpoints.map((x) => x.path.split('/').pop())).toEqual(['last.ckpt', 'epoch=9-step=900.ckpt', 'epoch=1-step=200.ckpt']);
      expect(g[0].configs.length).toBe(1);
      expect(g[0].others.length).toBe(1);
      const d = L.defaultFileSelection(files);
      expect(d.refs).toEqual([`r-train::${C}last.ckpt`, 'r-train::stage_output/summaries/train/composed_config.yaml']);
      expect(d.note).toContain('last.ckpt and the training composed_config.yaml');
      const noLast = [f(`${C}epoch=1-step=200.ckpt`, 'train'), f(`${C}epoch=9-step=900.ckpt`, 'train')];
      expect(L.defaultFileSelection(noLast).refs).toEqual([`r-train::${C}epoch=9-step=900.ckpt`]);
      expect(L.defaultFileSelection(noLast).note).toContain('no last.ckpt');
      expect(L.defaultFileSelection([]).refs).toEqual([]);
      expect(L.pickedSummary(files, [`r-train::${C}last.ckpt`, 'nope'])).toBe('1 file(s), 10 B');
      expect(L.pickedSummary([f('a.ckpt', 's', null)], ['r-s::a.ckpt'])).toContain('unknown size');
      expect(L.fileLabel(f(`${C}epoch=2-step=300.ckpt`, 'train', 1.5e9, { cached: true }))).toBe('epoch 2 · step 300 (1.5 GB) - already downloaded');
    });
    it('the checkpoint to export is the one that was asked for (name and stage); a stage is read from <run>/<stage>/... too', () => {
      const files = [{ ref: 'a', path: 'stage_output/checkpoints/last.ckpt', stage: 'train' }, { ref: 'b', path: 'x/epoch=1-step=2.ckpt', stage: 'evaluate' }, { ref: 'c', path: 'cfg.yaml', stage: 'train' }];
      expect(L.wantedCkpt(files, ['c', 'b'])).toEqual({ name: 'epoch=1-step=2.ckpt', stage: 'evaluate' });
      expect(L.wantedCkpt(files, ['c'])).toBeNull();
      const result = { checkpoints: [{ rel_path: 'evaluate/stage_output/checkpoints/last.ckpt', path: '/e/last.ckpt', stage: 'evaluate', size: 1 }, { rel_path: 'train/stage_output/checkpoints/last.ckpt', path: '/t/last.ckpt', stage: 'train', size: 1 }] };
      expect(L.ckptToExport(result, { name: 'last.ckpt', stage: 'train' })).toBe('/t/last.ckpt');
      expect(L.ckptToExport(result, { name: 'last.ckpt', stage: 'nope' })).toBe('/t/last.ckpt');                 // same name: the training stage first
      expect(L.ckptToExport({ checkpoints: [] }, { name: 'last.ckpt', stage: '' })).toBe('');
      expect(L.parseCkptName('train/stage_output/checkpoints/last.ckpt').stage).toBe('train');
      expect(L.parseCkptName('stage_output/checkpoints/last.ckpt').stage).toBe('');
      expect(L.parseCkptName('stages/eval/stage_output/checkpoints/last.ckpt').stage).toBe('eval');
      expect(L.parseCkptName('outputs/summaries/x.ckpt').stage).toBe('');
      expect(L.parseCkptName('summaries/stage_output/x.ckpt').stage).toBe('');
      const st = /** @type {any} */ ({});
      expect(L.applyPathToLauncher(st, '/home/u/ckpts/r_last.ckpt', { run: 'ws:r', configs: [] }).ok).toBe(true);
      expect(st.values.eval_capture.EVAL_CHECKPOINT_PATH).toBe('/home/u/ckpts/r_last.ckpt');
      expect(L.applyPathToLauncher({}, '', { run: 'x' }).ok).toBe(false);
    });
    it('single-file support, the other-folder hint and the retry of chosen files', () => {
      expect(L.singleFileBlocked({ single_file: false })).toContain('mf download --path');
      expect(L.singleFileBlocked({ single_file: true })).toBe('');
      expect(L.singleFileBlocked({})).toBe('');                                         // not known yet: not blocked
      const wrote = L.otherFolderHint({ mf_wrote_to: '/a/art' }, { cache_dir: '/b/art' });
      expect(wrote?.folder).toBe('/a/art');
      expect(wrote?.clear).toBe(false);
      expect(wrote?.text).toContain('/b/art');
      expect(L.otherFolderHint({ mf_wrote_to: '/a/art/' }, { cache_dir: '/a/art' })).toBeNull();
      expect(L.otherFolderHint({ mf_wrote_to: 'C:\\Art' }, { cache_dir: 'c:/art' })).toBeNull();
      expect(L.otherFolderHint({ mf_wrote_to: '' }, { cache_dir: '/b' })).toBeNull();
      // a hand-set folder without a runs/ tree (the checkpoint folder) while MF's own folder has one: offer to go back to MF's own
      const ck = { cache_explicit: true, cache_has_runs: false, mf_default_has_runs: true, mf_default_dir: '/mf/.mf/artifacts', cache_dir: '/home/u/checkpoints' };
      expect(L.otherFolderHint(ck, null)?.clear).toBe(true);
      expect(L.otherFolderHint(ck, null)?.folder).toBe('/mf/.mf/artifacts');
      expect(L.otherFolderHint({ ...ck, cache_has_runs: true }, null)).toBeNull();
      expect(L.otherFolderHint({ ...ck, cache_explicit: false }, null)).toBeNull();
      const job = { finished: true, state: 'failed', run: 'w:r', profile: 'paths', steps: ['paths'], paths: ['x::a.ckpt'], summary: { failed: 1 } };
      expect(L.retryTarget(job)).toEqual({ run: 'w:r', profile: 'paths', paths: ['x::a.ckpt'] });
      expect(L.retryTarget({ ...job, paths: [] })).toBeNull();
      expect(L.retryTarget({ ...job, steps: ['list'] })).toBeNull();
    });
    it('retry is offered only for a failed download with failed files; the plan answer reads as one line per profile', () => {
      const base = { finished: true, state: 'failed', run: 'w:r', profile: 'both', steps: ['checkpoint_only', 'configs'], summary: { failed: 2 } };
      expect(L.retryTarget(base)).toEqual({ run: 'w:r', profile: 'both' });
      expect(L.retryTarget({ ...base, summary: { failed: 0 } })).toBeNull();
      expect(L.retryTarget({ ...base, state: 'done' })).toBeNull();
      expect(L.retryTarget({ ...base, steps: ['plan'] })).toBeNull();
      expect(L.retryTarget({ ...base, steps: ['doctor_live'], profile: 'doctor_live' })).toBeNull();
      expect(L.retryTarget({ ...base, profile: 'logs' })).toBeNull();
      expect(L.retryTarget(null)).toBeNull();
      const plan = { profile: 'checkpoint_only', result: { plan: [{ profile: 'checkpoint_only', files: 21, bytes: 2012300000, unknown_size: 0, cached: 3 }, { profile: 'configs', files: 2, bytes: 1, unknown_size: 0, cached: 0 }] } };
      expect(L.planLines(plan)).toEqual(['checkpoint_only: 21 file(s), 2.0 GB, 3 already cached']);
      expect(L.planLines({ profile: 'both', result: plan.result }).length).toBe(2);
      expect(L.planLines(null)).toEqual([]);
    });
    it('exit codes: 127 and 126 are explained (also from the error text), others are not; the tail keeps the last lines', () => {
      const f = (/** @type {any} */ x) => L.failureHint({ finished: true, state: 'failed', log: [], ...x });
      const h127 = f({ exit_code: 127, log: ['sh: 1: /x/python: not found'], error: 'Model Forensic exited with code 127 (see the log)' });
      expect(h127.kind).toBe('env');
      expect(h127.text).toBe('The program or its Python interpreter could not be started: sh: 1: /x/python: not found; choose another Python environment in Model Forensic\'s Setup.');
      expect(f({ error: 'Model Forensic exited with code 127 (see the log)' }).text).toBe('The program or its Python interpreter could not be started; choose another Python environment in Model Forensic\'s Setup.');
      expect(f({ exit_code: 126 }).text).toContain('not executable');
      // the line that says why, not simply the first one
      const noisy = f({ exit_code: 127, log: ['starting', 'INFO loading', '/m/.venv/bin/mf: line 2: /gone/python: No such file or directory', 'trailing'] });
      expect(noisy.text).toContain('/gone/python: No such file or directory');
      expect(f({ exit_code: 127, log: ['a', 'b', 'last words'] }).text).toContain(': last words;');
      expect(L.relevantLine({ log: [] })).toBe('');
      expect(f({ exit_code: 2, error: 'Model Forensic exited with code 2' }).kind).toBe('');
      expect(L.exitCodeOf({ exit_code: 0 })).toBe(0);
      expect(L.exitCodeOf({ error: 'Model Forensic exited with code 126 (see the log)' })).toBe(126);
      expect(L.exitCodeOf({})).toBeNull();
      const log = Array.from({ length: 30 }, (_, i) => `line ${i}`);
      expect(L.logTail({ log }, 3)).toBe('line 27\nline 28\nline 29');
      expect(L.logTail({ log: ['', '  ', 'a'] })).toBe('a');
      expect(L.logTail(null)).toBe('');
    });
    it('command rows carry the broken reason and the environment folder', () => {
      const rows = L.commandRows({ candidates: [{ id: 'folder_venv', label: 'x', program: '/m/.venv/bin/mf', exists: true, broken: 'interpreter /old/python missing', venv: '/m/.venv' }] });
      expect(rows[0].broken).toBe('interpreter /old/python missing');
      expect(rows[0].venv).toBe('/m/.venv');
    });
    it('the LAN message appears only when the backend says launch is not allowed', () => {
      expect(L.lanView({ launch_allowed: true })).toBe('');
      expect(L.lanView({})).toBe('');
      expect(L.lanView({ launch_allowed: false, bind_host: '0.0.0.0' })).toContain('127.0.0.1');
    });
    it('location lines, shadow notes, command rows and test view', () => {
      const setup = { locations: [{ what: 'a', value: '/x', state: 'ok', used: true }, { what: 'b', value: '', state: 'not set' }, { what: 'c', value: '/y', state: 'not an MF folder' }, { what: 'd', value: '/z', state: 'ok', overridden: true }],
        shadowed: { path: 'GTWB_MF_PATH', cache_dir: 'GTWB_MF_CACHE_DIR' }, candidates: [{ id: 'path', label: 'mf on PATH', program: 'mf', exists: false }] };
      const ll = L.locationLines(setup);
      expect(ll.map((/** @type {any} */ x) => x.state)).toEqual(['used', 'not set', 'not an MF folder', 'ignored (a higher one is set)']);
      expect(ll[1].text).toContain('(not set)');
      expect(L.shadowText(setup)[0]).toContain('GTWB_MF_PATH overrides the path');
      expect(L.shadowText(setup)[1]).toContain('cache dir');
      expect(L.commandRows(setup)).toEqual([{ id: 'path', label: 'mf on PATH', program: 'mf', exists: false, selected: false, broken: '', venv: '' }]);
      expect(L.testView({ ok: true, elapsed_s: 1 }).kind).toBe('tp');
      expect(L.testView({ ok: false, exit_code: 1 }).text).toContain('exit code 1');
      expect(L.testView({ timed_out: true, elapsed_s: 30 }).text).toContain('30 s');
    });
    it('the API client posts only JSON bodies with ids and folders', async () => {
      /** @type {any[]} */ const seen = [];
      const api = new A.MfBridgeApi('', async (/** @type {string} */ u, /** @type {any} */ o) => { seen.push([u, o.method, o.body]); return jsonRes({}); });
      await api.save({ path: '/p' });
      await api.test('folder_venv');
      await api.clear(['path']);
      await api.doctor(true);
      await api.setup('/f x');
      expect(seen.map((x) => `${x[1]} ${x[0]} ${x[2] || ''}`)).toEqual(['POST /api/x/mf_bridge/setup {"path":"/p"}', 'POST /api/x/mf_bridge/setup/test {"command_id":"folder_venv"}',
        'POST /api/x/mf_bridge/setup/clear {"keys":["path"]}', 'POST /api/x/mf_bridge/doctor {"live":true}', 'GET /api/x/mf_bridge/setup?folder=%2Ff%20x ']);
    });
  });

  describe('optional tab probe', () => {
    it('a tab with probeKey enabled is shown when the add-on is on but not found, hidden when off', async () => {
      const tabs = [{ id: 'mf_bridge', probe: '/p', probeKey: 'enabled' }];
      const a = { style: { display: '' } };
      const nav = { querySelector: () => a };
      expect(await P.probeTabs(nav, tabs, { mode: 'api', _send: async () => ({ enabled: true, available: false, found: false }) })).toEqual(['mf_bridge']);
      expect(a.style.display).toBe('');
      expect(await P.probeTabs(nav, tabs, { mode: 'api', _send: async () => ({ enabled: false, available: false }) })).toEqual([]);
      expect(a.style.display).toBe('none');
      expect(await P.probeTabs(nav, tabs, { mode: 'api', _send: async () => ({ available: true }) })).toEqual([]);    // the named flag decides
    });
    /** A nav with one probed button. @param {string} display */
    function fakeNav(display = '') {
      const btn = { style: { display } };
      return { btn, nav: { querySelector: (/** @type {string} */ sel) => (sel.includes('data-tab="mf_bridge"') ? btn : null) } };
    }
    const tabs = [{ id: 'mf_bridge', probe: '/api/x/mf_bridge/status' }, { id: 'other' }];
    it('shows the entry only when the backend says available: true', async () => {
      const { btn, nav } = fakeNav();
      const urls = [];
      const shown = await P.probeTabs(nav, tabs, { mode: 'api', _send: async (/** @type {string} */ m, /** @type {string} */ u) => { urls.push(u); return { available: true }; } });
      expect(shown).toEqual(['mf_bridge']);
      expect(btn.style.display).toBe('');
      expect(urls).toEqual(['/api/x/mf_bridge/status']);
    });
    it('stays hidden for available: false, a missing flag, a 404, a thrown error and the mock mode', async () => {
      const cases = [
        { mode: 'api', _send: async () => ({ available: false }) },
        { mode: 'api', _send: async () => ({ found: true }) },
        { mode: 'api', _send: async () => null },
        { mode: 'api', _send: async () => { const e = new Error('not found'); /** @type {any} */ (e).status = 404; throw e; } },
        { mode: 'api', _send: async () => { throw new TypeError('network down'); } },
        { mode: 'mock', _send: async () => { throw new Error('mock mode must not call the backend'); } },
      ];
      for (const client of cases) {
        const { btn, nav } = fakeNav();
        const shown = await P.probeTabs(nav, tabs, /** @type {any} */ (client));
        expect(shown).toEqual([]);
        expect(btn.style.display).toBe('none');
      }
    });
    it('a tab without a button in the nav is skipped without error, and tabs without a probe are never touched', async () => {
      const shown = await P.probeTabs({ querySelector: () => null }, tabs, { mode: 'api', _send: async () => ({ available: true }) });
      expect(shown).toEqual([]);
    });
  });

  describe('read-only settings', () => {
    it('a row with an action says so and points to the button instead of the environment variable first', () => {
      const note = SL.applyNote({ readonly: true, env_var: 'GTWB_MF_PATH', repo: { file: 'config/mf.local.toml', path: 'path' }, action: { tab: 'mf_bridge', label: 'Open Model Forensic setup' } });
      expect(note).toContain('Open Model Forensic setup');
      expect(note.indexOf('Open Model Forensic setup')).toBeLessThan(note.indexOf('GTWB_MF_PATH'));
    });
    it('a read-only row says where to set it', () => {
      const note = SL.applyNote({ readonly: true, env_var: 'GTWB_MF_COMMAND', repo: { file: 'config/mf.local.toml', path: 'command' }, apply: 'live' });
      expect(note).toContain('Read-only here');
      expect(note).toContain('GTWB_MF_COMMAND');
      expect(note).toContain('config/mf.local.toml');
      expect(SL.applyNote({ apply: 'live' })).toBe('');
    });
  });
}
