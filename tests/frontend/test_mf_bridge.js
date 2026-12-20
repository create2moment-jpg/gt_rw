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
      const tr = R.navSections().find((/** @type {any} */ g) => g.section.id === 'training').tabs.map((/** @type {any} */ t) => t.id);
      expect(tr.indexOf('mf_bridge')).toBe(tr.indexOf('trainprobe') + 1);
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
      expect(r.message).toContain('train, evaluate_torch_offline');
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
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => responder(u, o));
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

    it('without Model Forensic it says why and offers no download', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes({ available: false, found: false, enabled: true, reason: 'no Model Forensic folder: set mf.path or GTDEBUG_MF_PATH' });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('not found'));
        expect(root.textContent).toContain('Model Forensic not found.');
        expect(root.textContent).toContain('set mf.path or GTDEBUG_MF_PATH');
        expect(button(root, 'Download')).toBe(undefined);
        expect(root.querySelector('input')).toBeNull();
      });
    });

    it('lists downloaded runs as text, and "Use for recompute" fills the launcher checkpoint and switches to Run Control', async () => {
      await withTab((u) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: STATUS.cache_dir, runs: [{ ...RUN, run: 'ws1:<img src=x onerror=alert(1)>' }, RUN] });
        if (u.includes('/resolve?run=ws1%3Asleepy_1')) return jsonRes({ run: 'ws1:sleepy_1', ...RUN });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, ctx) => {
        await wait(() => !!root.querySelector('.mfb-run-row'));
        expect(root.querySelectorAll('.mfb-run-row').length).toBe(2);
        expect(root.textContent).toContain('<img src=x onerror=alert(1)>');       // shown as text, never parsed as markup
        expect(root.querySelector('img')).toBeNull();
        expect(root.textContent).toContain('last.ckpt');
        expect(root.textContent).toContain('config evaluate_torch_offline');
        const use = Array.from(root.querySelectorAll('button')).filter((b) => b.textContent === 'Use for recompute')[1];
        use.click();
        await wait(() => ctx.nav === 'launcher');
        expect(ctx.nav).toBe('launcher');
        const ls = ctx.tabState('launcher');
        expect(ls.command).toBe('eval_capture');
        expect(ls.values.eval_capture.EVAL_CHECKPOINT_PATH).toBe(RUN.checkpoint.path);
      });
    });

    it('rejects a bad run id before any request, then starts a job, follows it and refreshes the list when it ends', async () => {
      /** @type {string[]} */ const posts = [];
      let polls = 0;
      let runsCalls = 0;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads') && o && o.method === 'POST') { posts.push(o.body); return jsonRes({ id: 'mf-1', run: 'ws1:r1', state: 'running', finished: false, step: 1, steps: ['checkpoint_only', 'configs'], elapsed_s: 1, log: [], log_total: 0, summary: {} }); }
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-1')) {
          polls++;
          return jsonRes({ id: 'mf-1', run: 'ws1:r1', state: 'done', finished: true, step: 2, steps: ['checkpoint_only', 'configs'], elapsed_s: 4, summary: { files: 3, cached: 0 }, log: ['3 files (0 already cached, 0 failed)'], log_total: 1 });
        }
        if (u.endsWith('/runs')) { runsCalls++; return jsonRes({ cache_dir: STATUS.cache_dir, runs: runsCalls > 1 ? [RUN] : [] }); }
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Download'));
        const input = /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run'));
        input.value = '-rf';
        button(root, 'Download').click();
        await wait(() => (root.querySelector('.mfb-problem')?.textContent || '') !== '');
        expect(root.querySelector('.mfb-problem')?.textContent).toContain('letters, digits');
        expect(posts.length).toBe(0);
        input.value = 'ws1:r1';
        button(root, 'Download').click();
        await wait(() => (root.textContent || '').includes('3 files (0 already cached'));
        expect(posts).toEqual(['{"run_id":"ws1:r1","profile":"both"}']);
        expect(polls).toBeGreaterThan(0);
        expect(root.textContent).toContain('ws1:r1: finished');
        expect((root.textContent || '').includes('null')).toBe(false);          // an empty slot never shows as the text "null"
        await wait(() => !!root.querySelector('.mfb-run-row'));
        expect(root.querySelectorAll('.mfb-run-row').length).toBe(1);
      });
    });

    it('shows the backend message of a refused or failed download', async () => {
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads') && o && o.method === 'POST') return jsonRes({ error: { code: 'bad_request', message: 'a download is already running (ws1:x, job mf-9)' } }, 400);
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Download'));
        /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run')).value = 'abc';
        button(root, 'Download').click();
        await wait(() => (root.querySelector('.mfb-problem')?.textContent || '') !== '');
        expect(root.querySelector('.mfb-problem')?.textContent).toContain('a download is already running');
        expect(button(root, 'Download').disabled).toBe(false);
      });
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
        expect(button(root, 'Download').disabled).toBe(true);
        expect(button(root, 'Cancel').disabled).toBe(false);
      });
    });

    it('a failed poll is retried and never marks the job finished; after the retries it says contact was lost and offers "Check again"', async () => {
      let polls = 0;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads') && o && o.method === 'POST') return jsonRes({ id: 'mf-2', run: 'ws1:r2', state: 'running', finished: false, step: 1, steps: ['configs'], elapsed_s: 1, log: [], log_total: 0, summary: {} });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-2')) {
          polls++;
          if (polls <= 2) return jsonRes({ error: { code: 'internal_error', message: 'hiccup' } }, 500);
          if (polls === 3) return jsonRes({ id: 'mf-2', run: 'ws1:r2', state: 'done', finished: true, step: 1, steps: ['configs'], elapsed_s: 5, summary: { files: 1, cached: 0 }, log: ['ok'], log_total: 1 });
        }
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Download'));
        /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run')).value = 'ws1:r2';
        button(root, 'Download').click();
        await wait(() => (root.textContent || '').includes('ws1:r2: finished'));
        expect(root.textContent).toContain('ws1:r2: finished');
        expect(polls).toBe(3);
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 15; });
      let calls = 0;
      await withTab((u, o) => {
        if (u.endsWith('/status')) return jsonRes(STATUS);
        if (u.endsWith('/downloads') && o && o.method === 'POST') return jsonRes({ id: 'mf-3', run: 'ws1:r3', state: 'running', finished: false, step: 1, steps: ['configs'], elapsed_s: 1, log: [], log_total: 0, summary: {} });
        if (u.endsWith('/downloads')) return jsonRes({ jobs: [] });
        if (u.includes('/downloads/mf-3')) { calls++; return jsonRes({ error: { code: 'internal_error', message: 'backend down' } }, 500); }
        if (u.endsWith('/runs')) return jsonRes({ cache_dir: '', runs: [] });
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root) => {
        await wait(() => !!button(root, 'Download'));
        /** @type {HTMLInputElement} */ (root.querySelector('.mfb-run')).value = 'ws1:r3';
        button(root, 'Download').click();
        await wait(() => (root.textContent || '').includes('Lost contact'));
        expect(root.textContent).toContain('Lost contact with the backend (backend down)');
        expect(root.textContent).toContain('ws1:r3: downloading');          // still shown as running: only the backend can say it ended
        expect(button(root, 'Cancel').disabled).toBe(false);
        expect(calls).toBe(5);
      }, (ctx) => { ctx.tabState('mf_bridge').pollMs = 15; });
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
  });

  describe('optional tab probe', () => {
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
    it('a read-only row says where to set it', () => {
      const note = SL.applyNote({ readonly: true, env_var: 'GTWB_MF_COMMAND', repo: { file: 'config/mf.local.toml', path: 'command' }, apply: 'live' });
      expect(note).toContain('Read-only here');
      expect(note).toContain('GTWB_MF_COMMAND');
      expect(note).toContain('config/mf.local.toml');
      expect(SL.applyNote({ apply: 'live' })).toBe('');
    });
  });
}
