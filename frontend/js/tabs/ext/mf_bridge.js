// @ts-check
/**
 * Model Forensic tab (backend ext/mf_bridge.py, features/mf_bridge.md): download an Azure ML run's checkpoint and composed config with the user's
 * Model Forensic tool, then put the checkpoint into Run Control ("Use for recompute"). An optional add-on: the nav entry is hidden until the
 * backend reports Model Forensic as found (registry.js `probe`). Built with DOM nodes and text nodes only (no markup strings). Pure logic:
 * mf_bridge_logic.js; client: mf_bridge_api.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, toast } from '../../components/ui.js';
import { MfBridgeApi } from './mf_bridge_api.js';
import { PROFILES, applyToLauncher, chosenPath, ckptLabel, confirmNeeded, failureHint, jobView, lanView, logText, orphanView, planLines, retryTarget, runIdProblem, runRows, statusView } from './mf_bridge_logic.js';
import { setupCard } from './mf_bridge_setup.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const POLL_MS = 1500;
const POLL_RETRIES = 5;

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('mf_bridge');
  ts.runId = ts.runId ?? '';
  ts.profile = ts.profile || 'both';
  /** run -> checkpoint path chosen in "Downloaded runs" (kept while the tab state lives) @type {Record<string, string>} */
  ts.ckptChoice = ts.ckptChoice || {};
  const api = new MfBridgeApi(ctx.client.base || '');
  /** @type {any} */ let status = null;
  /** @type {any} */ let job = ts.job || null;
  /** @type {any} */ let runsDoc = null;
  /** @type {any} */ let failure = null;
  /** @type {string} */ let note = '';
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  /** @type {AbortController | null} */ let ctl = null;
  let disposed = false;
  let failures = 0;

  const body = h('div', { class: 'mfb-main' });
  root.append(h('div', { class: 'tab mfb-tab' }, h('div', { class: 'tab-body tab-scroll' }, body)));

  const stopTimer = () => { if (timer) { clearTimeout(timer); timer = null; } };

  const statusCard = () => {
    const v = statusView(status);
    const lan = lanView(status);
    const el = card('Model Forensic', [
      lan ? h('div', { class: 'mfb-error', role: 'alert', 'data-role': 'lan' }, lan) : null,
      confirmNeeded(status) && !lan ? h('div', { class: 'mfb-error', role: 'alert', 'data-role': 'confirm' }, `The program chosen in Setup has not been confirmed yet. It would run as you, from this full path: `, h('b', { class: 'mono' }, confirmNeeded(status)), ' ',
        h('button', { class: 'btn btn-sm btn-primary', onclick: async () => { try { await api.confirm(); note = ''; } catch (e) { note = e instanceof Error ? e.message : String(e); } await refreshStatus(); renderMain(); } }, 'Confirm and allow')) : null,
      h('div', { class: `mfb-status mfb-status-${v.kind}`, role: 'status' }, badge(v.usable ? 'ready' : 'not available', v.usable ? 'tp' : 'warn'), ' ', h('b', null, v.headline)),
      ...v.lines.map((l) => h('div', { class: 'hint' }, l)),
      orphanView(status) ? h('div', { class: 'mfb-error', role: 'alert' }, orphanView(status), ...(status && status.orphan ? [' ', h('button', { class: 'btn btn-sm', onclick: async () => { try { await api.killOrphan(); } catch (e) { note = e instanceof Error ? e.message : String(e); } start(); } }, 'Kill it')] : [])) : null,
      h('div', null, h('button', { class: 'btn btn-sm', onclick: () => { start(); } }, 'Check again')),
    ], { kind: 'measured', subtitle: 'optional add-on: runs "mf download" as a separate process' });
    el.dataset.role = 'status';
    return el;
  };

  const downloadCard = () => {
    const jv = jobView(job);
    const input = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-run', value: ts.runId, placeholder: 'run id, e.g. sleepy_bread_4kz9 or workspace:run_id', 'aria-label': 'run id', spellcheck: 'false', autocomplete: 'off' }));
    const sel = /** @type {HTMLSelectElement} */ (h('select', { class: 'input mfb-profile', 'aria-label': 'what to download' },
      PROFILES.map((p) => h('option', { value: p.value, title: p.title, selected: p.value === ts.profile }, p.label))));
    const problem = h('div', { class: 'hint mfb-problem', role: 'alert' });
    const go = h('button', { class: 'btn btn-sm btn-primary', disabled: jv.active || !!lanView(status) || !!confirmNeeded(status), title: 'Start mf download in the Model Forensic folder' }, 'Download');
    const doStart = async () => {
      ts.runId = input.value.trim();
      ts.profile = sel.value;
      const p = runIdProblem(ts.runId);
      problem.textContent = p;
      if (p) return;
      try {
        job = await api.start(ts.runId, ts.profile);
        ts.job = job;
        note = '';
        drawJob();
        follow();
      } catch (e) {
        problem.textContent = e instanceof Error ? e.message : String(e);
      }
    };
    go.addEventListener('click', doStart);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') doStart(); });
    input.addEventListener('input', () => { ts.runId = input.value; });
    const jobBox = h('div', { class: 'mfb-job' });
    const wrap = card('Download', [
      h('div', { class: 'mfb-form' }, input, sel, go),
      problem,
      h('div', { class: 'hint' }, 'Model Forensic prints no progress while it downloads: the line below shows the step and the elapsed time. A checkpoint can take many minutes.'),
      h('div', { class: 'mfb-actions' },
        h('button', { class: 'btn btn-sm', 'data-role': 'plan', disabled: jv.active || !!lanView(status) || !status.runnable || !!confirmNeeded(status), title: 'Runs "mf download --plan": lists the files and the size per profile, downloads nothing', onclick: () => { startPlan(input, sel, problem); } }, 'What will it fetch?'), ' ',
        h('button', { class: 'btn btn-sm', disabled: jv.active || !!lanView(status) || !status.runnable || !!confirmNeeded(status), title: 'Runs "mf doctor --live": checks the Azure sign-in and access; the output appears below', onclick: () => { startDoctor(); } }, 'Check Azure sign-in')),
      jobBox,
    ], { subtitle: 'checkpoint + composed configs of a run' });
    wrap.dataset.role = 'download';
    drawJobInto(jobBox);
    return wrap;
  };

  /** @param {HTMLElement} box */
  function drawJobInto(box) {
    clear(box);
    if (!job) return;
    const jv = jobView(job);
    const cancel = h('button', { class: 'btn btn-sm', disabled: !jv.active, onclick: async () => { try { job = await api.cancel(job.id); ts.job = job; drawJob(); } catch (e) { note = e instanceof Error ? e.message : String(e); drawJob(); } } }, 'Cancel');
    box.append(h('div', { class: `mfb-jobline mfb-job-${jv.kind}`, role: 'status' }, badge(jv.active ? 'running' : job.state, jv.kind), ' ', jv.text, ' ', cancel));
    if (jv.error) box.append(h('div', { class: 'mfb-error', role: 'alert' }, jv.error));
    const plan = planLines(job);
    if (plan.length) box.append(h('div', { class: 'mfb-plan', 'data-role': 'plan-result', role: 'status' }, h('b', null, 'It would fetch:'), ...plan.map((l) => h('div', { class: 'mono' }, l))));
    const rt = retryTarget(job);
    if (rt) {
      box.append(h('div', { class: 'hint', role: 'status' }, 'Some files did not arrive. Model Forensic skips what is already cached, so running it again fetches only those. ',
        h('button', { class: 'btn btn-sm btn-primary', 'data-role': 'retry', onclick: async () => {
          try { job = await api.start(rt.run, rt.profile); ts.job = job; note = ''; drawJob(); follow(); } catch (e) { note = e instanceof Error ? e.message : String(e); drawJob(); }
        } }, 'Retry failed files')));
    }
    const fh = failureHint(job);
    if (fh.kind) {
      /** @type {Record<string, [string, () => void] | undefined>} */
      const fixes = {
        cache: [`Use ${fh.path} as download folder`, async () => { try { await api.save({ cache_dir: fh.path }); note = `Download folder set to ${fh.path}. Press Download again (it resumes).`; await refreshStatus(); } catch (e) { note = e instanceof Error ? e.message : String(e); } drawJob(); }],
        files: ['Open Setup', () => { ts.setupOpen = true; render(); }],
        start: ['Open Setup', () => { ts.setupOpen = true; render(); }],
        env: ['Choose environment', () => { ts.setupOpen = true; renderMain(); const s = body.querySelector('[data-role="setup"]'); if (s && s.scrollIntoView) s.scrollIntoView({ block: 'start' }); }],
        auth: ['Check Azure sign-in', () => { startDoctor(); }],
        timeout: ['Open Settings', () => { ctx.navigate('settings'); }],
      };
      const fx = fixes[fh.kind];
      box.append(h('div', { class: 'hint', role: 'status' }, fh.text, ' ', fx ? h('button', { class: 'btn btn-sm', onclick: fx[1] }, fx[0]) : null));
      if (fh.tail) box.append(h('pre', { class: 'mfb-log mono', 'data-role': 'fail-tail', tabindex: '0', 'aria-label': 'last lines of the output' }, fh.tail));
    }
    if (note) box.append(h('div', { class: 'hint' }, note));
    box.append(h('pre', { class: 'mfb-log mono', tabindex: '0', 'aria-label': 'Model Forensic output' }, logText(job) || '(no output yet)'));
  }

  function drawJob() {
    const box = body.querySelector('.mfb-job');
    if (box) drawJobInto(/** @type {HTMLElement} */ (box));
    const go = /** @type {HTMLButtonElement | null} */ (body.querySelector('[data-role="download"] .btn-primary'));
    if (go) go.disabled = jobView(job).active;
  }

  /** @param {HTMLInputElement} input @param {HTMLSelectElement} sel @param {HTMLElement} problem */
  async function startPlan(input, sel, problem) {
    ts.runId = input.value.trim();
    ts.profile = sel.value;
    const p = runIdProblem(ts.runId);
    problem.textContent = p;
    if (p) return;
    try {
      job = await api.plan(ts.runId, ts.profile);
      ts.job = job;
      note = 'mf download --plan started: nothing is downloaded.';
      drawJob();
      follow();
    } catch (e) {
      problem.textContent = e instanceof Error ? e.message : String(e);
    }
  }

  async function startDoctor() {
    try {
      job = await api.doctor(true);
      ts.job = job;
      note = 'mf doctor --live started: its output is in the log below.';
      drawJob();
      follow();
    } catch (e) {
      note = e instanceof Error ? e.message : String(e);
      drawJob();
    }
  }

  /** The status again, without the loading state; the whole tab is drawn again only when availability changed. */
  async function refreshStatus() {
    const before = status ? `${status.available}|${status.runnable}|${status.path}|${status.cache_dir}` : '';
    try { status = await api.status(); } catch { return; }
    if (disposed) return;
    if (setupOpts) setupOpts.status = status;
    const old = body.querySelector('[data-role="status"]');
    if (old) old.replaceWith(statusCard());
    const after = `${status.available}|${status.runnable}|${status.path}|${status.cache_dir}`;
    if (before !== after) { renderMain(); loadRuns(); }
  }

  /** @param {any} r a runRows() row */
  async function useForRecompute(r) {
    note = '';
    try {
      const res = await api.resolve(r.run);
      const done = applyToLauncher(ctx.tabState('launcher'), res, chosenPath(ts.ckptChoice, r.run));
      if (!done.ok) { note = done.message; drawRuns(); return; }
      toast(done.message);
      ctx.navigate('launcher');
    } catch (e) {
      note = `${r.run}: ${e instanceof Error ? e.message : String(e)}`;
      drawRuns();
    }
  }

  /** @param {string} text */
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); toast('Path copied'); } catch { toast('Copy is not available here: select the path text instead', 'warn'); }
  }

  const runsCard = () => {
    const rows = runRows(runsDoc, ts.ckptChoice);
    const box = h('div', { class: 'mfb-runs' });
    if (!rows.length) box.append(empty('Nothing downloaded yet.', runsDoc && runsDoc.cache_dir ? `Looking in ${runsDoc.cache_dir}` : undefined));
    for (const r of rows) {
      box.append(h('div', { class: 'mfb-run-row' },
        h('div', { class: 'mfb-run-head' }, h('b', { class: 'mono' }, r.run), h('span', { class: 'hint' }, ` ${r.updated}`)),
        r.stages.length ? h('div', { class: 'hint' }, `stage folders: ${r.stages.map((/** @type {any} */ s) => `${s.stage} = ${s.folder}`).join(', ')}`) : null,
        r.checkpoints.length > 1 ? h('div', { class: 'mfb-pick' }, h('label', { class: 'fb-label' }, `checkpoint (${r.total} downloaded) `,
          h('select', { class: 'input mfb-ckpt', 'aria-label': `checkpoint of ${r.run}`, onchange: (/** @type {Event} */ e) => { ts.ckptChoice[r.run] = /** @type {HTMLSelectElement} */ (e.target).value; drawRuns(); } },
            ...r.checkpoints.map((/** @type {any} */ c) => h('option', { value: c.path, selected: c.path === r.selected }, ckptLabel(c))))),
          r.total > r.checkpoints.length ? h('span', { class: 'hint' }, ` (the first ${r.checkpoints.length} are listed)`) : null) : null,
        h('div', null, h('span', { class: 'fb-label' }, 'checkpoint '), h('span', { class: 'mono mfb-path', 'data-role': 'ckpt-path' }, r.checkpointPath || r.checkpoint),
          r.checkpointPath ? h('span', { class: 'hint' }, ` (${r.checkpoint})`) : null),
        ...r.configs.map((/** @type {any} */ c) => h('div', null, h('span', { class: 'fb-label' }, `config ${c.name} `), h('span', { class: 'mono mfb-path' }, c.path),
          ' ', h('button', { class: 'btn btn-ghost btn-sm', onclick: () => { copy(c.path); } }, 'Copy path'))),
        !r.configs.length ? h('div', { class: 'hint' }, 'no composed config downloaded (choose "Checkpoint and composed configs")') : null,
        h('div', { class: 'mfb-actions' },
          h('button', { class: 'btn btn-sm btn-primary', disabled: !r.canUse, title: 'Put this checkpoint into Run Control ("Evaluate a checkpoint") and open it', onclick: () => { useForRecompute(r); } }, 'Use for recompute'),
          ' ', h('button', { class: 'btn btn-sm', disabled: !r.canUse, onclick: () => { copy(r.checkpointPath); } }, 'Copy checkpoint path'))));
    }
    return card('Downloaded runs', [box, runsDoc && runsDoc.truncated ? h('div', { class: 'hint', role: 'status', 'data-role': 'truncated' }, 'List truncated (time or size limit): not every run or checkpoint is shown. "Use for recompute" without a choice uses the run\'s default.') : null, note ? h('div', { class: 'hint', role: 'alert' }, note) : null],
      { subtitle: 'from the Model Forensic download folder', actions: [h('button', { class: 'btn btn-ghost btn-sm', onclick: () => { loadRuns(); } }, 'Refresh')] });
  };

  function drawRuns() {
    const old = body.querySelector('[data-role="runs"]');
    const fresh = runsCard();
    fresh.dataset.role = 'runs';
    if (old) old.replaceWith(fresh); else body.append(fresh);
  }

  /** @type {any} */ let setupOpts = null;

  function setupSection() {
    setupOpts = { api, status, ts, onChanged: () => refreshStatus(), onDoctor: () => { startDoctor(); } };
    const sc = setupCard(setupOpts);
    return sc.el;
  }

  function render() {
    clear(body);
    if (failure) { body.append(errorBox(failure, () => { start(); })); return; }
    if (!status) { body.append(loading('Looking for Model Forensic')); return; }
    body.append(statusCard());
    renderMain();
  }

  /** Everything below the status card. */
  function renderMain() {
    for (const el of Array.from(body.children)) if (/** @type {HTMLElement} */ (el).dataset.role !== 'status') el.remove();
    if (status.enabled === false) return;
    if (!status.available) { body.append(setupSection()); return; }
    body.append(downloadCard());
    const rc = runsCard();
    rc.dataset.role = 'runs';
    body.append(rc);
    if (ts.setupOpen) body.append(setupSection());
    else body.append(card('Setup', [h('div', { class: 'hint' }, 'Change the Model Forensic folder, program or download folder; test it; check the Azure sign-in.'),
      h('div', null, h('button', { class: 'btn btn-sm', onclick: () => { ts.setupOpen = true; renderMain(); } }, 'Open setup'))], { subtitle: 'folder, program, download folder' }));
  }

  async function loadRuns() {
    try {
      runsDoc = await api.runs(ctl ? ctl.signal : undefined);
    } catch (e) {
      if (isAbortError(e) || disposed) return;
      runsDoc = null;
      note = e instanceof Error ? e.message : String(e);
    }
    if (!disposed) drawRuns();
  }

  /** Poll the job until it ends, then refresh the list. A failed poll is retried; the job is never marked finished here (only the backend says so). */
  function follow() {
    stopTimer();
    if (!job || job.finished || disposed) return;
    timer = setTimeout(async () => {
      try {
        job = await api.job(job.id);
        ts.job = job;
        failures = 0;
        note = '';
      } catch (e) {
        if (disposed) return;
        failures++;
        const msg = e instanceof Error ? e.message : String(e);
        if (/** @type {any} */ (e).status === 404) note = 'The backend no longer knows this download (restarted?). Press "Check again".';
        else if (failures >= POLL_RETRIES) note = `Lost contact with the backend (${msg}). The download may still be running: press "Check again".`;
        else { follow(); return; }
        drawJob();
        return;
      }
      drawJob();
      if (job.finished) loadRuns(); else follow();
    }, ts.pollMs || POLL_MS);
  }

  async function start() {
    if (ctl) ctl.abort();
    ctl = new AbortController();
    failure = null;
    status = null;
    render();
    try {
      status = await api.status(ctl.signal);
    } catch (e) {
      if (isAbortError(e) || disposed) return;
      failure = e;
    }
    if (disposed) return;
    render();
    if (status && status.available) {
      loadRuns();
      try {                                              // a download started earlier (another tab visit, a reload) is followed again
        const all = await api.jobs();
        const live = all && Array.isArray(all.jobs) ? all.jobs.find((/** @type {any} */ j) => !j.finished) : null;
        if (live && !disposed) { job = await api.job(live.id); ts.job = job; drawJob(); follow(); }
        else if (job && !job.finished) { job = await api.job(job.id).catch(() => job); drawJob(); }
      } catch (e) {
        if (!isAbortError(e) && !disposed) note = e instanceof Error ? e.message : String(e);
      }
    }
  }

  start();
  return {
    unmount() {
      disposed = true;
      stopTimer();
      if (ctl) ctl.abort();
      clear(root);
    },
  };
}
