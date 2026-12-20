// @ts-check
/**
 * Model Forensic tab (backend ext/mf_bridge.py, features/mf_bridge.md): find an Azure ML run, fetch only what a recompute needs (last.ckpt and the
 * training composed_config.yaml) with the user's Model Forensic tool, then put the checkpoint into Run Control ("Use for recompute"). An optional
 * add-on: the nav entry is hidden until the backend reports Model Forensic as found (registry.js `probe`).
 *
 * Layout: a header (status, Azure sign-in, Setup) and one activity strip (the running or last job); below it a run list (downloaded runs and Model
 * Forensic's run index, one search box) next to the selected run (what is on this machine, how to get files). Nothing is downloaded until the owner
 * fetches the run's file list, chooses the checkpoint (last.ckpt preselected) and configs, then presses Download. Built with DOM nodes and text nodes only (no markup strings). Pure logic:
 * mf_bridge_logic.js; client: mf_bridge_api.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, toast } from '../../components/ui.js';
import { MfBridgeApi } from './mf_bridge_api.js';
import { MAX_FILE_PICKS, sizeOf, applyPathToLauncher, applyToLauncher, chosenPath, ckptLabel, confirmNeeded, defaultFileSelection, failureHint, fileGroups, fileLabel, jobView, lanView, logText, orphanView, otherFolderHint, pickedSummary, retryTarget, runIdProblem, runKey, runList, runRows, sameRun, singleFileBlocked, statusView, wantedCkpt, ckptToExport } from './mf_bridge_logic.js';
import { setupCard } from './mf_bridge_setup.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const POLL_MS = 1500;
const POLL_RETRIES = 5;

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('mf_bridge');
  ts.query = ts.query ?? '';
  ts.sel = ts.sel ?? '';
  /** run -> checkpoint path chosen on this machine (kept while the tab state lives) @type {Record<string, string>} */
  ts.ckptChoice = ts.ckptChoice || {};
  /** "<run>|<checkpoint path>" -> the exported link / copy in the checkpoint folder @type {Record<string, string>} */
  ts.exported = ts.exported || {};
  ts.placeAfter = ts.placeAfter ?? true;
  const api = new MfBridgeApi(ctx.client.base || '');
  /** @type {any} */ let status = null;
  /** @type {any} */ let job = ts.job || null;
  /** The remote files of the selected run and what is ticked. @type {{run: string, files: any[], sel: Set<string>, note: string, filter: string, total: number, truncated: boolean, allOpen?: boolean, jobId?: string} | null} */
  let picker = null;
  /** After the running download: place this checkpoint (name, stage) in the checkpoint folder. @type {{name: string, stage: string} | null} */
  let exportAfter = null;
  /** 'choose' while the list job of "Fetch file list" runs: its end shows the files. @type {'' | 'choose'} */
  let afterList = '';
  /** @type {any} */ let runsDoc = null;
  /** @type {any} */ let searchDoc = ts.searchDoc || null;
  let searching = false;
  /** @type {string} */ let searchError = '';
  /** @type {any} */ let failure = null;
  /** @type {string} */ let note = '';
  /** @type {string} */ let problem = '';
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  /** @type {AbortController | null} */ let ctl = null;
  let disposed = false;
  let failures = 0;

  const body = h('div', { class: 'mfb-main' });
  root.append(h('div', { class: 'tab mfb-tab' }, h('div', { class: 'tab-body tab-scroll' }, body)));

  const stopTimer = () => { if (timer) { clearTimeout(timer); timer = null; } };
  const blockedReason = () => lanView(status) || (confirmNeeded(status) ? 'Confirm the program first (above).' : '') || (status && !status.runnable ? String(status.reason || 'Model Forensic cannot be started') : '');
  const busy = () => jobView(job).active;
  const err = (/** @type {any} */ e) => (e instanceof Error ? e.message : String(e));

  // ------------------------------------------------------------------ header: status, alerts, actions
  const headerEl = () => {
    const v = statusView(status);
    const lan = lanView(status);
    const el = h('section', { class: 'mfb-head', 'data-role': 'status' },
      h('div', { class: 'mfb-head-row' },
        h('div', { class: 'mfb-title' }, h('h2', null, 'Model Forensic'),
          h('span', { class: `mfb-pill mfb-pill-${v.usable ? 'ok' : 'warn'}`, role: 'status', title: v.lines.join('\n') }, h('span', { class: 'mfb-dot' }), v.usable ? 'ready' : 'not available')),
        h('div', { class: 'mfb-head-actions' },
          v.usable ? h('button', { class: 'btn btn-sm', disabled: busy() || !!blockedReason(), title: 'Runs "mf doctor --live": checks the Azure sign-in and access', onclick: () => { startDoctor(); } }, 'Check Azure sign-in') : null,
          status && status.available ? h('button', { class: `btn btn-sm${ts.setupOpen ? ' active' : ''}`, 'aria-expanded': String(!!ts.setupOpen), onclick: () => { ts.setupOpen = !ts.setupOpen; renderMain(); if (ts.setupOpen) scrollToSetup(); } }, ts.setupOpen ? 'Close setup' : 'Open setup') : null,
          h('button', { class: 'btn btn-ghost btn-sm', title: 'Look for Model Forensic again', onclick: () => { start(); } }, 'Check again'))),
      h('div', { class: 'mfb-head-sub hint' }, v.headline, status && status.available ? ` Downloads go to ${status.cache_dir}.` : ''),
      lan ? h('div', { class: 'mfb-alert', role: 'alert', 'data-role': 'lan' }, lan) : null,
      confirmNeeded(status) && !lan ? h('div', { class: 'mfb-alert', role: 'alert', 'data-role': 'confirm' }, 'The program chosen in Setup has not been confirmed yet. It would run as you, from this full path: ', h('b', { class: 'mono' }, confirmNeeded(status)), ' ',
        h('button', { class: 'btn btn-sm btn-primary', onclick: async () => { try { await api.confirm(); note = ''; } catch (e) { note = err(e); } await refreshStatus(); renderMain(); } }, 'Confirm and allow')) : null,
      orphanView(status) ? h('div', { class: 'mfb-alert', role: 'alert' }, orphanView(status), ...(status && status.orphan ? [' ', h('button', { class: 'btn btn-sm', onclick: async () => { try { await api.killOrphan(); } catch (e) { note = err(e); } start(); } }, 'Kill it')] : [])) : null,
      !status || !status.available ? h('div', { class: 'hint' }, ...v.lines.map((l) => h('div', null, l))) : null);
    return el;
  };

  // ------------------------------------------------------------------ activity strip: the running or last job
  function activityInto(/** @type {HTMLElement} */ box) {
    clear(box);
    if (!job) {
      box.hidden = !note;
      box.className = 'mfb-activity';
      if (note) box.append(h('div', { class: 'mfb-alert', role: 'alert', 'data-role': 'note' }, note));
      return;
    }
    box.hidden = false;
    const jv = jobView(job);
    box.className = `mfb-activity mfb-activity-${jv.active ? 'run' : jv.kind}`;
    const cancel = jv.active ? h('button', { class: 'btn btn-sm', onclick: async () => { try { job = await api.cancel(job.id); ts.job = job; drawJob(); } catch (e) { note = err(e); drawJob(); } } }, 'Cancel') : null;
    const dismiss = !jv.active ? h('button', { class: 'btn btn-ghost btn-sm', title: 'Hide this job', onclick: () => { job = null; ts.job = null; note = ''; drawJob(); } }, 'Dismiss') : null;
    box.append(h('div', { class: `mfb-jobline mfb-job-${jv.kind}`, role: 'status' }, jv.active ? h('span', { class: 'mfb-spin', 'aria-hidden': 'true' }) : badge(job.state, jv.kind), ' ', h('span', { class: 'mfb-jobtext' }, jv.text), h('span', { class: 'mfb-grow' }), cancel, dismiss));
    if (jv.active) box.append(h('div', { class: 'mfb-bar', 'aria-hidden': 'true' }, h('span')));
    if (jv.error) box.append(h('div', { class: 'mfb-error', role: 'alert' }, jv.error));
    const ex = job.steps && job.steps[0] === 'export' && job.result && job.result.export;
    if (ex && ex.state === 'clash' && ts.exportReq) {
      const rq = ts.exportReq;
      box.append(h('div', { class: 'mfb-alert', role: 'alert', 'data-role': 'clash' }, `A different file named ${ex.name} is already in the checkpoint folder (${ex.why}; ${sizeOf(ex.existing_size)} there, ${sizeOf(ex.size)} here). `,
        h('button', { class: 'btn btn-sm btn-primary', onclick: () => { startExport(rq.run, rq.path, 'replace'); } }, 'Replace'), ' ',
        h('button', { class: 'btn btn-sm', onclick: () => { startExport(rq.run, rq.path, 'keep'); } }, 'Keep both (suffix)'), ' ',
        h('button', { class: 'btn btn-ghost btn-sm', onclick: () => { ts.exportReq = null; job = null; ts.job = null; drawJob(); } }, 'Cancel')));
    }
    const rt = retryTarget(job);
    if (rt) {
      box.append(h('div', { class: 'hint', role: 'status' }, 'Some files did not arrive. Model Forensic skips what is already here, so running it again fetches only those. ',
        h('button', { class: 'btn btn-sm btn-primary', 'data-role': 'retry', onclick: async () => {
          try { job = rt.paths ? await api.downloadFiles(rt.run, rt.paths) : await api.start(rt.run, rt.profile); ts.job = job; note = ''; drawJob(); follow(); } catch (e) { note = err(e); drawJob(); }
        } }, 'Retry failed files')));
    }
    const fh = failureHint(job);
    if (fh.kind) {
      /** @type {Record<string, [string, () => void] | undefined>} */
      const fixes = {
        cache: [`Use ${fh.path} as download folder`, async () => { try { await api.save({ cache_dir: fh.path }); note = `Download folder set to ${fh.path}. Start the download again (it resumes).`; await refreshStatus(); } catch (e) { note = err(e); } drawJob(); }],
        files: ['Open setup', () => { ts.setupOpen = true; renderMain(); scrollToSetup(); }],
        start: ['Open setup', () => { ts.setupOpen = true; renderMain(); scrollToSetup(); }],
        env: ['Choose environment', () => { ts.setupOpen = true; renderMain(); scrollToSetup(); }],
        auth: ['Check Azure sign-in', () => { startDoctor(); }],
        timeout: ['Open Settings', () => { ctx.navigate('settings'); }],
      };
      const fx = fixes[fh.kind];
      box.append(h('div', { class: 'hint', role: 'status' }, fh.text, ' ', fx ? h('button', { class: 'btn btn-sm', onclick: fx[1] }, fx[0]) : null));
      if (fh.tail) box.append(h('pre', { class: 'mfb-log mono', 'data-role': 'fail-tail', tabindex: '0', 'aria-label': 'last lines of the output' }, fh.tail));
    }
    if (note) box.append(h('div', { class: 'hint', 'data-role': 'note' }, note));
    const log = h('details', { class: 'mfb-logbox', open: jv.active || job.state === 'failed' || (job.steps && job.steps[0] && String(job.steps[0]).startsWith('doctor')) ? true : null },
      h('summary', null, `Output (${job.log_total || 0} line(s))`), h('pre', { class: 'mfb-log mono', tabindex: '0', 'aria-label': 'Model Forensic output' }, logText(job) || '(no output yet)'));
    box.append(log);
  }

  function drawJob() {
    const box = /** @type {HTMLElement | null} */ (body.querySelector('[data-role="activity"]'));
    if (box) activityInto(box);
    drawDetail();
    const head = body.querySelector('[data-role="status"]');
    if (head && status) head.replaceWith(headerEl());
  }

  // ------------------------------------------------------------------ run list
  function listInto(/** @type {HTMLElement} */ pane) {
    clear(pane);
    const L = runList(runsDoc, searchDoc, ts.query);
    const input = /** @type {HTMLInputElement} */ (h('input', { class: 'input mfb-run', type: 'search', value: ts.query, placeholder: 'Search runs, or paste a run id', 'aria-label': 'search runs or paste a run id', spellcheck: 'false', autocomplete: 'off' }));
    const doSearch = () => { ts.query = input.value.trim(); search(); };
    input.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      ts.query = input.value.trim();
      const id = ts.query;
      if (id && !runIdProblem(id) && !runList(runsDoc, searchDoc, id).remote.length) select(runKey(id, runsDoc));
      search();
    });
    input.addEventListener('input', () => { ts.query = input.value; const at = input.selectionStart; drawList(); const again = /** @type {HTMLInputElement | null} */ (body.querySelector('.mfb-run')); if (again) { again.focus(); if (at !== null) again.setSelectionRange(at, at); } });
    const off = !!blockedReason();
    pane.append(h('div', { class: 'mfb-search' }, input,
      h('button', { class: 'btn btn-sm btn-primary', 'data-role': 'search', disabled: off || searching, title: 'Search Model Forensic\'s run index (mf search)', onclick: doSearch }, searching ? 'Searching…' : 'Search')));
    if (problem) pane.append(h('div', { class: 'hint mfb-problem', role: 'alert' }, problem));
    const item = (/** @type {any} */ r) => {
      const on = sameRun(ts.sel, r.key);
      return h('button', { class: `mfb-item${on ? ' on' : ''}`, type: 'button', 'aria-pressed': String(on), 'data-run': r.key, onclick: () => { select(r.key); } },
        h('div', { class: 'mfb-item-top' }, h('span', { class: 'mfb-item-title mono' }, r.title),
          r.status ? h('span', { class: `mfb-chip mfb-st-${r.status.toLowerCase()}` }, r.status.toLowerCase()) : null),
        h('div', { class: 'mfb-item-sub' }, [r.sub, r.created || r.updated, r.metric, r.user].filter(Boolean).join(' · ')),
        r.local ? h('div', { class: 'mfb-item-files' }, h('span', { class: `mfb-chip ${r.hasCkpt ? 'ok' : ''}` }, r.hasCkpt ? `✓ checkpoint${r.ckpts > 1 ? `s ${r.ckpts}` : ''}` : 'no checkpoint'),
          h('span', { class: `mfb-chip ${r.hasCfg ? 'ok' : ''}` }, r.hasCfg ? '✓ config' : 'no config')) : null);
    };
    const list = h('div', { class: 'mfb-list', role: 'list' });
    if (L.open) list.append(h('button', { class: `mfb-item mfb-item-open${sameRun(ts.sel, L.open) ? ' on' : ''}`, type: 'button', 'data-run': L.open, onclick: () => { select(runKey(L.open, runsDoc)); } },
      h('div', { class: 'mfb-item-top' }, h('span', { class: 'mfb-item-title mono' }, L.open)), h('div', { class: 'mfb-item-sub' }, 'Open this run id')));
    list.append(h('div', { class: 'mfb-group' }, `On this machine (${L.local.length})`, h('button', { class: 'btn btn-ghost btn-xs', title: 'Read the download folder again', onclick: () => { loadRuns(); } }, 'Refresh')));
    if (!L.local.length) {
      list.append(h('div', { class: 'mfb-none' }, runsDoc && runsDoc.runs && runsDoc.runs.length ? 'No downloaded run matches.' : 'Nothing downloaded yet.'));
      const other = otherFolderHint(status, runsDoc);
      if (other && !(runsDoc && runsDoc.runs && runsDoc.runs.length)) {
        list.append(h('div', { class: 'mfb-alert', role: 'alert', 'data-role': 'other-folder' }, `${other.text} `,
          h('button', { class: 'btn btn-sm btn-primary', onclick: async () => { try { await api.save({ cache_dir: other.clear ? '' : other.folder }); note = ''; await refreshStatus(); } catch (e) { note = err(e); } loadRuns(); } }, "Use MF's folder")));
      }
    }
    for (const r of L.local) list.append(item(r));
    if (runsDoc && runsDoc.truncated) list.append(h('div', { class: 'hint', role: 'status', 'data-role': 'truncated' }, 'List truncated (time or size limit): not every downloaded run or checkpoint is shown.'));
    list.append(h('div', { class: 'mfb-group' }, searchDoc ? `In Azure ML (${L.remote.length}${searchDoc.query ? ` for "${searchDoc.query}"` : ', newest'})` : 'In Azure ML',
      h('button', { class: 'btn btn-ghost btn-xs', 'data-role': 'sync', disabled: off || busy(), title: 'mf sync: fetch the newest runs from Azure ML into Model Forensic\'s index (can take a while)', onclick: () => { startSync(); } }, 'Update from Azure')));
    if (searchError) list.append(h('div', { class: 'mfb-alert', role: 'alert', 'data-role': 'search-error' }, searchError));
    else if (searching && !searchDoc) list.append(h('div', { class: 'mfb-none' }, 'Searching…'));
    else if (searchDoc && !L.remote.length) list.append(h('div', { class: 'mfb-none' }, searchDoc.query ? 'No run in the index matches. Paste the full run id, or press "Update from Azure".' : 'Model Forensic\'s run index is empty: press "Update from Azure".'));
    else if (!searchDoc) list.append(h('div', { class: 'mfb-none' }, 'Press Search to list the runs Model Forensic knows.'));
    for (const r of L.remote) list.append(item(r));
    pane.append(list);
  }

  function drawList() {
    const pane = /** @type {HTMLElement | null} */ (body.querySelector('[data-role="list"]'));
    if (pane) listInto(pane);
  }

  /** @param {string} key */
  function select(key) {
    if (!sameRun(ts.sel, key)) picker = null;
    ts.sel = key;
    problem = '';
    drawList();
    drawDetail();
  }

  async function search() {
    if (blockedReason() || searching) return;
    searching = true;
    searchError = '';
    drawList();
    try {
      searchDoc = await api.search(ts.query || '');
      ts.searchDoc = searchDoc;
    } catch (e) {
      if (disposed) return;
      searchError = `Run search: ${err(e)}`;
    }
    searching = false;
    if (!disposed) drawList();
  }

  // ------------------------------------------------------------------ selected run
  function detailInto(/** @type {HTMLElement} */ pane) {
    clear(pane);
    const key = ts.sel;
    if (!key) {
      pane.append(empty('Pick a run on the left, or paste a run id.', 'Then: 1 fetch its file list, 2 choose the checkpoint, 3 download.'));
      return;
    }
    const local = runRows(runsDoc, ts.ckptChoice).find((r) => sameRun(r.run, key)) || null;
    const remote = searchDoc && Array.isArray(searchDoc.runs) ? searchDoc.runs.find((/** @type {any} */ r) => sameRun(String(r.run), key)) : null;
    const runId = local ? local.run : remote ? String(remote.run) : key;
    pane.append(h('header', { class: 'mfb-detail-head' },
      h('div', { class: 'mfb-detail-title mono', 'data-role': 'run-title' }, runId),
      h('div', { class: 'mfb-detail-meta' },
        remote && remote.name && remote.name !== remote.run_id ? h('span', null, remote.name) : null,
        remote && remote.status ? h('span', { class: `mfb-chip mfb-st-${String(remote.status).toLowerCase()}` }, String(remote.status).toLowerCase()) : null,
        remote && remote.experiment ? h('span', null, remote.experiment) : null,
        remote && remote.user ? h('span', null, remote.user) : null,
        remote && remote.created_at ? h('span', null, String(remote.created_at).slice(0, 16).replace('T', ' ')) : null,
        remote && remote.metric ? h('span', { class: 'mono' }, `${remote.metric.name} ${Number(remote.metric.value).toFixed(4)}`) : null,
        local ? h('span', { class: 'mfb-chip ok' }, 'on this machine') : h('span', { class: 'mfb-chip' }, 'not downloaded'))));
    pane.append(getCard(runId));
    pane.append(localCard(local));
  }

  function drawDetail() {
    const pane = /** @type {HTMLElement | null} */ (body.querySelector('[data-role="detail"]'));
    if (pane) detailInto(pane);
  }

  /** "Get files" in three steps: 1 Fetch file list (asks Azure ML, downloads nothing), 2 choose the checkpoint and configs, 3 Download.
   * @param {string} run */
  function getCard(run) {
    const blocked = blockedReason();
    const oldMf = singleFileBlocked(status);
    const off = busy() || !!blocked || !!oldMf;
    const pk = picker && sameRun(picker.run, run) ? picker : null;
    const fetching = !!job && !job.finished && job.steps && job.steps[0] === 'list' && sameRun(String(job.run), run);
    const step = (/** @type {string} */ n, /** @type {boolean} */ on, /** @type {string} */ title, /** @type {any[]} */ ...kids) => h('div', { class: `mfb-step${on ? '' : ' mfb-step-off'}`, 'data-step': n },
      h('span', { class: 'mfb-step-n', 'aria-hidden': 'true' }, n), h('div', { class: 'mfb-step-body' }, h('div', { class: 'mfb-step-title' }, title), ...kids));
    const el = h('section', { class: 'mfb-panel', 'data-role': 'download' },
      h('h3', null, 'Get files'),
      blocked ? h('div', { class: 'hint', role: 'status' }, blocked) : null,
      oldMf ? h('div', { class: 'hint', role: 'status', 'data-role': 'old-mf' }, oldMf) : null,
      step('1', true, 'Fetch the file list',
        h('div', { class: 'mfb-get' },
          h('button', { class: `btn ${pk ? '' : 'btn-primary'}`, 'data-role': 'fetch', disabled: off, title: 'mf download RUN --list --json: asks Azure ML which files the run has. Nothing is downloaded.', onclick: () => { startList(run); } },
            fetching ? 'Fetching…' : pk ? 'Fetch again' : 'Fetch file list'),
          h('span', { class: 'hint' }, pk ? `${pk.total} file(s) found${pk.truncated ? ' (list truncated)' : ''}.` : 'Asks Azure ML which files the run has. Nothing is downloaded.'))),
      h('div', { 'data-role': 'files' }, ...(pk ? [] : [
        step('2', false, 'Choose the checkpoint', h('div', { class: 'hint' }, 'After fetching: last.ckpt is chosen; pick any epoch instead.')),
        step('3', false, 'Download', h('button', { class: 'btn', 'data-role': 'download-selected', disabled: true }, 'Download'))])));
    if (pk) filesInto(/** @type {HTMLElement} */ (el.querySelector('[data-role="files"]')), run);
    return el;
  }

  /** Steps 2 and 3 for a fetched list. @param {HTMLElement} box @param {string} run */
  function filesInto(box, run) {
    clear(box);
    if (!picker || !sameRun(picker.run, run)) return;
    const pk = picker;
    const groups = fileGroups(pk.files);
    const redraw = () => filesInto(box, run);
    const ckpts = groups.flatMap((g) => g.checkpoints);
    const configs = groups.flatMap((g) => g.configs);
    const chosenCk = ckpts.filter((f) => pk.sel.has(f.ref));
    const stageOf = (/** @type {any} */ f) => (f.stage ? `${f.stage} · ` : '');
    const tick = (/** @type {any} */ f, /** @type {string} */ label) => h('label', { class: 'mfb-file' },
      h('input', { type: 'checkbox', checked: pk.sel.has(f.ref), 'aria-label': String(f.path), onchange: (/** @type {Event} */ e) => { if (/** @type {HTMLInputElement} */ (e.target).checked) pk.sel.add(f.ref); else pk.sel.delete(f.ref); redraw(); } }),
      h('span', { class: 'mono' }, label));
    // step 2: one checkpoint from a list (every stage, last.ckpt first), the configs as boxes; everything else under "All files"
    const ckSelect = h('select', { class: 'input mfb-ckpt-pick', 'data-role': 'ckpt-pick', 'aria-label': 'checkpoint to download',
      onchange: (/** @type {Event} */ e) => { const v = /** @type {HTMLSelectElement} */ (e.target).value; for (const f of ckpts) pk.sel.delete(f.ref); if (v) pk.sel.add(v); redraw(); } },
    h('option', { value: '', selected: chosenCk.length === 0 }, 'no checkpoint'),
    chosenCk.length > 1 ? h('option', { value: '__many', selected: true, disabled: true }, `${chosenCk.length} checkpoints (see All files)`) : null,
    ...ckpts.map((f) => h('option', { value: f.ref, selected: chosenCk.length === 1 && chosenCk[0].ref === f.ref }, stageOf(f) + fileLabel(f))));
    const q = pk.filter.trim().toLowerCase();
    const filter = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'search', value: pk.filter, placeholder: 'filter by name (also lists logs and other files)', 'aria-label': 'filter the files', onchange: (/** @type {Event} */ e) => { pk.filter = /** @type {HTMLInputElement} */ (e.target).value; pk.allOpen = true; redraw(); } }));
    const parts = groups.map((g) => {
      const others = g.others.filter((/** @type {any} */ f) => q && String(f.path).toLowerCase().includes(q)).slice(0, 100);
      const ck = g.checkpoints.filter((/** @type {any} */ f) => !q || String(f.path).toLowerCase().includes(q));
      return h('div', { class: 'mfb-stage', 'data-stage': g.stage },
        h('div', { class: 'mfb-stage-head' }, h('b', null, g.stage ? `stage ${g.stage}` : 'run files'), g.others.length ? h('span', { class: 'hint' }, ` ${g.others.length} other file(s): type in the filter to list them`) : null),
        h('div', { class: 'mfb-files-grid' }, ...[...ck, ...g.configs, ...others].map((f) => tick(f, fileLabel(f)))));
    });
    const everything = [...ckpts, ...configs].map((/** @type {any} */ f) => String(f.ref));
    const n = pk.sel.size;
    const allPicked = everything.length > 0 && everything.every((r) => pk.sel.has(r)) && n === everything.length;
    const off = busy() || n === 0 || (n > MAX_FILE_PICKS && !allPicked) || !!blockedReason();
    const dir = status && status.checkpoint_dir ? String(status.checkpoint_dir) : '';
    const all = h('details', { class: 'mfb-allfiles', 'data-role': 'all-files', open: !!pk.allOpen, ontoggle: (/** @type {Event} */ e) => { pk.allOpen = /** @type {HTMLDetailsElement} */ (e.target).open; } },
      h('summary', null, 'All files: several checkpoints, logs, other files'),
      h('div', { class: 'mfb-presets' }, 'Select: ',
        h('button', { class: 'btn btn-ghost btn-xs', onclick: () => { const d = defaultFileSelection(pk.files); pk.sel = new Set(d.refs); pk.note = d.note; redraw(); } }, 'last.ckpt + config'),
        h('button', { class: 'btn btn-ghost btn-xs', 'data-role': 'select-all', onclick: () => { pk.sel = new Set(everything); pk.note = 'Every checkpoint and composed config of the run.'; pk.allOpen = true; redraw(); } }, 'All checkpoints + configs'),
        h('button', { class: 'btn btn-ghost btn-xs', onclick: () => { pk.sel.clear(); pk.allOpen = true; redraw(); } }, 'None')),
      filter, ...parts);
    const go = async () => {
      if (allPicked && n > MAX_FILE_PICKS) {
        exportAfter = null;
        try { job = await api.start(pk.run, 'both'); ts.job = job; note = ''; drawJob(); follow(); } catch (e) { note = err(e); drawJob(); }
        return;
      }
      exportAfter = status.checkpoint_dir && ts.placeAfter !== false ? wantedCkpt(pk.files, [...pk.sel]) : null;
      try { job = await api.downloadFiles(pk.run, [...pk.sel]); ts.job = job; note = ''; drawJob(); follow(); } catch (e) { note = err(e); drawJob(); }
    };
    box.append(
      h('div', { class: 'mfb-step', 'data-step': '2' }, h('span', { class: 'mfb-step-n', 'aria-hidden': 'true' }, '2'),
        h('div', { class: 'mfb-step-body mfb-picker', role: 'group', 'aria-label': 'choose files to download' },
          h('div', { class: 'mfb-step-title' }, 'Choose what to download'),
          h('label', { class: 'mfb-field' }, h('span', { class: 'mfb-label' }, `Checkpoint (${ckpts.length} in the run)`), ckSelect),
          configs.length ? h('div', { class: 'mfb-field' }, h('span', { class: 'mfb-label' }, 'Configs'),
            h('div', { class: 'mfb-files-grid', 'data-role': 'config-picks' }, ...configs.map((f) => tick(f, `${stageOf(f)}composed_config.yaml${f.cached ? ' - already downloaded' : ''}`)))) : null,
          h('div', { class: 'hint', 'data-role': 'preselect-note' }, pk.note),
          all,
          dir ? h('label', { class: 'mfb-check' }, h('input', { type: 'checkbox', 'data-role': 'place-after', checked: ts.placeAfter !== false, onchange: (/** @type {Event} */ e) => { ts.placeAfter = /** @type {HTMLInputElement} */ (e.target).checked; } }),
            ` then place the checkpoint in ${dir} (a link, no extra space)`) : null)),
      h('div', { class: 'mfb-step', 'data-step': '3' }, h('span', { class: 'mfb-step-n', 'aria-hidden': 'true' }, '3'),
        h('div', { class: 'mfb-step-body' },
          h('div', { class: 'mfb-step-title' }, 'Download'),
          h('div', { class: 'mfb-get' },
            h('button', { class: 'btn btn-primary', 'data-role': 'download-selected', disabled: off,
              title: allPicked && n > MAX_FILE_PICKS ? 'mf download RUN --profile checkpoint_only, then configs: every checkpoint and config of the run' : 'mf download RUN --path ... for exactly the chosen files', onclick: go }, 'Download'),
            h('span', { class: 'mfb-picked', 'data-role': 'picked' }, `${pickedSummary(pk.files, pk.sel)}${n > MAX_FILE_PICKS && !allPicked ? ` - at most ${MAX_FILE_PICKS} files at once (or choose "All checkpoints + configs")` : ''}`)))));
  }

  /** "On this machine": the downloaded checkpoints and configs of the run, and what to do with them. @param {any} r a runRows() row or null */
  function localCard(r) {
    const el = h('section', { class: 'mfb-panel', 'data-role': 'local' }, h('h3', null, 'On this machine'));
    if (!r) {
      el.append(h('div', { class: 'mfb-none' }, 'Nothing of this run is downloaded yet.'));
      return el;
    }
    const exported = exportedOf(r);
    /** @param {...(Node | null)} kids */
    const add = (...kids) => { for (const k of kids) if (k) el.append(k); };
    add(
      r.stages.length ? h('div', { class: 'hint' }, `stage folders: ${r.stages.map((/** @type {any} */ s) => `${s.stage} = ${s.folder}`).join(', ')}`) : null,
      r.checkpoints.length > 1 ? h('label', { class: 'mfb-field' }, h('span', { class: 'mfb-label' }, `Checkpoint (${r.total} here)`),
        h('select', { class: 'input mfb-ckpt', 'aria-label': `checkpoint of ${r.run}`, onchange: (/** @type {Event} */ e) => { ts.ckptChoice[r.run] = /** @type {HTMLSelectElement} */ (e.target).value; drawDetail(); } },
          ...r.checkpoints.map((/** @type {any} */ c) => h('option', { value: c.path, selected: c.path === r.selected }, ckptLabel(c))))) : null,
      h('div', { class: 'mfb-filerow' }, h('span', { class: 'mfb-label' }, 'checkpoint'), h('span', { class: 'mono mfb-path', 'data-role': 'ckpt-path' }, r.checkpointShown || r.checkpoint),
        r.checkpointPath ? h('span', { class: 'hint' }, ` ${r.checkpoint}`) : null,
        r.canUse ? h('button', { class: 'btn btn-ghost btn-xs', onclick: () => { copy(r.checkpointShown); } }, 'Copy') : null),
      ...r.configs.map((/** @type {any} */ c) => h('div', { class: 'mfb-filerow' }, h('span', { class: 'mfb-label' }, `config ${c.name}`), h('span', { class: 'mono mfb-path' }, c.path),
        h('button', { class: 'btn btn-ghost btn-xs', onclick: () => { copy(c.path); } }, 'Copy'))),
      !r.configs.length ? h('div', { class: 'hint' }, 'No composed config here yet (Get files preselects the training one).') : null,
      exported ? h('div', { class: 'mfb-filerow', 'data-role': 'exported' }, h('span', { class: 'mfb-label' }, 'in checkpoint folder'), h('span', { class: 'mono mfb-path' }, exported),
        h('button', { class: 'btn btn-ghost btn-xs', onclick: () => { copy(exported); } }, 'Copy'),
        h('button', { class: 'btn btn-sm', 'data-role': 'use-exported', title: 'Put this path into Run Control ("Evaluate a checkpoint") and open it', onclick: () => { useExported(r); } }, 'Use this path for recompute')) : null,
      h('div', { class: 'mfb-get' },
        h('button', { class: 'btn btn-primary', disabled: !r.canUse, title: 'Put this checkpoint into Run Control ("Evaluate a checkpoint") and open it', onclick: () => { useForRecompute(r); } }, 'Use for recompute'),
        status.checkpoint_dir ? h('button', { class: 'btn', 'data-role': 'export', disabled: !r.canUse || busy() || !!lanView(status), title: `Place the selected checkpoint in ${status.checkpoint_dir} as <run name>_<file> (a link to Model Forensic's copy)`, onclick: () => { startExport(r.run, r.checkpointPath, 'ask'); } }, 'Place in checkpoint folder') : null));
    return el;
  }

  // ------------------------------------------------------------------ jobs
  /** "Fetch file list": list the run's files first; nothing is downloaded until the owner presses Download in the list. @param {string} run */
  async function startList(run) {
    problem = runIdProblem(run);
    if (problem) { drawList(); return; }
    picker = null;                                     // the old list goes at once: what is shown is always the list being fetched
    drawDetail();
    try {
      job = await api.list(run);
      ts.job = job;
      afterList = 'choose';
      note = '';
      drawDetail();
      drawJob();
      follow();
    } catch (e) {
      problem = err(e);
      drawList();
    }
  }

  /** The list job ended: show the files with the recompute pair preselected (nothing is downloaded here). */
  async function listDone() {
    const how = afterList;
    afterList = '';
    if (!job || job.steps[0] !== 'list' || job.state !== 'done') return;
    if (picker && picker.jobId === job.id) return;                          // this list is shown already: keep what was chosen
    try {
      const doc = await api.files(job.run);
      const def = defaultFileSelection(doc.files);
      picker = { jobId: job.id, run: job.run, files: doc.files, sel: new Set(def.refs), note: def.note, filter: '', total: Number(doc.total) || doc.files.length, truncated: !!doc.truncated };
      if (how !== 'choose') return;
      drawDetail();
    } catch (e) {
      note = err(e);
      drawJob();
    }
  }

  async function startSync() {
    try {
      job = await api.sync();
      ts.job = job;
      note = 'mf sync started: Model Forensic fetches the newest runs from Azure ML into its index.';
      drawJob();
      follow();
    } catch (e) {
      searchError = err(e);
      drawList();
    }
  }

  async function startDoctor() {
    try {
      job = await api.doctor(true);
      ts.job = job;
      note = 'mf doctor --live started: its output is below.';
      drawJob();
      follow();
    } catch (e) {
      note = err(e);
      drawJob();
    }
  }

  /** The status again, without the loading state; the whole tab is drawn again only when availability changed. */
  async function refreshStatus() {
    const before = status ? `${status.available}|${status.runnable}|${status.path}|${status.cache_dir}|${status.checkpoint_dir}` : '';
    try { status = await api.status(); } catch { return; }
    if (disposed) return;
    if (setupOpts) setupOpts.status = status;
    const after = `${status.available}|${status.runnable}|${status.path}|${status.cache_dir}|${status.checkpoint_dir}`;
    if (before !== after) { render(); loadRuns(); } else { const old = body.querySelector('[data-role="status"]'); if (old) old.replaceWith(headerEl()); }
  }

  /** @param {any} r a runRows() row */
  async function useForRecompute(r) {
    note = '';
    try {
      const res = await api.resolve(r.run);
      const done = applyToLauncher(ctx.tabState('launcher'), res, chosenPath(ts.ckptChoice, r.run));
      if (!done.ok) { note = done.message; drawJob(); return; }
      toast(done.message);
      ctx.navigate('launcher');
    } catch (e) {
      note = `${r.run}: ${err(e)}`;
      drawJob();
    }
  }

  /** @param {any} r a runRows() row @returns {string} the exported link / copy of its selected checkpoint, or '' */
  const exportedOf = (r) => ts.exported[`${r.run}|${r.checkpointPath}`] || '';

  /** @param {any} r */
  async function useExported(r) {
    try {
      const res = await api.resolve(r.run);
      const done = applyPathToLauncher(ctx.tabState('launcher'), exportedOf(r), res);
      if (!done.ok) { note = done.message; drawJob(); return; }
      toast(done.message);
      ctx.navigate('launcher');
    } catch (e) {
      note = `${r.run}: ${err(e)}`;
      drawJob();
    }
  }

  /** Place a downloaded checkpoint in the checkpoint folder. @param {string} run @param {string} path @param {'ask' | 'replace' | 'keep'} how */
  async function startExport(run, path, how) {
    try {
      job = await api.exportCkpt(run, path, how);
      ts.job = job;
      ts.exportReq = { run, path };
      note = '';
      drawJob();
      if (job.finished) { await jobEnded(); } else follow();
    } catch (e) {
      note = err(e);
      drawJob();
    }
  }

  /** A job ended that is not a list: a download goes on to the export, an export is remembered, a finished index update runs the search again. */
  async function jobEnded() {
    if (!job) return;
    const kind = job.steps[0];
    if (kind === 'sync') { if (job.state === 'done') { note = ''; search(); } return; }
    if (kind === 'paths' && exportAfter) {
      const want = exportAfter;
      exportAfter = null;
      if (job.state !== 'done') return;
      const target = ckptToExport(job.result, want);
      if (!target) { note = 'The download has no checkpoint to place in the checkpoint folder.'; drawJob(); return; }
      await startExport(job.run, target, 'ask');
    } else if (kind === 'export' && job.state === 'done' && job.result && job.result.export && ts.exportReq) {
      const ex = job.result.export;
      if (ex.state === 'placed' || ex.state === 'same') {
        ts.exported[`${ts.exportReq.run}|${ts.exportReq.path}`] = ex.target;
        note = ex.state === 'same' ? `${ex.name} is already in the checkpoint folder: ${ex.target}` : `Placed ${ex.target} (${ex.how === 'link' ? 'a link to Model Forensic\'s copy: no extra disk space' : 'a copy'}).`;
        drawJob();
      }
    }
  }

  /** @param {string} text */
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); toast('Path copied'); } catch { toast('Copy is not available here: select the path text instead', 'warn'); }
  }

  /** @type {any} */ let setupOpts = null;

  function setupSection() {
    setupOpts = { api, status, ts, onChanged: () => refreshStatus(), onDoctor: () => { startDoctor(); } };
    const sc = setupCard(setupOpts);
    return sc.el;
  }

  function scrollToSetup() {
    const s = body.querySelector('[data-role="setup"]');
    if (s && /** @type {any} */ (s).scrollIntoView) /** @type {any} */ (s).scrollIntoView({ block: 'start' });
  }

  function render() {
    clear(body);
    if (failure) { body.append(errorBox(failure, () => { start(); })); return; }
    if (!status) { body.append(loading('Looking for Model Forensic')); return; }
    body.append(headerEl());
    renderMain();
  }

  /** Everything below the header. */
  function renderMain() {
    for (const el of Array.from(body.children)) if (/** @type {HTMLElement} */ (el).dataset.role !== 'status') el.remove();
    const head = body.querySelector('[data-role="status"]');
    if (head) head.replaceWith(headerEl());
    if (status.enabled === false) return;
    if (!status.available) { body.append(setupSection()); return; }
    const activity = h('div', { class: 'mfb-activity', 'data-role': 'activity', 'aria-live': 'polite' });
    activityInto(activity);
    body.append(activity);
    const listPane = h('aside', { class: 'mfb-listpane', 'data-role': 'list', 'aria-label': 'runs' });
    const detailPane = h('div', { class: 'mfb-detail', 'data-role': 'detail' });
    body.append(h('div', { class: 'mfb-grid' }, listPane, detailPane));
    listInto(listPane);
    detailInto(detailPane);
    if (ts.setupOpen) body.append(setupSection());
  }

  async function loadRuns() {
    try {
      runsDoc = await api.runs(ctl ? ctl.signal : undefined);
    } catch (e) {
      if (isAbortError(e) || disposed) return;
      runsDoc = null;
      note = err(e);
    }
    if (disposed) return;
    if (!ts.sel && runsDoc && Array.isArray(runsDoc.runs) && runsDoc.runs.length) ts.sel = String(runsDoc.runs[0].run);
    drawList();
    drawDetail();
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
      } catch (e) {
        if (disposed) return;
        failures++;
        const msg = err(e);
        if (/** @type {any} */ (e).status === 404) note = 'The backend no longer knows this job (restarted?). Press "Check again".';
        else if (failures >= POLL_RETRIES) note = `Lost contact with the backend (${msg}). The download may still be running: press "Check again".`;
        else { follow(); return; }
        drawJob();
        return;
      }
      if (job.finished) {
        await loadRuns();
        if (afterList) await listDone(); else await jobEnded();
        drawJob();
      } else { drawJob(); follow(); }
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
      if (!searchDoc && !blockedReason()) search();
      try {                                              // a job started earlier (another tab visit, a reload) is followed again
        const all = await api.jobs();
        const live = all && Array.isArray(all.jobs) ? all.jobs.find((/** @type {any} */ j) => !j.finished) : null;
        if (live && !disposed) { job = await api.job(live.id); ts.job = job; drawJob(); follow(); }
        else if (job && !job.finished) { job = await api.job(job.id).catch(() => job); ts.job = job; drawJob(); if (job.finished) loadRuns(); else follow(); }
      } catch (e) {
        if (!isAbortError(e) && !disposed) { note = err(e); drawJob(); }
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
