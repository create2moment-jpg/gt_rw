// @ts-check
/**
 * Model Forensic tab (backend ext/mf_bridge.py, features/mf_bridge.md): find an Azure ML run, fetch only what a recompute needs (last.ckpt and the
 * training composed_config.yaml) with the user's Model Forensic tool, then put the checkpoint into Run Control ("Use for recompute"). An optional
 * add-on: the nav entry is hidden until the backend reports it as switched on (registry.js `probe`).
 *
 * Layout (worklog/mf_page_design.md): a title row with the state of the tool, at most one notice (what is in the way and the button that fixes it),
 * one activity line (the running or last job), then one of two views: Runs (the run list next to the selected run: what is on this machine, and how
 * to get files) or Setup (mf_bridge_setup.js). Nothing is downloaded until the owner fetches the run's file list and presses Download. Paths are
 * shown short, in full on hover and with Copy. Built with DOM nodes and text nodes only (no markup strings). Pure logic: mf_bridge_logic.js;
 * building blocks: mf_bridge_parts.js; client: mf_bridge_api.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { empty, errorBox, loading, badge, toast } from '../../components/ui.js';
import { attachFullText } from '../../components/fullText.js';
import { MfBridgeApi } from './mf_bridge_api.js';
import { LauncherApi } from './launcher_api.js';
import { NIGHT_COMMAND } from './overnight_logic.js';
import { LAUNCHER_COMMAND, MAX_FILE_PICKS, checkpointTargets, sizeOf, applyPathToLauncher, applyToLauncher, blockedText, chosenPath, ckptLabel, confirmNeeded, defaultFileSelection, failureHint, fileGroups, fileLabel, jobView, lanParts, logText, noticeKind, orphanView, otherFolderHint, pathRoots, pickedSummary, retryTarget, mainConfigs, configLabel, runIdProblem, runKey, runList, runRows, sameRun, singleFileBlocked, stateView, wantedCkpt, ckptToExport, exitCodeOf } from './mf_bridge_logic.js';
import { fold, notice, panel, pathEl, row } from './mf_bridge_parts.js';
import { setupView } from './mf_bridge_setup.js';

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
  /** The commands of Run Control a checkpoint can go to; none = Run Control did not answer. @type {import('./mf_bridge_logic.js').Target[]} */
  let targets = [];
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
  const noFullText = attachFullText(root);            // shortened paths in full, on hover and on keyboard focus

  const stopTimer = () => { if (timer) { clearTimeout(timer); timer = null; } };
  /** '' when a program may be started, else the short "Not available until …" line. */
  const blockedReason = () => blockedText(status);
  const busy = () => jobView(job).active;
  const err = (/** @type {any} */ e) => (e instanceof Error ? e.message : String(e));
  const roots = () => pathRoots(status);
  /** Is the Setup view shown? Without a Model Forensic folder there is nothing else to show. */
  const inSetup = () => !!status && status.enabled !== false && (!status.available || !!ts.setupOpen);
  const openSetup = () => { ts.setupOpen = true; renderMain(); };

  // ------------------------------------------------------------------ title row and the one notice
  /** @param {string} label @param {() => void} fn @param {Record<string, any>} [x] */
  const btn = (label, fn, x = {}) => h('button', { type: 'button', ...x, class: `btn btn-sm ${x.class || ''}`, onclick: fn }, label);

  function noticeEl() {
    const kind = noticeKind(status, inSetup());
    if (kind === 'lan') {
      const lan = /** @type {{text: string, fix: string}} */ (lanParts(status));
      return notice('warn', 'lan', h('span', null, lan.text), fold('How to allow it', {}, h('div', { class: 'mfb-quiet' }, lan.fix)));
    }
    if (kind === 'confirm') {
      return notice('warn', 'confirm', h('span', null, 'The program has to be allowed once. It would run as you, from this full path:'), h('div', { class: 'mono mfb-fullpath' }, confirmNeeded(status)),
        h('div', { class: 'mfb-actions' }, btn('Confirm and allow', async () => { try { await api.confirm(); note = ''; } catch (e) { note = err(e); } await refreshStatus(); renderMain(); }, { class: 'btn-primary' })));
    }
    if (kind === 'state') {
      const v = stateView(status);
      return notice(v.kind === 'err' ? 'err' : 'warn', 'state-problem', h('span', null, v.text),
        v.fix === 'setup' ? btn('Open setup', openSetup, { class: 'btn-primary' }) : v.fix === 'settings' ? btn('Open Settings', () => { ctx.navigate('settings'); }) : null);
    }
    if (kind === 'orphan') {
      return notice('warn', 'orphan', h('span', null, orphanView(status)),
        status.orphan ? btn('Kill it', async () => { try { await api.killOrphan(); } catch (e) { note = err(e); } start(); }) : null);
    }
    return null;
  }

  const headerEl = () => {
    const v = stateView(status);
    const lan = lanParts(status);
    const setup = inSetup();
    return h('section', { class: 'mfb-head', 'data-role': 'status' },
      h('div', { class: 'mfb-head-row' },
        h('div', { class: 'mfb-title' }, h('h2', null, 'Model Forensic'),
          h('span', { class: `mfb-pill mfb-pill-${lan ? 'warn' : v.kind}`, role: 'status', 'data-role': 'state', 'data-state': v.state }, h('span', { class: 'mfb-dot', 'aria-hidden': 'true' }), lan ? 'view only' : v.label),
          status && status.version ? h('span', { class: 'mfb-quiet' }, `version ${status.version}`) : null),
        h('div', { class: 'mfb-head-actions' },
          status && status.available ? btn('Check Azure sign-in', () => { startDoctor(); }, { disabled: busy() || !!blockedReason(), title: blockedReason() || 'Runs "mf doctor --live": checks the Azure sign-in and access' }) : null,
          status && status.available ? btn(setup ? 'Done' : 'Setup', () => { ts.setupOpen = !ts.setupOpen; renderMain(); }, { class: setup ? 'btn-primary' : '', 'data-role': 'setup-toggle', 'aria-pressed': String(setup), title: setup ? 'Back to the runs' : 'Folder, Python environment, download and checkpoint folders' }) : null,
          btn('Refresh', () => { start(); }, { class: 'btn-ghost', title: 'Look for Model Forensic again' }))),
      noticeEl());
  };

  // ------------------------------------------------------------------ activity: the running or last job
  function activityInto(/** @type {HTMLElement} */ box) {
    clear(box);
    const quiet = !!job && job.finished && job.state === 'done' && job.steps && job.steps[0] === 'list';       // a fetched file list is its own result
    if (!job || quiet) {
      box.hidden = !note;
      box.className = 'mfb-activity';
      if (note) box.append(h('div', { class: 'mfb-jobline', role: 'alert', 'data-role': 'note' }, h('span', { class: 'mfb-jobtext' }, note), h('span', { class: 'mfb-grow' }), btn('Dismiss', () => { note = ''; drawJob(); }, { class: 'btn-ghost' })));
      return;
    }
    box.hidden = false;
    const jv = jobView(job);
    box.className = `mfb-activity mfb-activity-${jv.active ? 'run' : jv.kind}`;
    const cancel = jv.active ? btn('Cancel', async () => { try { job = await api.cancel(job.id); ts.job = job; drawJob(); } catch (e) { note = err(e); drawJob(); } }) : null;
    const dismiss = !jv.active ? btn('Dismiss', () => { job = null; ts.job = null; note = ''; drawJob(); }, { class: 'btn-ghost', title: 'Hide this job' }) : null;
    box.append(h('div', { class: `mfb-jobline mfb-job-${jv.kind}`, role: 'status' }, jv.active ? h('span', { class: 'mfb-spin', 'aria-hidden': 'true' }) : badge(job.state, jv.kind), h('span', { class: 'mfb-jobtext' }, jv.text), h('span', { class: 'mfb-grow' }), cancel, dismiss));
    if (jv.active) box.append(h('div', { class: 'mfb-bar', 'aria-hidden': 'true' }, h('span')));
    const ex = job.steps && job.steps[0] === 'export' && job.result && job.result.export;
    if (ex && ex.state === 'clash' && ts.exportReq) {
      const rq = ts.exportReq;
      box.append(h('div', { class: 'mfb-jobhint', role: 'alert', 'data-role': 'clash' }, h('span', null, `A different file named ${ex.name} is already in the checkpoint folder (${ex.why}; ${sizeOf(ex.existing_size)} there, ${sizeOf(ex.size)} here).`),
        btn('Replace', () => { startExport(rq.run, rq.path, 'replace'); }, { class: 'btn-primary' }),
        btn('Keep both', () => { startExport(rq.run, rq.path, 'keep'); }, { title: 'The new file gets a suffix' }),
        btn('Cancel', () => { ts.exportReq = null; job = null; ts.job = null; drawJob(); }, { class: 'btn-ghost' })));
    }
    // one sentence about a failure, with the one button that fixes it; the program's own words are in Output, once
    const rt = retryTarget(job);
    const fh = failureHint(job);
    const envFail = fh.kind === 'env' || fh.kind === 'start';
    if (rt) {
      box.append(h('div', { class: 'mfb-jobhint', role: 'status' }, h('span', null, 'Some files did not arrive. Running it again fetches only those.'),
        btn('Retry failed files', async () => {
          try { job = rt.paths ? await api.downloadFiles(rt.run, rt.paths) : await api.start(rt.run, rt.profile); ts.job = job; note = ''; drawJob(); follow(); } catch (e) { note = err(e); drawJob(); }
        }, { class: 'btn-primary', 'data-role': 'retry' })));
    } else if (envFail) {
      const code = exitCodeOf(job);
      const said = noticeKind(status, inSetup()) === 'state' || inSetup();          // the notice or the Setup view says what to do: not twice
      box.append(h('div', { class: 'mfb-jobhint', role: 'status', 'data-role': 'fail-hint' }, h('span', null, `The Python environment could not start Model Forensic${code === null ? '' : ` (exit code ${code})`}.`),
        said ? null : btn('Choose environment', openSetup, { class: 'btn-primary' })));
    } else if (fh.kind) {
      /** @type {Record<string, [string, () => void] | undefined>} */
      const fixes = {
        cache: ['Use it as download folder', async () => { try { await api.save({ cache_dir: fh.path }); note = 'Download folder changed. Start the download again: it resumes.'; await refreshStatus(); } catch (e) { note = err(e); } drawJob(); }],
        files: ['Open setup', openSetup],
        auth: ['Check Azure sign-in', () => { startDoctor(); }],
        timeout: ['Open Settings', () => { ctx.navigate('settings'); }],
      };
      const fx = fixes[fh.kind];
      box.append(h('div', { class: 'mfb-jobhint', role: 'status', 'data-role': 'fail-hint' },
        fh.kind === 'cache' ? h('span', { class: 'mfb-line' }, 'Model Forensic saved the files in another folder:', pathEl(fh.path, { max: 52, copy: false })) : h('span', null, fh.text),
        fx ? btn(fx[0], fx[1], { class: 'btn-primary', 'data-role': 'fail-fix' }) : null));
    } else if (jv.error) box.append(h('div', { class: 'mfb-jobhint mfb-bad', role: 'alert' }, jv.error));
    if (note) box.append(h('div', { class: 'mfb-jobhint', 'data-role': 'note' }, note));
    const doctor = job.steps && job.steps[0] && String(job.steps[0]).startsWith('doctor');
    const log = h('pre', { class: `mfb-log mono${jv.active ? ' mfb-log-live' : ''}`, tabindex: '0', 'aria-label': 'Model Forensic output' }, logText(job) || '(no output yet)');
    box.append(fold(`Output (${job.log_total || 0} line${job.log_total === 1 ? '' : 's'})`, { cls: 'mfb-logbox', role: 'output', open: jv.active || ((doctor || job.state === 'failed') && !rt && !fh.kind) }, log));
    if (jv.active) log.scrollTop = log.scrollHeight;                    // a running job: the newest lines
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
    const blocked = blockedReason();
    const off = !!blocked;
    pane.append(h('div', { class: 'mfb-search' }, input,
      btn(searching ? 'Searching…' : 'Search', doSearch, { class: 'btn-primary', 'data-role': 'search', disabled: off || searching, title: blocked || 'Search the runs Model Forensic knows (mf search)' })));
    const item = (/** @type {any} */ r) => {
      const on = sameRun(ts.sel, r.key);
      return h('button', { class: `mfb-item${on ? ' on' : ''}`, type: 'button', 'aria-pressed': String(on), 'data-run': r.key, onclick: () => { select(r.key); } },
        h('div', { class: 'mfb-item-top' }, h('span', { class: 'mfb-item-title' }, r.title),
          r.status ? h('span', { class: `mfb-chip mfb-st-${r.status.toLowerCase()}` }, r.status.toLowerCase()) : null),
        h('div', { class: 'mfb-item-sub' }, [r.sub, r.created || r.updated, r.metric, r.user].filter(Boolean).join(' · ')),
        r.local ? h('div', { class: 'mfb-item-files' }, h('span', { class: `mfb-chip ${r.hasCkpt ? 'ok' : ''}` }, r.hasCkpt ? `✓ checkpoint${r.ckpts > 1 ? `s ${r.ckpts}` : ''}` : 'no checkpoint'),
          h('span', { class: `mfb-chip ${r.hasCfg ? 'ok' : ''}` }, r.hasCfg ? '✓ config' : 'no config')) : null);
    };
    const list = h('div', { class: 'mfb-list' });
    if (L.open) list.append(h('button', { class: `mfb-item mfb-item-open${sameRun(ts.sel, L.open) ? ' on' : ''}`, type: 'button', 'data-run': L.open, onclick: () => { select(runKey(L.open, runsDoc)); } },
      h('div', { class: 'mfb-item-top' }, h('span', { class: 'mfb-item-title' }, L.open)), h('div', { class: 'mfb-item-sub' }, 'Open this run id')));
    list.append(h('div', { class: 'mfb-group' }, h('span', null, `On this machine (${L.local.length})`), btn('Refresh', () => { loadRuns(); }, { class: 'btn-ghost', title: 'Read the download folder again' })));
    if (!L.local.length) {
      list.append(h('div', { class: 'mfb-none' }, runsDoc && runsDoc.runs && runsDoc.runs.length ? 'No downloaded run matches.' : runsDoc ? 'Nothing downloaded yet.' : 'Reading the download folder…'));
      const other = otherFolderHint(status, runsDoc);
      if (other && !(runsDoc && runsDoc.runs && runsDoc.runs.length)) {
        list.append(h('div', { class: 'mfb-listnote', role: 'alert', 'data-role': 'other-folder' }, h('span', null, other.clear ? 'This folder holds no runs, but Model Forensic\'s own folder does:' : 'Model Forensic last saved its files in another folder:'),
          pathEl(other.folder, { max: 40, copy: false }),
          btn("Use MF's folder", async () => { try { await api.save({ cache_dir: other.clear ? '' : other.folder }); note = ''; await refreshStatus(); } catch (e) { note = err(e); } loadRuns(); }, { class: 'btn-primary' })));
      }
    }
    for (const r of L.local) list.append(item(r));
    if (runsDoc && runsDoc.truncated) list.append(h('div', { class: 'mfb-none', role: 'status', 'data-role': 'truncated' }, 'List truncated (time or size limit): not every downloaded run or checkpoint is shown.'));
    list.append(h('div', { class: 'mfb-group' }, h('span', null, searchDoc ? `In Azure ML (${L.remote.length}${searchDoc.query ? ` for "${searchDoc.query}"` : ', newest'})` : 'In Azure ML'),
      btn('Update from Azure', () => { startSync(); }, { class: 'btn-ghost', 'data-role': 'sync', disabled: off || busy(), title: blocked || 'mf sync: fetch the newest runs from Azure ML into Model Forensic\'s index (can take a while)' })));
    if (blocked) list.append(h('div', { class: 'mfb-none', 'data-role': 'search-off' }, blocked));
    else if (searchError) list.append(h('div', { class: 'mfb-listnote mfb-bad', role: 'alert', 'data-role': 'search-error', 'data-full': searchError, tabindex: '0' }, searchError));
    else if (searching && !searchDoc) list.append(h('div', { class: 'mfb-none' }, 'Searching…'));
    else if (searchDoc && !L.remote.length) list.append(h('div', { class: 'mfb-none' }, searchDoc.query ? 'No run matches. Paste the full run id, or press "Update from Azure".' : 'Model Forensic knows no runs yet: press "Update from Azure".'));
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
      searchError = `The search failed: ${err(e)}`;
    }
    searching = false;
    if (!disposed) drawList();
  }

  // ------------------------------------------------------------------ selected run
  function detailInto(/** @type {HTMLElement} */ pane) {
    clear(pane);
    const key = ts.sel;
    if (!key) {
      pane.append(h('div', { class: 'mfb-card mfb-blank' }, empty('Pick a run', 'From the list, or paste its run id into the search box. Then fetch its checkpoint and config, and use them for a recompute.')));
      return;
    }
    const local = runRows(runsDoc, ts.ckptChoice).find((r) => sameRun(r.run, key)) || null;
    const remote = searchDoc && Array.isArray(searchDoc.runs) ? searchDoc.runs.find((/** @type {any} */ r) => sameRun(String(r.run), key)) : null;
    const runId = local ? local.run : remote ? String(remote.run) : key;
    const at = runId.indexOf(':');
    pane.append(h('header', { class: 'mfb-run-head' },
      h('div', { class: 'mfb-run-title', 'data-role': 'run-title' }, at > 0 ? h('span', { class: 'mfb-run-ws' }, runId.slice(0, at + 1)) : null, runId.slice(at + 1)),
      h('div', { class: 'mfb-run-meta' },
        local ? h('span', { class: 'mfb-chip ok' }, 'on this machine') : h('span', { class: 'mfb-chip' }, 'not downloaded'),
        remote && remote.status ? h('span', { class: `mfb-chip mfb-st-${String(remote.status).toLowerCase()}` }, String(remote.status).toLowerCase()) : null,
        remote && remote.name && remote.name !== remote.run_id ? h('span', null, remote.name) : null,
        remote && remote.experiment ? h('span', null, remote.experiment) : null,
        remote && remote.user ? h('span', null, remote.user) : null,
        remote && remote.created_at ? h('span', null, String(remote.created_at).slice(0, 16).replace('T', ' ')) : null,
        remote && remote.metric ? h('span', { class: 'mono' }, `${remote.metric.name} ${Number(remote.metric.value).toFixed(4)}`) : null)));
    pane.append(h('div', { class: `mfb-cols${local ? '' : ' mfb-cols-one'}` }, local ? localCard(local) : null, getCard(runId, !!local)));
  }

  function drawDetail() {
    const pane = /** @type {HTMLElement | null} */ (body.querySelector('[data-role="detail"]'));
    if (pane) detailInto(pane);
  }

  /** "Get files": fetch the file list (asks Azure ML, downloads nothing), choose the checkpoint and configs, then Download.
   * @param {string} run @param {boolean} here files of the run are on this machine already */
  function getCard(run, here) {
    const blocked = blockedReason();
    const oldMf = singleFileBlocked(status);
    const off = busy() || !!blocked || !!oldMf;
    const pk = picker && sameRun(picker.run, run) ? picker : null;
    const fetching = !!job && !job.finished && job.steps && job.steps[0] === 'list' && sameRun(String(job.run), run);
    const el = panel(here ? 'Get more files' : 'Get files', { role: 'download' },
      blocked ? h('div', { class: 'mfb-quiet', role: 'status', 'data-role': 'blocked' }, blocked) : null,
      oldMf ? h('div', { class: 'mfb-quiet', role: 'status', 'data-role': 'old-mf' }, oldMf) : null,
      problem ? h('div', { class: 'mfb-problem mfb-bad', role: 'alert' }, problem) : null,
      h('div', { class: 'mfb-line' },
        btn(fetching ? 'Fetching…' : pk ? 'Fetch again' : 'Fetch file list', () => { startList(run); }, { class: pk || here ? '' : 'btn-primary', 'data-role': 'fetch', disabled: off, title: blocked || 'mf download RUN --list: asks Azure ML which files the run has. Nothing is downloaded.' }),
        pk ? h('span', { class: 'mfb-quiet' }, `${pk.total} file${pk.total === 1 ? '' : 's'} found${pk.truncated ? ' (list truncated)' : ''}.`) : blocked || oldMf ? null : h('span', { class: 'mfb-quiet' }, 'Asks Azure ML which files the run has. Nothing is downloaded yet.')),
      h('div', { class: 'mfb-pick', 'data-role': 'files', hidden: !pk }));
    if (pk) filesInto(/** @type {HTMLElement} */ (el.querySelector('[data-role="files"]')), run);
    return el;
  }

  /** What to download, for a fetched list. @param {HTMLElement} box @param {string} run */
  function filesInto(box, run) {
    clear(box);
    if (!picker || !sameRun(picker.run, run)) return;
    const pk = picker;
    const groups = fileGroups(pk.files);
    const redraw = () => filesInto(box, run);
    const ckpts = groups.flatMap((g) => g.checkpoints);
    const configs = mainConfigs(pk.files).main;                       // the copies that another stage repeats are under "All files"
    const chosenCk = ckpts.filter((f) => pk.sel.has(f.ref));
    const stageOf = (/** @type {any} */ f) => (f.stage ? `${f.stage} · ` : '');
    const tick = (/** @type {any} */ f, /** @type {string} */ label) => h('label', { class: 'mfb-file', title: String(f.path) },
      h('input', { type: 'checkbox', checked: pk.sel.has(f.ref), 'aria-label': String(f.path), onchange: (/** @type {Event} */ e) => { if (/** @type {HTMLInputElement} */ (e.target).checked) pk.sel.add(f.ref); else pk.sel.delete(f.ref); redraw(); } }),
      h('span', null, label));
    // one checkpoint from a list (every stage, last.ckpt first), the configs as boxes; everything else under "All files"
    const ckSelect = h('select', { class: 'select mfb-ckpt-pick', 'data-role': 'ckpt-pick', 'aria-label': 'checkpoint to download',
      onchange: (/** @type {Event} */ e) => { const v = /** @type {HTMLSelectElement} */ (e.target).value; for (const f of ckpts) pk.sel.delete(f.ref); if (v) pk.sel.add(v); redraw(); } },
    h('option', { value: '', selected: chosenCk.length === 0 }, 'no checkpoint'),
    chosenCk.length > 1 ? h('option', { value: '__many', selected: true, disabled: true }, `${chosenCk.length} checkpoints (see All files)`) : null,
    ...ckpts.map((f) => h('option', { value: f.ref, selected: chosenCk.length === 1 && chosenCk[0].ref === f.ref }, stageOf(f) + fileLabel(f))));
    const q = pk.filter.trim().toLowerCase();
    const filter = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'search', value: pk.filter, placeholder: 'Filter by name (also lists logs and other files)', 'aria-label': 'filter the files', onchange: (/** @type {Event} */ e) => { pk.filter = /** @type {HTMLInputElement} */ (e.target).value; pk.allOpen = true; redraw(); } }));
    const parts = groups.map((g) => {
      const others = g.others.filter((/** @type {any} */ f) => q && String(f.path).toLowerCase().includes(q)).slice(0, 100);
      const ck = g.checkpoints.filter((/** @type {any} */ f) => !q || String(f.path).toLowerCase().includes(q));
      return h('div', { class: 'mfb-stage', 'data-stage': g.stage },
        h('div', { class: 'mfb-stage-head' }, h('b', null, g.stage ? `Stage ${g.stage}` : 'Run files'), g.others.length ? h('span', { class: 'mfb-quiet' }, `${g.others.length} other file${g.others.length === 1 ? '' : 's'}: type in the filter to list them`) : null),
        h('div', { class: 'mfb-files-grid' }, ...[...ck, ...g.configs, ...others].map((f) => tick(f, fileLabel(f)))));
    });
    const everything = [...ckpts, ...configs].map((/** @type {any} */ f) => String(f.ref));
    const n = pk.sel.size;
    const allPicked = everything.length > 0 && everything.every((r) => pk.sel.has(r)) && n === everything.length;
    const off = busy() || n === 0 || (n > MAX_FILE_PICKS && !allPicked) || !!blockedReason();
    const dir = status && status.checkpoint_dir ? String(status.checkpoint_dir) : '';
    const all = fold('All files: several checkpoints, logs, other files', { role: 'all-files', open: !!pk.allOpen, onToggle: (on) => { pk.allOpen = on; } },
      h('div', { class: 'mfb-line' }, h('span', { class: 'mfb-quiet' }, 'Select'),
        btn('last.ckpt + config', () => { const d = defaultFileSelection(pk.files); pk.sel = new Set(d.refs); pk.note = d.note; redraw(); }, { class: 'btn-ghost' }),
        btn('All checkpoints + configs', () => { pk.sel = new Set(everything); pk.note = 'Every checkpoint and composed config of the run.'; pk.allOpen = true; redraw(); }, { class: 'btn-ghost', 'data-role': 'select-all' }),
        btn('None', () => { pk.sel.clear(); pk.allOpen = true; redraw(); }, { class: 'btn-ghost' })),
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
      h('div', { class: 'mfb-pickgroup', role: 'group', 'aria-label': 'choose files to download' },
        row(`Checkpoint`, ckSelect, h('span', { class: 'mfb-quiet' }, `${ckpts.length} in the run`)),
        configs.length ? row('Configs', h('div', { class: 'mfb-files-grid', 'data-role': 'config-picks' }, ...configs.map((f) => tick(f, `${configLabel(f, configs)}${f.cached ? ' - already downloaded' : ''}`)))) : null,
        h('div', { class: 'mfb-quiet', 'data-role': 'preselect-note' }, pk.note),
        all,
        dir ? h('label', { class: 'mfb-check' }, h('input', { type: 'checkbox', 'data-role': 'place-after', checked: ts.placeAfter !== false, onchange: (/** @type {Event} */ e) => { ts.placeAfter = /** @type {HTMLInputElement} */ (e.target).checked; } }),
          h('span', null, 'Then place the checkpoint in the checkpoint folder (a link, no extra space)'), pathEl(dir, { max: 36, copy: false })) : null),
      h('div', { class: 'mfb-line mfb-go' },
        h('button', { class: 'btn btn-primary', type: 'button', 'data-role': 'download-selected', disabled: off,
          title: allPicked && n > MAX_FILE_PICKS ? 'mf download RUN --profile checkpoint_only, then configs: every checkpoint and config of the run' : 'mf download RUN --path ... for exactly the chosen files', onclick: go }, 'Download'),
        h('span', { class: 'mfb-picked', 'data-role': 'picked' }, `${pickedSummary(pk.files, pk.sel)}${n > MAX_FILE_PICKS && !allPicked ? ` - at most ${MAX_FILE_PICKS} files at once (or choose "All checkpoints + configs")` : ''}`)));
  }

  /** "On this machine": the downloaded checkpoints and configs of the run, and what to do with them. @param {any} r a runRows() row */
  function localCard(r) {
    const exported = exportedOf(r);
    const rs = roots(), night = targets.find((t) => t.id === NIGHT_COMMAND), others = targets.filter((t) => t !== night && t.id !== LAUNCHER_COMMAND);
    return panel('On this machine', { role: 'local' },
      r.checkpoints.length > 1 ? row('Checkpoint',
        h('select', { class: 'select mfb-ckpt', 'aria-label': `checkpoint of ${r.run}`, onchange: (/** @type {Event} */ e) => { ts.ckptChoice[r.run] = /** @type {HTMLSelectElement} */ (e.target).value; drawDetail(); } },
          ...r.checkpoints.map((/** @type {any} */ c) => h('option', { value: c.path, selected: c.path === r.selected }, ckptLabel(c)))), h('span', { class: 'mfb-quiet' }, `${r.total} here`)) : null,
      h('div', { class: 'mfb-files' },
        h('div', { class: 'mfb-filerow' }, h('span', { class: 'mfb-row-label' }, 'Checkpoint'), h('span', { class: 'mfb-filename' }, r.canUse ? r.checkpoint : 'none yet'),
          r.canUse ? pathEl(r.checkpointShown, { roots: rs, role: 'ckpt-path', max: 44 }) : null),
        ...r.configs.map((/** @type {any} */ c) => h('div', { class: 'mfb-filerow' }, h('span', { class: 'mfb-row-label', 'data-full': `Config ${c.label}`, tabindex: '0' }, `Config ${c.label}`), h('span', { class: 'mfb-filename' }, 'composed_config.yaml'), pathEl(c.path, { roots: rs, max: 44 }))),
        exported ? h('div', { class: 'mfb-filerow', 'data-role': 'exported' }, h('span', { class: 'mfb-row-label' }, 'Placed'), h('span', { class: 'mfb-filename' }, exported.split(/[\\/]/).pop()), pathEl(exported, { roots: rs, max: 44 })) : null),
      !r.configs.length ? h('div', { class: 'mfb-quiet' }, 'No composed config here yet: "Fetch file list" preselects the training one.') : null,
      h('div', { class: 'mfb-line mfb-go' },
        night ? h('button', { class: 'btn btn-primary', type: 'button', disabled: !r.canUse, title: 'Put this checkpoint and its training run into Run Control ("Overnight") and open it: rehearse, tune or run the night', onclick: () => { useForRecompute(r, night); } }, 'Use for a night run') : null,
        h('button', { class: night ? 'btn' : 'btn btn-primary', type: 'button', disabled: !r.canUse, title: 'Put this checkpoint into Run Control ("Evaluate a checkpoint") and open it', onclick: () => { useForRecompute(r); } }, 'Use for recompute'),
        others.length ? h('select', { class: 'select', 'data-role': 'use-other', 'aria-label': 'Use this checkpoint for another command', disabled: !r.canUse, title: 'Every command of Run Control that takes a checkpoint', onchange: (/** @type {Event} */ e) => { const t = others.find((x) => x.id === /** @type {HTMLSelectElement} */ (e.target).value); if (t) useForRecompute(r, t); } },
          h('option', { value: '' }, 'Use for another command …'), ...others.map((t) => h('option', { value: t.id }, t.title))) : null,
        exported ? h('button', { class: 'btn', type: 'button', 'data-role': 'use-exported', title: 'Put the placed file into Run Control ("Evaluate a checkpoint") and open it', onclick: () => { useExported(r); } }, 'Use the placed file') : null,
        status.checkpoint_dir ? h('button', { class: 'btn', type: 'button', 'data-role': 'export', disabled: !r.canUse || busy() || !!lanParts(status), title: `Place the selected checkpoint in ${status.checkpoint_dir} as <run name>_<file> (a link to Model Forensic's copy)`, onclick: () => { startExport(r.run, r.checkpointPath, 'ask'); } }, 'Place in checkpoint folder') : null),
      r.stages.length || r.moreConfigs.length ? fold('Details', { role: 'run-details' },
        r.stages.length ? h('div', { class: 'mfb-quiet' }, `Stage folders: ${r.stages.map((/** @type {any} */ s) => `${s.stage} = ${s.folder}`).join(', ')}`) : null,
        ...r.moreConfigs.map((/** @type {any} */ c) => h('div', { class: 'mfb-line mfb-quiet', 'data-role': 'config-copy' }, `Copy of config ${c.name}:`, pathEl(c.path, { roots: rs, max: 44 })))) : null);
  }

  // ------------------------------------------------------------------ jobs
  /** "Fetch file list": list the run's files first; nothing is downloaded until the owner presses Download in the list. @param {string} run */
  async function startList(run) {
    problem = runIdProblem(run);
    if (problem) { drawDetail(); return; }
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
      drawDetail();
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
      note = '';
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
      note = '';
      drawJob();
      follow();
    } catch (e) {
      note = err(e);
      drawJob();
    }
  }

  /** What decides the shape of the page: when it changes, everything is drawn again. @param {any} s */
  const shapeOf = (s) => (s ? [s.available, s.runnable, s.state, s.launch_allowed, s.needs_confirm, s.confirmed, s.path, s.cache_dir, s.checkpoint_dir, (s.command || []).join(' ')].join('|') : '');

  /** The status again, without the loading state; the whole tab is drawn again only when its shape changed. */
  async function refreshStatus() {
    const before = shapeOf(status);
    try { status = await api.status(); } catch { return; }
    if (disposed) return;
    if (setupOpts) setupOpts.status = status;
    if (before !== shapeOf(status)) { render(); loadRuns(); if (!searchDoc && !blockedReason()) search(); } else { const old = body.querySelector('[data-role="status"]'); if (old) old.replaceWith(headerEl()); }
  }

  /** Put the checkpoint into a command of Run Control and open it. @param {any} r a runRows() row @param {import('./mf_bridge_logic.js').Target} [target] default: Evaluate a checkpoint */
  async function useForRecompute(r, target) {
    note = '';
    try {
      const res = await api.resolve(r.run);
      const done = applyToLauncher(ctx.tabState('launcher'), res, chosenPath(ts.ckptChoice, r.run), target || targets.find((t) => t.id === LAUNCHER_COMMAND));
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
        note = ex.state === 'same' ? `${ex.name} is already in the checkpoint folder.` : `Placed ${ex.name} in the checkpoint folder (${ex.how === 'link' ? 'a link to Model Forensic\'s copy: no extra disk space' : 'a copy'}).`;
        drawJob();
      }
    }
  }

  /** @type {any} */ let setupOpts = null;

  function setupSection() {
    setupOpts = { api, status, ts, onChanged: () => refreshStatus() };
    return setupView(setupOpts).el;
  }

  function render() {
    clear(body);
    if (failure) { body.append(errorBox(failure, () => { start(); })); return; }
    if (!status) { body.append(loading('Looking for Model Forensic')); return; }
    body.append(headerEl());
    renderMain();
  }

  /** Everything below the title row: the activity line, then the Runs view or the Setup view. */
  function renderMain() {
    for (const el of Array.from(body.children)) if (/** @type {HTMLElement} */ (el).dataset.role !== 'status') el.remove();
    const head = body.querySelector('[data-role="status"]');
    if (head) head.replaceWith(headerEl());
    if (status.enabled === false) return;
    const activity = h('div', { class: 'mfb-activity', 'data-role': 'activity', 'aria-live': 'polite' });
    body.append(activity);
    activityInto(activity);
    if (inSetup()) { body.append(setupSection()); return; }
    const listPane = h('aside', { class: 'mfb-card mfb-listpane', 'data-role': 'list', 'aria-label': 'runs' });
    const detailPane = h('div', { class: 'mfb-detail', 'data-role': 'detail' });
    body.append(h('div', { class: 'mfb-grid' }, listPane, detailPane));
    listInto(listPane);
    detailInto(detailPane);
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
        if (/** @type {any} */ (e).status === 404) note = 'The backend no longer knows this job (restarted?). Press "Refresh".';
        else if (failures >= POLL_RETRIES) note = `Lost contact with the backend (${msg}). The download may still be running: press "Refresh".`;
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
      new LauncherApi(ctx.client.base || '').catalog().then((c) => { if (!disposed) { targets = checkpointTargets(c); drawDetail(); } }).catch(() => {});   // without it "Use for recompute" still works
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
      noFullText();
      clear(root);
    },
  };
}
