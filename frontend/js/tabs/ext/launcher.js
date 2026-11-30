// @ts-check
/**
 * Run Control tab (W34): start the commands/ scripts (sensor export, validation, checks) with their options, follow
 * every run's progress and live log, stop runs, open an exported run in the Sensor Player, read the validation
 * report, see every process of the workspace (95_processes.sh) and clear leftovers. Runs started in a terminal show
 * up here too (the list is built from the run folders). Backend: /api/x/launcher/ (ext/launcher.py, launcher.py).
 */
import { h, clear } from '../../core/util.js';
import { card, empty, errorBox, badge, toast } from '../../components/ui.js';
import { LauncherApi } from './launcher_api.js';
import {
  busyGpu, changedParams, fmtDuration, formProblems, groupCommands, initialValues, logLineKind, needsText,
  progressText, runElapsed, statusInfo,
} from './launcher_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('./launcher_logic.js').LCommand} LCommand */

const RUNS_POLL_MS = 2000;
const LOG_POLL_MS = 1000;
const MAX_LOG_LINES = 6000;
/** DOM append without the native 'null' text for skipped parts. @param {HTMLElement} host @param {...(Node | string | null | undefined)} parts */
const put = (host, ...parts) => host.append(.../** @type {(Node | string)[]} */ (parts.filter((x) => x !== null && x !== undefined)));

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('launcher');
  ts.auto = ts.auto ?? true;
  ts.follow = ts.follow ?? true;
  ts.values = ts.values || {};            // per command: the form values typed before
  const api = new LauncherApi(ctx.client.base || '');
  /** @type {any} */ let cat = null;
  /** @type {any} */ let runsData = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let runsTimer = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let logTimer = null;
  /** @type {AbortController | null} */ let logCtl = null;
  let disposed = false;
  let logOffset = 0;
  let logRun = '';

  // ------------------------------------------------------------------ layout
  const stateHost = h('div', { class: 'lc-state' });
  const autoBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: ts.auto, onchange: () => { ts.auto = autoBox.checked; scheduleRuns(); } }));
  const toolbar = h('div', { class: 'tab-toolbar' }, stateHost, h('span', { class: 'spacer' }),
    h('label', { class: 'lc-check', title: 'refresh the runs every 2 s' }, autoBox, ' live'),
    h('button', { class: 'btn btn-sm', onclick: () => { loadCatalog(); loadRuns(); } }, 'Refresh'));
  const cmdHost = h('div', { class: 'lc-commands' });
  const formHost = h('div', { class: 'lc-form' });
  const jobsHost = h('div');
  const runsHost = h('div', { class: 'lc-runs' });
  const logHead = h('div', { class: 'lc-loghead' });
  const logPre = h('pre', { class: 'lc-log', tabindex: '0', 'aria-label': 'run log' });
  const followBox = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: ts.follow, onchange: () => { ts.follow = followBox.checked; if (ts.follow) logPre.scrollTop = logPre.scrollHeight; } }));
  const procPre = h('pre', { class: 'lc-proc' }, 'open to list the processes');
  const procDetails = /** @type {HTMLDetailsElement} */ (h('details', { class: 'lc-procbox', ontoggle: () => { if (procDetails.open) loadProcesses(); } },
    h('summary', null, 'Processes of this workspace (95_processes.sh)'),
    h('div', { class: 'lc-row' },
      h('button', { class: 'btn btn-sm', onclick: () => loadProcesses() }, 'Refresh'),
      h('button', { class: 'btn btn-sm', title: 'stop every group marked STALE (leftovers with no real work, e.g. an old heartbeat)', onclick: () => stopStale() }, 'Stop stale leftovers')),
    procPre));

  const body = h('div', { class: 'tab-body tab-scroll' },
    h('div', { class: 'lc-grid' },
      card('Start a command', h('div', null, cmdHost, formHost), { subtitle: 'the same scripts as commands/ in the terminal' }),
      h('div', { class: 'lc-right' },
        card('Runs', h('div', null, jobsHost, runsHost), { kind: 'observation', subtitle: 'every run folder, started here or in a terminal' }),
        card('Log', h('div', null, logHead, logPre), { kind: 'observation',
          actions: [h('label', { class: 'lc-check', title: 'keep scrolled to the newest line' }, followBox, ' follow')] }))),
    procDetails);
  root.append(h('div', { class: 'tab launcher' }, toolbar, body));

  // ------------------------------------------------------------------ catalog + form
  const selected = () => (cat && cat.commands || []).find((/** @type {LCommand} */ c) => c.id === ts.command) || null;

  const loadCatalog = async () => {
    try {
      cat = await api.catalog();
    } catch (err) {
      clear(cmdHost).append(errorBox(err, loadCatalog));
      return;
    }
    if (disposed) return;
    if (!selected() && cat.commands.length) ts.command = cat.commands[0].id;
    renderState();
    renderCommands();
    renderForm();
  };

  const renderState = () => {
    clear(stateHost);
    if (!cat) return;
    put(stateHost, cat.can_launch ? badge('starting commands: on', 'tp') : badge('starting commands: off', 'warn', cat.reason),
      cat.can_launch ? null : h('span', { class: 'lc-why' }, cat.reason),
      h('span', { class: 'lc-why', title: cat.runs_root }, cat.env_local ? ' · defaults from commands/env.local.sh' : ' · no commands/env.local.sh (script defaults)'));
  };

  const renderCommands = () => {
    clear(cmdHost);
    for (const g of groupCommands(cat.commands)) {
      cmdHost.append(h('div', { class: 'lc-group' }, g.group),
        h('div', { class: 'lc-cmdlist', role: 'radiogroup', 'aria-label': g.group }, g.commands.map((c) => h('button', {
          class: `lc-cmd ${c.id === ts.command ? 'on' : ''}`, role: 'radio', 'aria-checked': c.id === ts.command ? 'true' : 'false',
          title: c.description, onclick: () => { ts.command = c.id; renderCommands(); renderForm(); },
        }, h('span', { class: 'lc-cmd-title' }, c.title), h('span', { class: 'lc-cmd-dur' }, c.duration)))));
    }
  };

  /** @param {any} p @param {Record<string, string>} v @param {LCommand} c */
  const field = (p, v, c) => {
    const id = `lc-${c.id}-${p.name.replace(/[^A-Za-z0-9]/g, '_')}`;
    const set = (/** @type {string} */ x) => { v[p.name] = x; ts.values[c.id] = { ...v }; markChanged(); };
    /** @type {HTMLElement} */ let input;
    if (p.kind === 'bool') {
      input = h('input', { id, type: 'checkbox', checked: v[p.name] === '1', onchange: (/** @type {Event} */ e) => set(/** @type {HTMLInputElement} */ (e.target).checked ? '1' : '') });
    } else if (p.kind === 'choice') {
      input = h('select', { id, class: 'select', value: v[p.name] || p.default || '', onchange: (/** @type {Event} */ e) => set(/** @type {HTMLSelectElement} */ (e.target).value) },
        (p.choices || []).map((/** @type {string} */ x) => h('option', { value: x }, x)));
    } else if (p.kind === 'run') {
      const runs = (cat.export_runs || []);
      input = h('select', { id, class: 'select', value: v[p.name] || '', onchange: (/** @type {Event} */ e) => set(/** @type {HTMLSelectElement} */ (e.target).value) },
        h('option', { value: '' }, runs.length ? 'choose a run…' : 'no exported runs'), runs.map((/** @type {string} */ r) => h('option', { value: r }, r)));
    } else {
      const listId = p.choices && p.choices.length ? `${id}-list` : null;
      input = h('input', {
        id, class: 'input', type: 'text', value: v[p.name] ?? '', spellcheck: 'false', list: listId,
        placeholder: p.required ? 'required' : (p.kind === 'sequences' ? 'empty = all sequences' : ''),
        inputmode: p.kind === 'int' ? 'numeric' : null,
        oninput: (/** @type {Event} */ e) => set(/** @type {HTMLInputElement} */ (e.target).value),
      });
      if (listId) input = h('span', null, input, h('datalist', { id: listId }, p.choices.map((/** @type {string} */ x) => h('option', { value: x }))));
    }
    return h('div', { class: 'lc-field', dataset: { name: p.name } },
      h('label', { for: id }, p.label, p.required ? h('span', { class: 'lc-req' }, ' *') : null),
      input,
      h('div', { class: 'lc-help' }, p.help || '', p.default ? h('span', { class: 'lc-def' }, `${p.help ? ' · ' : ''}default ${p.default} (${p.default_source})`) : null));
  };

  const markChanged = () => {
    const c = selected();
    if (!c) return;
    const v = ts.values[c.id] || initialValues(c, undefined);
    const ch = new Set(changedParams(c, v));
    for (const el of Array.from(formHost.querySelectorAll('.lc-field'))) {
      el.classList.toggle('changed', ch.has(/** @type {HTMLElement} */ (el).dataset.name || ''));
    }
  };

  const previewHost = h('div', { class: 'lc-preview' });

  const renderForm = () => {
    clear(formHost);
    const c = selected();
    if (!c) { formHost.append(empty('No commands found', 'commands/ is missing in this workspace')); return; }
    const v = initialValues(c, ts.values[c.id]);
    ts.values[c.id] = v;
    const basic = c.params.filter((p) => !p.advanced);
    const adv = c.params.filter((p) => p.advanced);
    const busy = busyGpu(runsData ? runsData.runs : []);
    const startBtn = h('button', { class: 'btn btn-primary', disabled: !cat.can_launch, title: cat.can_launch ? `runs commands/${c.script}` : cat.reason, onclick: () => start(c, v) }, '▶ Start');
    clear(previewHost);
    put(formHost,
      h('div', { class: 'lc-desc' }, h('strong', null, c.title), ' — ', c.description),
      h('div', { class: 'lc-needs' }, needsText(c.needs).map((n) => badge(n, 'neutral')), c.duration ? badge(c.duration, 'neutral', 'typical duration') : null,
        h('span', { class: 'lc-script mono' }, `commands/${c.script}`)),
      ...basic.map((p) => field(p, v, c)),
      adv.length ? h('details', { class: 'lc-adv' }, h('summary', null, 'More options'), adv.map((p) => field(p, v, c))) : null,
      busy && c.needs.includes('gpu') ? h('div', { class: 'lc-warn' }, `GPU busy: ${busy.title} is running (${busy.name}). Starting another GPU command asks first.`) : null,
      h('div', { class: 'lc-row' }, startBtn,
        h('button', { class: 'btn btn-sm', title: 'back to the defaults (env.local.sh / script)', onclick: () => { delete ts.values[c.id]; renderForm(); } }, 'Reset'),
        h('button', { class: 'btn btn-sm', title: 'the same run as a terminal command (also checks the options)', onclick: () => preview(c, v) }, 'Terminal command')),
      previewHost);
    markChanged();
  };

  /** @param {LCommand} c @param {Record<string, string>} v */
  const preview = async (c, v) => {
    clear(previewHost);
    try {
      const r = await api.preview(c.id, v);
      previewHost.append(h('code', { class: 'lc-code' }, r.terminal),
        h('button', { class: 'btn btn-sm', onclick: () => navigator.clipboard && navigator.clipboard.writeText(r.terminal).then(() => toast('copied')) }, 'Copy'));
    } catch (err) {
      previewHost.append(h('div', { class: 'lc-warn' }, /** @type {any} */ (err).message));
    }
  };

  /** @param {LCommand} c @param {Record<string, string>} v @param {boolean} [force] */
  const start = async (c, v, force = false) => {
    const probs = formProblems(c, v);
    if (probs.length) { toast(probs.join('; '), 'warn'); return; }
    if (!force && /h\b/.test(c.duration) && !confirm(`${c.title} takes ${c.duration}. Start it now?`)) return;
    try {
      const r = await api.start(c.id, v, force);
      toast(`started ${c.title} (group ${r.group})`);
      ts.pendingJob = r.job;
      ts.pendingSince = Date.now();
      await loadRuns();
    } catch (err) {
      const e = /** @type {any} */ (err);
      if (!force && e.status === 400 && /already running/.test(e.message) && confirm(`${e.message}\n\nStart anyway? Two GPU runs share the GPU memory.`)) {
        await start(c, v, true);
        return;
      }
      toast(e.message || String(e), 'error');
    }
  };

  // ------------------------------------------------------------------ runs
  const scheduleRuns = () => {
    if (runsTimer) clearTimeout(runsTimer);
    runsTimer = null;
    if (ts.auto && !disposed) runsTimer = setTimeout(loadRuns, RUNS_POLL_MS);
  };

  const loadRuns = async () => {
    try {
      runsData = await api.runs();
    } catch (err) {
      clear(runsHost).append(errorBox(err, loadRuns));
      scheduleRuns();
      return;
    }
    if (disposed) return;
    // a job started here: select its run as soon as its folder exists
    if (ts.pendingJob) {
      const r = runsData.runs.find((/** @type {any} */ x) => x.job === ts.pendingJob);
      if (r) { selectRun(r.name); ts.pendingJob = null; }
      else if (Date.now() - (ts.pendingSince || 0) > 120000) ts.pendingJob = null;
    }
    if (!logRun && runsData.runs.length) {
      const keep = ts.run && runsData.runs.some((/** @type {any} */ x) => x.name === ts.run);
      selectRun(keep ? ts.run : runsData.runs[0].name);
    }
    renderRuns();
    renderLogHead();
    const c = selected();
    if (c && c.needs.includes('gpu')) {
      const had = formHost.querySelector('.lc-warn') !== null;
      const busy = busyGpu(runsData.runs) !== null;
      if (had !== busy) renderForm();
    }
    scheduleRuns();
  };

  const renderRuns = () => {
    const now = runsData.now || Date.now() / 1000;
    clear(jobsHost);
    for (const j of runsData.jobs || []) {
      const si = statusInfo(j.status);
      jobsHost.append(h('div', { class: 'lc-job' }, badge(si.label, si.kind), ` ${j.script} — no run folder yet`,
        j.output ? h('pre', { class: 'lc-jobout' }, j.output.split('\n').slice(-12).join('\n')) : null));
    }
    clear(runsHost);
    if (!runsData.runs.length) {
      runsHost.append(empty('No runs yet', `run folders appear in ${runsData.root}`));
      return;
    }
    const rows = runsData.runs.map((/** @type {any} */ r) => {
      const si = statusInfo(r.status);
      const st = r.started ? new Date(r.started * 1000) : null;
      return h('tr', { class: `lc-runrow ${r.name === ts.run ? 'on' : ''}`, tabindex: '0',
        onclick: () => { selectRun(r.name); renderRuns(); renderLogHead(); },
        onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') { selectRun(r.name); renderRuns(); renderLogHead(); } } },
        h('td', null, badge(si.label, si.kind, r.exit_code !== null ? `exit ${r.exit_code}` : undefined)),
        h('td', { title: r.name }, r.title, r.is_workbench ? h('span', { class: 'lc-why' }, ' (this workbench)') : null),
        h('td', { class: 'mono' }, st ? `${st.toLocaleDateString(undefined, { month: '2-digit', day: '2-digit' })} ${st.toLocaleTimeString()}` : '—'),
        h('td', { class: 'mono' }, fmtDuration(runElapsed(r, now))),
        h('td', { class: 'lc-prog', title: r.last_line || '' }, progressText(r)),
        h('td', { class: 'mono' }, r.group ?? '—'),
        h('td', { class: 'lc-actions' },
          si.live && !r.is_workbench && r.group ? h('button', { class: 'btn btn-sm rs-danger', onclick: (/** @type {Event} */ e) => { e.stopPropagation(); stopRun(r); } }, 'Stop') : null,
          r.export_run ? h('button', { class: 'btn btn-sm', title: `open run ${r.export_run} (${tabName(r.opens)})`, onclick: (/** @type {Event} */ e) => { e.stopPropagation(); openRun(r.export_run, r.opens); } }, 'Open') : null));
    });
    runsHost.append(h('table', { class: 'tbl lc-table' },
      h('thead', null, h('tr', null, ['Status', 'Command', 'Started', 'Time', 'Progress', 'Group', ''].map((x) => h('th', null, x)))),
      h('tbody', null, rows)));
  };

  /** @param {any} r */
  const stopRun = async (r) => {
    if (!confirm(`Stop ${r.title} (${r.name}, group ${r.group})?\n\nCtrl-C first (a validation still writes its report), then SIGTERM after ${cat ? cat.grace_s : 20} s, then SIGKILL.`)) return;
    try {
      await api.stop(r.name);
      toast(`stopping ${r.title}`);
      loadRuns();
    } catch (err) {
      toast(/** @type {any} */ (err).message, 'error');
    }
  };

  /** @param {string} run */
  /** @param {string} run @param {string} [tab] the tab the command's result belongs to (catalog `opens`) */
  const openRun = (run, tab) => { ctx.bus.emit('runs-refresh', { run, tab: tab || 'player' }); };
  /** @param {string} [tab] */
  const tabName = (tab) => ({ player: 'Sensor Player', detections: 'Detections' })[/** @type {'player'} */ (tab || 'player')] || tab || 'Sensor Player';
  /** A validation capture becomes a workbench run (a link in artifacts/runs), then opens in Detections. @param {any} r @param {string} capture */
  const openCapture = async (r, capture) => {
    try {
      const res = await api.openCapture(r.name, capture);
      toast(`opening ${res.run_id}`);
      openRun(res.run_id, 'detections');
    } catch (err) {
      toast(/** @type {any} */ (err).message, 'error');
    }
  };

  // ------------------------------------------------------------------ log
  /** @param {string} name */
  const selectRun = (name) => {
    if (logRun === name) return;
    ts.run = name;
    logRun = name;
    logOffset = -1;
    clear(logPre);
    if (logCtl) logCtl.abort();
    if (logTimer) clearTimeout(logTimer);
    loadLog();
  };

  const currentRow = () => (runsData ? runsData.runs.find((/** @type {any} */ x) => x.name === ts.run) : null);

  const renderLogHead = () => {
    const r = currentRow();
    // rebuilt only when it changes: the 2 s poll must not close the report menu or move a button under the mouse
    const sig = r ? [r.name, r.status, r.group, r.export_run, r.plan, (r.report_files || []).join('|'), (r.captures || []).join('|')].join(';') : '';
    if (logHead.dataset.sig === sig && logHead.childNodes.length) return;
    logHead.dataset.sig = sig;
    clear(logHead);
    if (!r) { logHead.append(h('span', { class: 'lc-why' }, 'select a run')); return; }
    const si = statusInfo(r.status);
    put(logHead, badge(si.label, si.kind), h('span', { class: 'mono lc-runname' }, ` ${r.name}`),
      r.group ? h('span', { class: 'lc-why' }, ` · group ${r.group}`) : null,
      r.plan ? h('span', { class: 'lc-why', title: 'what the capture will process' }, ` · plan: ${r.plan}`) : null,
      r.export_run ? h('button', { class: 'btn btn-sm', onclick: () => openRun(r.export_run, r.opens) }, `Open ${r.export_run} in ${tabName(r.opens)}`) : null,
      (r.captures || []).length ? h('select', { class: 'select', title: 'captures of this validation run: open one in the workbench (Detections, FP Backtrace, ...)', onchange: (/** @type {Event} */ e) => {
        const c = /** @type {HTMLSelectElement} */ (e.target).value;
        /** @type {HTMLSelectElement} */ (e.target).value = '';
        if (c) openCapture(r, c);
      } }, h('option', { value: '' }, `open a capture (${r.captures.length})…`), r.captures.map((/** @type {string} */ c) => h('option', { value: c }, c))) : null,
      (r.report_files || []).length ? h('select', { class: 'select', title: 'validation report files', onchange: (/** @type {Event} */ e) => {
        const p = /** @type {HTMLSelectElement} */ (e.target).value;
        if (p) window.open(api.url('file', { run: r.name, path: p }), '_blank', 'noopener');
        /** @type {HTMLSelectElement} */ (e.target).value = '';
      } }, h('option', { value: '' }, `report (${r.report_files.length} files)…`), r.report_files.map((/** @type {string} */ f) => h('option', { value: f }, f))) : null);
  };

  /** @param {string} text */
  const appendLines = (text) => {
    if (!text) return;
    const frag = document.createDocumentFragment();
    for (const line of text.split('\n')) {
      if (line === '') continue;
      const k = logLineKind(line);
      frag.append(h('span', { class: k ? `ll ll-${k}` : 'll' }, line), '\n');
    }
    logPre.append(frag);
    while (logPre.childNodes.length > MAX_LOG_LINES * 2) { logPre.removeChild(/** @type {Node} */ (logPre.firstChild)); }
    if (ts.follow) logPre.scrollTop = logPre.scrollHeight;
  };

  const loadLog = async () => {
    if (disposed || !logRun) return;
    const run = logRun;
    logCtl = new AbortController();
    try {
      const r = await api.log(run, logOffset, { signal: logCtl.signal });
      if (disposed || run !== logRun) return;
      if (r.truncated) appendLines('… (older lines not shown)');
      appendLines(r.text);
      logOffset = r.offset;
    } catch (err) {
      if (/** @type {any} */ (err).name === 'AbortError') return;
      if (run === logRun && !logPre.childNodes.length) logPre.append(h('span', { class: 'll ll-err' }, String(/** @type {any} */ (err).message)));
    }
    const row = currentRow();
    const live = !row || statusInfo(row.status).live;
    if (!disposed && run === logRun) logTimer = setTimeout(loadLog, live ? LOG_POLL_MS : LOG_POLL_MS * 5);
  };

  // ------------------------------------------------------------------ processes
  const loadProcesses = async () => {
    procPre.textContent = 'loading…';
    try {
      const r = await api.processes();
      procPre.textContent = r.text || '(no output)';
    } catch (err) {
      procPre.textContent = String(/** @type {any} */ (err).message);
    }
  };

  const stopStale = async () => {
    if (!confirm('Stop every process group marked STALE (leftovers with no real work running)?')) return;
    procPre.textContent = 'stopping stale groups…';
    try {
      const r = await api.stopStale();
      procPre.textContent = r.text || '(no output)';
      toast('stale leftovers stopped');
    } catch (err) {
      procPre.textContent = String(/** @type {any} */ (err).message);
    }
  };

  loadCatalog();
  loadRuns();

  return {
    unmount() {
      disposed = true;
      if (runsTimer) clearTimeout(runsTimer);
      if (logTimer) clearTimeout(logTimer);
      if (logCtl) logCtl.abort();
    },
  };
}
