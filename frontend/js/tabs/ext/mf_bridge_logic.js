// @ts-check
/**
 * Pure logic of the Model Forensic bridge tab (mf_bridge.js, features/mf_bridge.md): run id check, status and job wording, table rows and the hand-over
 * to Run Control. Run Control has no field for a composed config file (its Config is a name from config_collection.py), so only the checkpoint goes
 * into its form; the config paths are shown for the user.
 */

/** Same rule as the backend (mf_bridge/runs.py): at most 128 characters, optionally "<workspace>:" first, letters digits _ . - */
export const RUN_ID_RE = /^(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,63}:)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;

export const PROFILES = [
  { value: 'both', label: 'Checkpoint and composed configs', title: 'Both downloads, one after the other (what a recompute needs)' },
  { value: 'checkpoint_only', label: 'Checkpoint only', title: 'Model weights (*.ckpt): large' },
  { value: 'configs', label: 'Composed configs only', title: 'composed_config.yaml of the training and the evaluation' },
];

/** Run Control's command and field that take the checkpoint (launcher.py: "Evaluate a checkpoint"). */
export const LAUNCHER_COMMAND = 'eval_capture';
export const LAUNCHER_CHECKPOINT_PARAM = 'EVAL_CHECKPOINT_PATH';

/** '' when the run id is acceptable, else what is wrong. @param {any} v */
export function runIdProblem(v) {
  const s = typeof v === 'string' ? v.trim() : '';
  if (!s) return 'Enter the run id (Azure ML job name).';
  if (!RUN_ID_RE.test(s)) return 'A run id has letters, digits, _ . - only (optionally <workspace>:<run id>), at most 128 characters.';
  return '';
}

/** @param {any} s seconds */
export function elapsedText(s) {
  const n = Math.max(0, Math.floor(Number(s) || 0));
  if (n < 60) return `${n} s`;
  if (n < 3600) return `${Math.floor(n / 60)} min ${String(n % 60).padStart(2, '0')} s`;
  return `${Math.floor(n / 3600)} h ${String(Math.floor((n % 3600) / 60)).padStart(2, '0')} min`;
}

/** @param {any} n bytes */
export function sizeText(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v < 0) return '—';
  const units = ['B', 'kB', 'MB', 'GB', 'TB'];
  let x = v;
  let i = 0;
  while (x >= 1000 && i < units.length - 1) { x /= 1000; i++; }
  return `${i === 0 ? x : x.toFixed(x >= 100 ? 0 : 1)} ${units[i]}`;
}

/**
 * The status card: one headline and detail lines.
 * @param {any} st the status route's answer
 * @returns {{kind: string, headline: string, lines: string[], usable: boolean}}
 */
export function statusView(st) {
  if (!st || typeof st !== 'object') return { kind: 'warn', headline: 'Model Forensic: no answer from the backend.', lines: [], usable: false };
  if (st.enabled === false) return { kind: 'warn', headline: 'Model Forensic is switched off.', lines: ['Switch it on in Settings (Model Forensic bridge, group Advanced), then reload the page.'], usable: false };
  if (!st.available) {
    return { kind: 'warn', headline: 'Model Forensic not found.', lines: [String(st.reason || 'no reason given'),
      'Choose the Model Forensic folder in Setup below (no terminal or environment variable needed).'], usable: false };
  }
  /** @type {string[]} */ const lines = [`Folder: ${st.path} (${st.source})`, `Download folder: ${st.cache_dir} (${st.cache_source})`];
  lines.push(st.runnable ? `Command: ${(st.command || []).join(' ')} (${st.command_source})` : `Cannot be started: ${st.reason}`);
  lines.push(`Time limit per download: ${elapsedText(st.timeout_s)}. Azure sign-in is done in Model Forensic itself (az login / its own settings).`);
  return { kind: st.runnable ? 'tp' : 'warn', headline: `Model Forensic ${st.version || '(version unknown)'} found.`, lines, usable: !!st.runnable };
}

/** A download process of an earlier backend that is still running (blocks a new download until it ends or is killed), or ''. @param {any} st */
export function orphanView(st) {
  const o = st && st.orphan;
  const u = st && st.orphan_unverified;
  if (!o && u) return `A download may still be running (process ${u.pid}${u.run ? `, ${u.run}` : ''}); it could not be verified, so check it yourself (Windows: Task Manager or "taskkill /F /T /PID ${u.pid}"; Linux: "kill ${u.pid}"). It does not block a new download.`;
  if (!o) return '';
  return `A download of ${o.run || 'a run'} (process ${o.pid}) from an earlier backend is still running. A new download waits until it ends or you kill it.`;
}

/** @type {Record<string, string>} */
const STATE_TEXT = { queued: 'queued', running: 'downloading', done: 'finished', failed: 'failed', cancelled: 'cancelled', timeout: 'stopped: time limit' };

/**
 * One line for a job and what the buttons may do.
 * @param {any} job
 * @returns {{kind: string, text: string, active: boolean, error: string}}
 */
export function jobView(job) {
  if (!job) return { kind: 'neutral', text: '', active: false, error: '' };
  const active = !job.finished;
  const step = job.steps && job.steps.length > 1 ? ` (step ${Math.max(1, job.step || 1)} of ${job.steps.length}: ${job.steps[Math.max(0, (job.step || 1) - 1)]})` : '';
  const kind = job.state === 'done' ? 'tp' : job.state === 'running' || job.state === 'queued' ? 'neutral' : job.state === 'cancelled' ? 'warn' : 'fp';
  const sum = job.summary && job.summary.files !== undefined ? `, ${job.summary.files} file(s), ${job.summary.cached || 0} already cached` : '';
  return { kind, text: `${job.run}: ${STATE_TEXT[job.state] || job.state}${active ? step : ''}, ${elapsedText(job.elapsed_s)}${sum}`, active, error: job.error || '' };
}

/** The log as one text (the last lines). @param {any} job */
export function logText(job) {
  if (!job || !Array.isArray(job.log)) return '';
  const more = job.log_total > job.log.length ? `... ${job.log_total - job.log.length} earlier line(s) not shown\n` : '';
  return more + job.log.join('\n');
}

/** Table rows of the downloaded runs. @param {any} doc the runs route's answer */
export function runRows(doc) {
  const runs = doc && Array.isArray(doc.runs) ? doc.runs : [];
  return runs.map((/** @type {any} */ r) => ({
    run: String(r.run),
    checkpoint: r.checkpoint ? `${String(r.checkpoint.rel_path).split('/').pop()} (${sizeText(r.checkpoint.size)})` : 'none',
    checkpointPath: r.checkpoint ? String(r.checkpoint.path) : '',
    configs: (r.configs || []).map((/** @type {any} */ c) => ({ name: String(c.name), path: String(c.path) })),
    updated: String(r.updated_at || '').slice(0, 16).replace('T', ' '),
    canUse: !!r.checkpoint,
  }));
}

/**
 * Put a resolved run into Run Control's form (the launcher tab's remembered state: the command and its values; "touched" keeps the automatic
 * Recent setup from overwriting it). Returns what was done, in words.
 * @param {Record<string, any>} launcherState ctx.tabState('launcher') @param {any} resolved the resolve route's answer
 * @returns {{ok: boolean, message: string}}
 */
export function applyToLauncher(launcherState, resolved) {
  const ck = resolved && resolved.checkpoint;
  if (!ck || typeof ck.path !== 'string' || !ck.path) return { ok: false, message: 'This run has no checkpoint to use.' };
  launcherState.command = LAUNCHER_COMMAND;
  launcherState.values = launcherState.values || {};
  launcherState.touched = launcherState.touched || {};
  launcherState.values[LAUNCHER_COMMAND] = { ...(launcherState.values[LAUNCHER_COMMAND] || {}), [LAUNCHER_CHECKPOINT_PARAM]: ck.path };
  launcherState.touched[LAUNCHER_COMMAND] = true;
  const cfg = (resolved.configs || []).length ? ` Its composed config (${resolved.configs.map((/** @type {any} */ c) => c.name).join(', ')}) is shown in the Model Forensic tab: pick the matching config name in Run Control.` : '';
  return { ok: true, message: `Checkpoint of ${resolved.run} put into "Evaluate a checkpoint".${cfg}` };
}


/** The launch gate: setup and downloads are off while the backend listens on a non-loopback address. '' when allowed. @param {any} st the status answer */
export function lanView(st) {
  if (!st || st.launch_allowed !== false) return '';
  return `Setup and downloads are switched off: the workbench listens on ${st.bind_host || 'a non-loopback address'}, so any machine that can reach it could start programs. `
    + 'This needs the shell once: restart the backend bound to 127.0.0.1 and reach it through an SSH tunnel, or start it with GTWB_ALLOW_LAUNCH=1 if you trust the network.';
}

/** The program the owner has to confirm before anything is run, '' when nothing is pending. @param {any} st the status answer */
export function confirmNeeded(st) {
  return st && st.needs_confirm === true && st.confirmed !== true && st.program ? String(st.program) : '';
}

/** The download folder named in a "set mf.cache_dir to <folder>" error of a finished download, else ''. @param {any} error */
export function cacheFixFromError(error) {
  const m = /set mf\.cache_dir to (.+?)\s*$/.exec(typeof error === 'string' ? error : '');
  return m ? m[1] : '';
}

/** The exit code of a finished job: its own field, else the one named in "exited with code N". @param {any} job */
export function exitCodeOf(job) {
  if (job && Number.isInteger(job.exit_code)) return job.exit_code;
  const m = /exited with code (\d+)/.exec(String(job && job.error || ''));
  return m ? Number(m[1]) : null;
}

/** The last non-empty lines of a job's log, for showing under a failure. @param {any} job @param {number} [n] */
export function logTail(job, n = 8) {
  const lines = job && Array.isArray(job.log) ? job.log.map((/** @type {any} */ x) => String(x)).filter((/** @type {string} */ x) => x.trim()) : [];
  return lines.slice(-n).join('\n');
}

/** The log line that says why a program did not start: the first one naming a missing file / interpreter or a permission problem, else the last line. @param {any} job */
export function relevantLine(job) {
  const lines = logTail(job, 400).split('\n').filter(Boolean);
  const hit = lines.find((l) => /No such file|not found|Permission denied|bad interpreter|cannot execute|not executable/i.test(l));
  return (hit || lines[lines.length - 1] || '').slice(0, 200);
}

/**
 * What an exit code of the shell means: 127 = the program or its interpreter was not found, 126 = found but not executable. '' for others.
 * @param {number | null} code @param {string} firstLine the first log line
 */
export function exitCodeText(code, firstLine) {
  if (code === 127) return `The program or its Python interpreter could not be started${firstLine ? `: ${firstLine}` : ''}; pick another environment above.`;
  if (code === 126) return 'The program is not executable (permissions, or a script whose interpreter cannot be run); pick another environment above.';
  return '';
}

/**
 * What to do about a failed job, with the button that fixes it from the GUI where there is one.
 * @param {any} job
 * @returns {{kind: string, text: string, path: string, tail?: string}} kind: '' | cache | files | auth | timeout | start | env
 */
export function failureHint(job) {
  if (!job || !job.finished || job.state === 'done' || job.state === 'cancelled') return { kind: '', text: '', path: '' };
  const err = String(job.error || '');
  const code = exitCodeOf(job);
  const envText = exitCodeText(code, relevantLine(job));
  if (envText) return { kind: 'env', text: envText, path: '', tail: logTail(job) };
  const path = cacheFixFromError(err);
  if (path) return { kind: 'cache', text: `Model Forensic saved the files in ${path}, not where the bridge looks.`, path };
  if (/files cannot be found|no checkpoint in Model Forensic|no composed_config/.test(err)) {
    return { kind: 'files', text: 'The bridge may be looking in another download folder than Model Forensic writes to. Check the download folder in Setup.', path: '' };
  }
  if (job.state === 'timeout') return { kind: 'timeout', text: 'The time limit was reached. Raise "Download time limit" in Settings and download again: it resumes.', path: '' };
  if (/could not start Model Forensic/.test(err)) return { kind: 'start', text: 'The program cannot be started. Pick another command in Setup and press Test.', path: '' };
  const log = Array.isArray(job.log) ? job.log.join('\n') : '';
  if (/(authenticat|credential|az login|not logged in|unauthori[sz]ed|\b401\b|\b403\b|AADSTS)/i.test(`${err}\n${log}`)) {
    return { kind: 'auth', text: 'Azure sign-in looks missing or expired. This one needs a shell: run "az login" in the terminal where the Model Forensic environment is active, then press "Check Azure sign-in".', path: '' };
  }
  return { kind: '', text: '', path: '' };
}

/** One line per place the folder was looked up. @param {any} setup the setup answer */
export function locationLines(setup) {
  const rows = setup && Array.isArray(setup.locations) ? setup.locations : [];
  return rows.map((/** @type {any} */ r) => ({
    text: `${r.what}: ${r.value ? r.value : '(not set)'}`,
    state: r.used ? 'used' : r.overridden ? 'ignored (a higher one is set)' : r.state,
    kind: r.used ? 'tp' : r.state === 'not an MF folder' ? 'fp' : 'neutral',
  }));
}

/** A note when an environment variable overrides what the GUI wrote. @param {any} setup */
export function shadowText(setup) {
  const sh = setup && setup.shadowed ? Object.entries(setup.shadowed) : [];
  return sh.map(([k, v]) => `The environment variable ${v} overrides the ${k.replace('_', ' ')} chosen here: unset it where the backend runs for this choice to take effect.`);
}

/** Candidate rows for the command list. @param {any} setup */
export function commandRows(setup) {
  const c = setup && Array.isArray(setup.candidates) ? setup.candidates : [];
  return c.map((/** @type {any} */ x) => ({ id: String(x.id), label: String(x.label), program: String(x.program), exists: !!x.exists, selected: !!x.selected,
    broken: String(x.broken || ''), venv: String(x.venv || '') }));
}

/** @param {any} t the setup/test answer */
export function testView(t) {
  if (!t) return { kind: 'neutral', text: '' };
  if (t.timed_out) return { kind: 'fp', text: `No answer within ${t.elapsed_s} s: the program hangs or is very slow to start.` };
  return t.ok ? { kind: 'tp', text: `Starts fine (${t.elapsed_s} s).` } : { kind: 'fp', text: `Failed (exit code ${t.exit_code === null || t.exit_code === undefined ? 'none' : t.exit_code}). Read the output below; "model_forensic" import errors mean its environment is not installed (create it once in a terminal, see its README).` };
}
