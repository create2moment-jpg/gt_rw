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
  if (!st.available) {
    return { kind: 'warn', headline: 'Model Forensic not found.', lines: [String(st.reason || 'no reason given'),
      'Set mf.path (Settings), the environment variable GTDEBUG_MF_PATH, or put model_forensic_pipeline_v2 next to this workspace.'], usable: false };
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
  if (!o && u) return `A download may still be running (process ${u.pid}${u.run ? `, ${u.run}` : ''}); it could not be verified, so check it yourself. It does not block a new download.`;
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
