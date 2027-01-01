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
  if (!o && u) return `A ${u.kind || 'download'} may still be running (process ${u.pid}${u.run ? `, ${u.run}` : ''}); it could not be verified, so check it yourself (Windows: Task Manager or "taskkill /F /T /PID ${u.pid}"; Linux: "kill ${u.pid}"). It does not block a new download.`;
  if (!o) return '';
  return `A ${o.kind || 'download'} of ${o.run || 'a run'} (process ${o.pid}) from an earlier backend is still running. A new download waits until it ends or you kill it.`;
}

/** @type {Record<string, string>} */
const STATE_TEXT = { queued: 'queued', running: 'downloading', done: 'finished', failed: 'failed', cancelled: 'cancelled', timeout: 'stopped: time limit' };
/** @type {Record<string, string>} what a running job of each kind is doing */
const RUNNING_TEXT = { export: 'exporting', list: 'listing files', plan: 'measuring the download', sync: 'updating the run index from Azure ML', doctor: 'checking', doctor_live: 'checking the Azure sign-in' };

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
  const first = job.steps && job.steps[0];
  const what = job.state === 'running' && RUNNING_TEXT[first] ? RUNNING_TEXT[first] : STATE_TEXT[job.state] || job.state;
  return { kind, text: `${job.run}: ${what}${active ? step : ''}, ${elapsedText(job.elapsed_s)}${sum}`, active, error: job.error || '' };
}

/** The log as one text (the last lines). @param {any} job */
export function logText(job) {
  if (!job || !Array.isArray(job.log)) return '';
  const more = job.log_total > job.log.length ? `... ${job.log_total - job.log.length} earlier line(s) not shown\n` : '';
  return more + job.log.join('\n');
}

const STAGE_CONTENT = ['stage_output', 'user_logs', 'outputs', 'summaries'];

/**
 * epoch, step, stage and file name of a checkpoint path (``epoch=N-step=M.ckpt``; ``stages/<stage>/...``): the same reading as the backend (runs.py).
 * @param {string} relPath
 * @returns {{name: string, epoch: number | null, step: number | null, stage: string}}
 */
export function parseCkptName(relPath) {
  const parts = String(relPath || '').replace(/\\/g, '/').split('/');
  const name = parts[parts.length - 1] || '';
  const e = /epoch=(\d+)/.exec(name);
  const s = /step=(\d+)/.exec(name);
  return { name, epoch: e ? Number(e[1]) : null, step: s ? Number(s[1]) : null, stage: parts.length > 2 && parts[0] === 'stages' ? parts[1] : parts.length > 2 && !STAGE_CONTENT.includes(parts[0]) && STAGE_CONTENT.includes(parts[1]) ? parts[0] : '' };
}

/**
 * The checkpoints of a downloaded run as picker rows, ``last.ckpt`` first, then the highest step, then the highest epoch, then the newest file.
 * Uses the backend's list (``checkpoints``), else the single ``checkpoint``.
 * @param {any} run one entry of the runs route / the resolve answer
 */
export function ckptList(run) {
  const raw = run && Array.isArray(run.checkpoints) && run.checkpoints.length ? run.checkpoints : run && run.checkpoint ? [run.checkpoint] : [];
  const rows = raw.map((/** @type {any} */ c) => {
    const p = parseCkptName(String(c.rel_path || c.path || ''));
    return { path: String(c.path), run_path: c.run_path ? String(c.run_path) : '', rel: String(c.rel_path || ''), name: p.name, epoch: Number.isInteger(c.epoch) ? c.epoch : p.epoch, step: Number.isInteger(c.step) ? c.step : p.step,
      stage: typeof c.stage === 'string' ? c.stage : p.stage, size: Number(c.size) || 0, mtime: Number(c.mtime) || 0 };
  });
  const key = (/** @type {any} */ c) => [c.name === 'last.ckpt' ? 0 : 1, String(c.stage || '').toLowerCase() === 'train' ? 0 : 1, -(c.step ?? -1), -(c.epoch ?? -1), -c.mtime, c.rel];
  return rows.sort((/** @type {any} */ a, /** @type {any} */ b) => {
    const x = key(a);
    const y = key(b);
    for (let i = 0; i < x.length; i++) { if (x[i] < y[i]) return -1; if (x[i] > y[i]) return 1; }
    return 0;
  });
}

/** The checkpoint to use: the one chosen before when it is still listed, else ``last.ckpt``, else the highest step (the first of ckptList). @param {any[]} list @param {string} [saved] */
export function pickCheckpoint(list, saved) {
  return list.find((c) => c.path === saved) || list[0] || null;
}

/** One line for a picker option: "epoch 2 · step 300 (1.2 GB, 2026-12-20 10:00)" or "last.ckpt (...)". @param {any} c a ckptList row */
export function ckptLabel(c) {
  const what = c.name === 'last.ckpt' ? 'last.ckpt (latest save)' : c.epoch !== null || c.step !== null ? [c.epoch !== null ? `epoch ${c.epoch}` : '', c.step !== null ? `step ${c.step}` : ''].filter(Boolean).join(' · ') : c.name;
  const when = c.mtime ? `, ${new Date(c.mtime * 1000).toISOString().slice(0, 16).replace('T', ' ')}` : '';
  return `${what}${c.stage ? ` [${c.stage}]` : ''} (${sizeText(c.size)}${when})`;
}

/**
 * A failed download with files that did not arrive: what to run again (MF skips the files already cached). null otherwise. A download of chosen
 * files comes back with its ``paths`` (the backend still holds the list they came from).
 * @param {any} job @returns {{run: string, profile: string, paths?: string[]} | null}
 */
export function retryTarget(job) {
  if (!job || !job.finished || job.state !== 'failed') return null;
  const steps = Array.isArray(job.steps) ? job.steps : [];
  if (steps.some((/** @type {string} */ s) => s === 'plan' || s === 'list' || s.startsWith('doctor'))) return null;
  if (!(job.summary && Number(job.summary.failed) > 0)) return null;
  if (steps[0] === 'paths') return Array.isArray(job.paths) && job.paths.length ? { run: String(job.run), profile: 'paths', paths: job.paths.map(String) } : null;
  return PROFILES.some((p) => p.value === job.profile) ? { run: String(job.run), profile: String(job.profile) } : null;
}

/** The most files one "Download selected" may ask for (the backend enforces the same). */
export const MAX_FILE_PICKS = 50;

/** @param {any} a @param {any} b ``last.ckpt`` first, then the highest step, then the highest epoch, then the path */
function ckptOrder(a, b) {
  const key = (/** @type {any} */ f) => { const p = parseCkptName(f.path); return [p.name === 'last.ckpt' ? 0 : 1, -(p.step ?? -1), -(p.epoch ?? -1), f.path]; };
  const x = key(a);
  const y = key(b);
  for (let i = 0; i < x.length; i++) { if (x[i] < y[i]) return -1; if (x[i] > y[i]) return 1; }
  return 0;
}

/**
 * The remote files of a run (the list route's ``files``) grouped by stage, in the order the stages came: checkpoints (``last.ckpt`` first, then the
 * highest step), composed configs and everything else.
 * @param {any[]} files @returns {{stage: string, checkpoints: any[], configs: any[], others: any[]}[]}
 */
export function fileGroups(files) {
  /** @type {Map<string, {stage: string, checkpoints: any[], configs: any[], others: any[]}>} */
  const by = new Map();
  for (const f of Array.isArray(files) ? files : []) {
    const stage = String(f.stage || '');
    let g = by.get(stage);
    if (!g) { g = { stage, checkpoints: [], configs: [], others: [] }; by.set(stage, g); }
    const name = parseCkptName(String(f.path)).name;
    (name.endsWith('.ckpt') ? g.checkpoints : name === 'composed_config.yaml' ? g.configs : g.others).push(f);
  }
  const groups = [...by.values()];
  for (const g of groups) g.checkpoints.sort(ckptOrder);
  return groups;
}

/** Is this the config of a step itself: ``.../summaries/<folder>/composed_config.yaml``? @param {any} f */
const directConfig = (f) => /(^|\/)summaries\/[^/]+\/composed_config\.yaml$/.test(String(f.path).replace(/\\/g, '/'));
/** The summaries folder a config lies in ("train", "evaluate_torch_offline"), else ''. @param {any} f */
const summaryFolder = (f) => { const p = String(f.path).replace(/\\/g, '/').split('/'); return p.length > 1 ? p[p.length - 2] : ''; };
/** The run id part of a file address ``<run id>::<path>``, '' when there is none. @param {any} f */
const refRun = (f) => { const r = String(f.ref || ''); const i = r.indexOf('::'); return i > 0 ? r.slice(0, i) : ''; };

/** Is a config of this summaries folder the kind this stage writes ("train" in "pretrain" and "train_finetune", "evaluate_torch_offline" in "evaluate_torch")? @param {any} f */
const ownKind = (f) => { const k = summaryFolder(f).split('_')[0].slice(0, 4).toLowerCase(); return !!k && String(f.stage || '').toLowerCase().includes(k); };

/**
 * The composed configs a run really has, apart from the copies its listing repeats. Within a stage the config directly in
 * ``.../summaries/<folder>/composed_config.yaml`` is preferred. The same path in several stages is a copy where the folder belongs to another
 * stage (the training config in the evaluation), or where the stage also has a config of its own. "pretrain" and "train_finetune" both write
 * summaries/train: both are real. The same stage and path under another run id (the text before ``::`` in ``ref``) is a repeated step: both are real.
 * Nothing is dropped: ``others`` stays reachable under "All files".
 * @param {any[]} files the list route's ``files`` @returns {{main: any[], others: any[]}}
 */
export function mainConfigs(files) {
  /** @type {any[]} */ const main = [];
  /** @type {any[]} */ const others = [];
  /** @type {Set<string>} */ const earlier = new Set();
  const groups = fileGroups(files);
  for (const g of groups) {
    const elsewhere = (/** @type {any} */ f) => groups.flatMap((x) => (x === g ? [] : x.configs.filter((c) => c.path === f.path)));
    const direct = g.configs.filter(directConfig);
    const pool = direct.length ? direct : g.configs;
    const hasOwn = pool.some((f) => ownKind(f) && !elsewhere(f).length);
    const copy = (/** @type {any} */ f) => {
      const twins = elsewhere(f);
      if (!twins.length) return false;
      if (ownKind(f)) return hasOwn && twins.some(ownKind);
      return hasOwn || twins.some(ownKind) || earlier.has(String(f.path));
    };
    for (const f of g.configs) (pool.includes(f) && !copy(f) ? main : others).push(f);
    for (const f of g.configs) earlier.add(String(f.path));
  }
  return { main, others };
}

/**
 * The name of a config in the "Configs" list: its stage, and what tells it from the other configs of that stage when there are several (the
 * summaries folder, else the last 6 characters of the run id).
 * @param {any} f @param {any[]} main ``mainConfigs(files).main`` @returns {string}
 */
export function configLabel(f, main) {
  const stage = String(f.stage || '');
  const same = main.filter((x) => String(x.stage || '') === stage);
  let extra = '';
  if (same.length > 1) {
    const folders = new Set(same.map(summaryFolder));
    extra = folders.size === same.length ? summaryFolder(f) : [folders.size > 1 ? summaryFolder(f) : '', refRun(f).slice(-6)].filter(Boolean).join(' · ');
  }
  return `${[stage, extra].filter(Boolean).join(' · ')}${stage || extra ? ' · ' : ''}composed_config.yaml`;
}

/**
 * The downloaded configs of a run by the same rule as ``mainConfigs`` (several downloaded stages can each hold a copy): ``main`` with a ``label``
 * that tells two configs of the same name apart by their stage, and the copies in ``others``.
 * @param {any[]} configs the runs route's ``configs`` @returns {{main: {name: string, label: string, path: string}[], others: {name: string, label: string, path: string}[]}}
 */
export function localConfigs(configs) {
  const rows = (Array.isArray(configs) ? configs : []).map((/** @type {any} */ c) => {
    const rel = String(c.rel_path || '').replace(/\\/g, '/');
    const stage = typeof c.stage === 'string' && c.stage ? c.stage : parseCkptName(rel).stage;
    const inStage = stage && rel.startsWith(`stages/${stage}/`) ? rel.slice(stage.length + 8) : stage && rel.startsWith(`${stage}/`) ? rel.slice(stage.length + 1) : rel;
    return { c, f: { path: inStage || `${c.name}/composed_config.yaml`, stage, ref: '' } };
  });
  const split = mainConfigs(rows.map((r) => r.f));
  const out = (/** @type {any[]} */ fs) => fs.map((f) => {
    const r = /** @type {{c: any, f: any}} */ (rows.find((x) => x.f === f));
    const twice = split.main.filter((x) => (rows.find((y) => y.f === x) || r).c.name === r.c.name).length > 1;
    return { name: String(r.c.name), label: twice && f.stage ? `${r.c.name} (${f.stage})` : String(r.c.name), path: String(r.c.run_path || r.c.path) };
  });
  return { main: out(split.main), others: out(split.others) };
}

/**
 * What a recompute needs, preselected: ``last.ckpt`` (else the highest step) of the training stage and that stage's ``composed_config.yaml``.
 * @param {any[]} files @returns {{refs: string[], note: string}}
 */
export function defaultFileSelection(files) {
  const groups = fileGroups(files);
  const train = (/** @type {any} */ g) => /train/i.test(g.stage);
  const withCk = groups.filter((g) => g.checkpoints.length);
  const g = withCk.find(train) || withCk[0];
  /** @type {string[]} */ const refs = [];
  /** @type {string[]} */ const said = [];
  if (g) {
    const ck = g.checkpoints[0];
    refs.push(String(ck.ref));
    said.push(parseCkptName(ck.path).name === 'last.ckpt' ? 'last.ckpt' : `${parseCkptName(ck.path).name} (no last.ckpt)`);
  }
  const main = mainConfigs(files).main;                                    // never a copy that another stage repeats
  const of = (/** @type {any} */ x) => main.filter((f) => String(f.stage || '') === x.stage);
  const cg = groups.find((x) => of(x).length && train(x)) || (g && of(g).length ? g : null);
  const cfg = cg ? of(cg).find((/** @type {any} */ f) => /\/train\//.test(`/${f.path}`)) || of(cg)[0] : null;
  if (cfg) { refs.push(String(cfg.ref)); said.push('the training composed_config.yaml'); }
  return { refs, note: refs.length ? `Preselected: ${said.join(' and ')} (a recompute needs both).` : 'No checkpoint or composed config in this run: tick what you want.' };
}

/**
 * The checkpoint (file name and stage) among the ticked refs of a list, to place in the checkpoint folder after the download: the first ``.ckpt``.
 * @param {any[]} files the list's files @param {string[]} refs @returns {{name: string, stage: string} | null}
 */
export function wantedCkpt(files, refs) {
  const f = (Array.isArray(files) ? files : []).find((x) => refs.includes(x.ref) && String(x.path).endsWith('.ckpt'));
  return f ? { name: parseCkptName(f.path).name, stage: String(f.stage || '') } : null;
}

/**
 * Which downloaded checkpoint of a finished download job to export: the listed one with that name and stage, else the best one.
 * @param {any} result the job's result (the run's resolve answer) @param {{name: string, stage: string}} want @returns {string} its path, or ''
 */
export function ckptToExport(result, want) {
  const list = ckptList(result);
  const hit = list.find((c) => c.name === want.name && c.stage === want.stage) || list.find((c) => c.name === want.name) || list[0];
  return hit ? hit.path : '';
}

/** @param {any} n bytes or null @returns {string} */
export function sizeOf(n) { return n === null || n === undefined ? 'size unknown' : sizeText(n); }

/** One line for a file row: name, stage detail, size and a cached mark. @param {any} f */
export function fileLabel(f) {
  const p = parseCkptName(String(f.path));
  const what = p.name === 'last.ckpt' ? 'last.ckpt (latest save)' : p.epoch !== null || p.step !== null ? [p.epoch !== null ? `epoch ${p.epoch}` : '', p.step !== null ? `step ${p.step}` : ''].filter(Boolean).join(' · ') : String(f.path);
  return `${what} (${f.size === null || f.size === undefined ? 'size unknown' : sizeText(f.size)})${f.cached ? ' - already downloaded' : ''}`;
}

/** "3 files, 94 MB" for the ticked files. @param {any[]} files @param {Iterable<string>} refs */
export function pickedSummary(files, refs) {
  const want = new Set(refs);
  const hit = (Array.isArray(files) ? files : []).filter((f) => want.has(f.ref));
  const known = hit.filter((f) => f.size !== null && f.size !== undefined);
  const bytes = known.reduce((s, f) => s + Number(f.size), 0);
  return `${hit.length} file(s)${known.length ? `, ${sizeText(bytes)}` : ''}${known.length < hit.length ? ' (+ unknown size)' : ''}${hit.length && hit.every((f) => f.cached) ? ', all already downloaded' : ''}`;
}

/** Why the single-file buttons are off ('' when they work or it is not known yet). @param {any} st the status route's answer */
export function singleFileBlocked(st) {
  return st && st.single_file === false ? 'This Model Forensic has no single-file download; update it (needs `mf download --path`). Profiles keep working.' : '';
}

/** @param {string} a @param {string} b the same folder, ignoring slash direction, a trailing slash and (on Windows paths) case */
function sameFolder(a, b) {
  const n = (/** @type {string} */ x) => x.replace(/[\\/]+$/, '').replace(/\\/g, '/');
  const win = /^[A-Za-z]:/.test(a);
  return win ? n(a).toLowerCase() === n(b).toLowerCase() : n(a) === n(b);
}

/**
 * Empty "Downloaded runs": where Model Forensic last reported writing, when that is not the folder the tab lists.
 * @param {any} status @param {any} runsDoc @returns {{folder: string, text: string, clear: boolean} | null} the folder to offer (clear: drop the setting so MF's own is used)
 */
export function otherFolderHint(status, runsDoc) {
  const wrote = status && typeof status.mf_wrote_to === 'string' ? status.mf_wrote_to : '';
  const listed = runsDoc && typeof runsDoc.cache_dir === 'string' ? runsDoc.cache_dir : (status && status.cache_dir) || '';
  if (wrote && listed && !sameFolder(wrote, listed)) return { folder: wrote, text: `Model Forensic last reported writing to ${wrote}, but this tab lists ${listed}.`, clear: false };
  // a download folder was set by hand (often the checkpoint folder) and holds no runs/ tree, while MF's own folder does
  const own = status && typeof status.mf_default_dir === 'string' ? status.mf_default_dir : '';
  if (status && status.cache_explicit && status.cache_has_runs === false && status.mf_default_has_runs && own && listed && !sameFolder(own, listed)) {
    return { folder: own, text: `${listed} holds no Model Forensic runs/ folder, but Model Forensic's own folder ${own} does.`, clear: true };
  }
  return null;
}

/** The "What will it fetch?" answer as one line per profile: "checkpoint_only: 21 files, 2.0 GB (3 already cached)". @param {any} job a finished plan job */
export function planLines(job) {
  const rows = job && job.result && Array.isArray(job.result.plan) ? job.result.plan : [];
  const want = job && job.profile === 'both' ? ['checkpoint_only', 'configs'] : job ? [job.profile] : [];
  const shown = rows.filter((/** @type {any} */ r) => want.includes(r.profile));
  return (shown.length ? shown : rows).map((/** @type {any} */ r) => `${r.profile}: ${r.files} file(s), ${sizeText(r.bytes)}${r.unknown_size ? ` (+${r.unknown_size} of unknown size)` : ''}${r.cached ? `, ${r.cached} already cached` : ''}`);
}

/** One run is cut when "Use for recompute" has no explicit choice: pass no path, so the default of resolve (the full scan) is used. @param {Record<string, string>} choices @param {string} run */
export function chosenPath(choices, run) { return choices && choices[run] ? choices[run] : ''; }

/** Table rows of the downloaded runs. @param {any} doc the runs route's answer @param {Record<string, string>} [choices] run -> checkpoint path chosen before */
export function runRows(doc, choices = {}) {
  const runs = doc && Array.isArray(doc.runs) ? doc.runs : [];
  return runs.map((/** @type {any} */ r) => {
    const list = ckptList(r);
    const sel = pickCheckpoint(list, choices[String(r.run)]);
    return { ...rowOf(r), checkpoints: list, selected: sel ? sel.path : '', total: Math.max(list.length, Number(r.checkpoints_total) || 0),
      stages: (Array.isArray(r.stages) ? r.stages : []).map((/** @type {any} */ s) => ({ stage: String(s.stage), folder: String(s.folder) })),
      checkpoint: sel ? `${sel.name} (${sizeText(sel.size)})` : 'none', checkpointPath: sel ? sel.path : '', checkpointShown: sel ? String(sel.run_path || sel.path) : '' };
  });
}

/** @param {any} r */
function rowOf(r) {
  return {
    run: String(r.run),
    checkpoint: r.checkpoint ? `${String(r.checkpoint.rel_path).split('/').pop()} (${sizeText(r.checkpoint.size)})` : 'none',
    checkpointPath: r.checkpoint ? String(r.checkpoint.path) : '',
    checkpointShown: r.checkpoint ? String(r.checkpoint.run_path || r.checkpoint.path) : '',
    configs: localConfigs(r.configs).main,
    moreConfigs: localConfigs(r.configs).others,
    updated: String(r.updated_at || '').slice(0, 16).replace('T', ' '),
    canUse: !!r.checkpoint,
  };
}

/**
 * Put a resolved run into Run Control's form (the launcher tab's remembered state: the command and its values; "touched" keeps the automatic
 * Recent setup from overwriting it). Returns what was done, in words.
 * @param {Record<string, any>} launcherState ctx.tabState('launcher') @param {any} resolved the resolve route's answer
 * @param {string} [chosen] the checkpoint picked in the tab (must be one of the run's listed checkpoints; else the run's default)
 * @param {Target} [target] the command it is for (default: Evaluate a checkpoint)
 * @returns {{ok: boolean, message: string}}
 */
export function applyToLauncher(launcherState, resolved, chosen, target) {
  const listed = ckptList(resolved);
  const ck = chosen && listed.find((c) => c.path === chosen) ? { path: chosen } : resolved && resolved.checkpoint;
  if (!ck || typeof ck.path !== 'string' || !ck.path) return { ok: false, message: 'This run has no checkpoint to use.' };
  return putCheckpoint(launcherState, ck.path, resolved, target);
}

/**
 * The same hand-over for a path that is not in the run's list: the exported copy in the checkpoint folder.
 * @param {Record<string, any>} launcherState @param {string} path @param {any} resolved the run (name, configs) it belongs to
 */
export function applyPathToLauncher(launcherState, path, resolved) {
  if (typeof path !== 'string' || !path) return { ok: false, message: 'No exported checkpoint.' };
  return putCheckpoint(launcherState, path, resolved);
}

/** @typedef {{id: string, title: string, checkpoint: string, training: string, config?: string, name?: string, configs?: string[]}} Target  a command of Run Control; checkpoint, training, config, name (of the run): the names of its fields ('' = it has none); configs: the ones it offers */
/** @type {Target} */
const RECOMPUTE = { id: LAUNCHER_COMMAND, title: 'Evaluate a checkpoint', checkpoint: LAUNCHER_CHECKPOINT_PARAM, training: '', config: 'EVAL_CONFIG' };

/** The commands of Run Control that take a checkpoint. @param {any} catalog GET launcher/catalog @returns {Target[]} */
export function checkpointTargets(catalog) {
  return ((catalog && catalog.commands) || []).filter((/** @type {any} */ c) => !c.hidden).map((/** @type {any} */ c) => {
    const field = (/** @type {string} */ role) => String(((c.params || []).find((/** @type {any} */ p) => p.role === role) || {}).name || '');
    return { id: String(c.id), title: String(c.title), checkpoint: field('checkpoint'), training: field('training_run'), config: field('config'), name: field('run_name'),
      configs: ((c.params || []).find((/** @type {any} */ p) => p.role === 'config') || {}).choices || [] };
  }).filter((/** @type {Target} */ t) => t.checkpoint);
}

/** @param {Record<string, any>} launcherState @param {string} path @param {any} resolved @param {Target} [to] */
function putCheckpoint(launcherState, path, resolved, to = RECOMPUTE) {
  const ck = { path }, config = String(resolved.config_name || ''), list = to.configs || [];
  const fits = !!config && !!to.config && (!list.length || list.includes(config));
  const said = fits ? `The config it was trained with (${config}) is filled in too. The rest is as in the last start: look it over, then Start.`
    : config && to.config ? `It was trained with ${config}, which the chosen project folder does not have: switch the project to its branch, or choose a config that fits.`
      : to.config ? 'The config of its training is not known here: choose it, then Start.' : 'The rest is as in the last start: look it over, then Start.';
  launcherState.command = to.id;
  launcherState.values = launcherState.values || {};
  launcherState.touched = launcherState.touched || {};
  launcherState.values[to.id] = { ...(launcherState.values[to.id] || {}), [to.checkpoint]: ck.path, ...(to.training ? { [to.training]: String(resolved.run) } : {}),
    ...(fits && to.config ? { [to.config]: config } : {}), ...(fits && to.name ? { [to.name]: config } : {}) };
  launcherState.touched[to.id] = true;
  if (launcherState.undo) delete launcherState.undo[to.id];
  launcherState.recentNote = { ...(launcherState.recentNote || {}), [to.id]: { text: `Checkpoint ${String(ck.path).split(/[\\/]/).pop()} of ${resolved.run} is filled in. ${said}` } };
  return { ok: true, message: `Checkpoint ${String(ck.path).split(/[\\/]/).pop()} of ${resolved.run} put into "${to.title}". ${said}` };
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
  if (code === 127) return `The program or its Python interpreter could not be started${firstLine ? `: ${firstLine}` : ''}; choose another Python environment in Model Forensic's Setup.`;
  if (code === 126) return 'The program is not executable (permissions, or a script whose interpreter cannot be run); choose another Python environment in Model Forensic\'s Setup.';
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
  if (/could not start Model Forensic/.test(err)) return { kind: 'start', text: 'The program cannot be started. Choose another Python environment in Setup and press Test.', path: '' };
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

/** The run key a typed or picked id stands for: a downloaded run with that run id (bare id typed) wins, so its files are found. @param {string} id @param {any} runsDoc */
export function runKey(id, runsDoc) {
  const v = String(id || '').trim();
  if (!v || v.includes(':')) return v;
  const runs = runsDoc && Array.isArray(runsDoc.runs) ? runsDoc.runs : [];
  const hits = runs.filter((/** @type {any} */ r) => String(r.run_id) === v);
  return hits.length === 1 ? String(hits[0].run) : v;
}

/** Two keys name the same run: equal, or one is the bare run id of the other. @param {string} a @param {string} b */
export function sameRun(a, b) {
  const x = String(a || '');
  const y = String(b || '');
  if (!x || !y) return false;
  if (x === y) return true;
  const bare = (/** @type {string} */ k) => (k.includes(':') ? k.slice(k.indexOf(':') + 1) : k);
  return (!x.includes(':') || !y.includes(':')) && bare(x) === bare(y);
}

/**
 * The run list of the tab: the downloaded runs (filtered by the text) and the runs of Model Forensic's index, one row per run, a downloaded run
 * marked in both. A typed run id that is in neither list is offered as its own row ("open"), so any run can be reached.
 * @param {any} runsDoc the runs route's answer @param {any} searchDoc the search route's answer @param {string} text
 * @returns {{local: any[], remote: any[], open: string}}
 */
export function runList(runsDoc, searchDoc, text) {
  const q = String(text || '').trim().toLowerCase();
  const localRows = runRows(runsDoc).map((r) => ({ key: r.run, title: r.run.split(':').pop() || r.run, sub: r.run.includes(':') ? r.run.split(':')[0] : '', updated: r.updated,
    hasCkpt: r.canUse, hasCfg: r.configs.length > 0, ckpts: r.total, local: true }));
  const local = q ? localRows.filter((r) => r.key.toLowerCase().includes(q)) : localRows;
  const remoteRuns = searchDoc && Array.isArray(searchDoc.runs) ? searchDoc.runs : [];
  const remote = remoteRuns.map((/** @type {any} */ r) => {
    const here = localRows.find((l) => sameRun(l.key, String(r.run)));
    return { key: String(r.run), title: String(r.name || r.run_id), id: String(r.run_id), sub: [r.backend, r.experiment].filter(Boolean).join(' · '), status: String(r.status || ''),
      user: String(r.user || ''), created: String(r.created_at || '').slice(0, 10), metric: r.metric && Number.isFinite(r.metric.value) ? `${r.metric.name} ${Number(r.metric.value).toFixed(3)}` : '',
      local: !!here, hasCkpt: here ? here.hasCkpt : false, hasCfg: here ? here.hasCfg : false };
  });
  const typed = String(text || '').trim();
  const known = [...localRows, ...remote].some((r) => sameRun(r.key, typed));
  return { local, remote, open: typed && !runIdProblem(typed) && !known ? typed : '' };
}

// ------------------------------------------------------------------ page state, paths and the three Python environments (worklog/mf_page_design.md)

/** @typedef {'off' | 'no_folder' | 'no_program' | 'broken' | 'confirm' | 'ready' | 'unknown'} MfState */

/** @type {Record<string, {label: string, kind: string, text: string, fix: '' | 'setup' | 'settings' | 'confirm'}>} */
const STATES = {
  off: { label: 'off', kind: 'off', text: 'Model Forensic is switched off in Settings.', fix: 'settings' },
  no_folder: { label: 'not set up', kind: 'warn', text: 'Model Forensic was not found. Choose its folder.', fix: 'setup' },
  no_program: { label: 'not set up', kind: 'warn', text: 'No Python environment can start Model Forensic. Choose one.', fix: 'setup' },
  broken: { label: 'not working', kind: 'err', text: 'The chosen Python environment cannot start Model Forensic. Choose another one.', fix: 'setup' },
  confirm: { label: 'needs confirming', kind: 'warn', text: 'Confirm the program once before it may run.', fix: 'confirm' },
  ready: { label: 'ready', kind: 'ok', text: '', fix: '' },
  unknown: { label: 'no answer', kind: 'warn', text: 'No answer from the backend.', fix: '' },
};

/**
 * What the badge of the tab says: the backend's ``state`` (never ``available``); an older backend without it is read from its old fields.
 * @param {any} st the status answer
 * @returns {{state: MfState, label: string, kind: string, text: string, fix: '' | 'setup' | 'settings' | 'confirm', ready: boolean}}
 */
export function stateView(st) {
  /** @type {MfState} */ let state = 'unknown';
  if (st && typeof st === 'object') {
    if (typeof st.state === 'string' && st.state in STATES && st.state !== 'unknown') state = /** @type {MfState} */ (st.state);
    else if (st.enabled === false) state = 'off';
    else if (!st.found && !st.available) state = 'no_folder';
    else if (!st.runnable) state = Array.isArray(st.command) && st.command.length ? 'broken' : 'no_program';
    else if (confirmNeeded(st)) state = 'confirm';
    else state = 'ready';
  }
  const v = STATES[state];
  const said = st && typeof st.state_text === 'string' && st.state_text.trim() ? st.state_text.trim() : '';
  return { state, label: v.label, kind: v.kind, text: said || v.text, fix: v.fix, ready: state === 'ready' };
}

/** The view-only notice in two parts: what it means, and the shell step that lifts it. null when launching is allowed. @param {any} st */
export function lanParts(st) {
  if (!st || st.launch_allowed !== false) return null;
  return { text: `View only: the workbench listens on ${st.bind_host || 'a non-loopback address'}, so setup and downloads are off.`,
    fix: 'Any machine that can reach it could start programs. This needs the shell once: restart the backend bound to 127.0.0.1 and reach it through an SSH tunnel, or start it with GTWB_ALLOW_LAUNCH=1 if you trust the network.' };
}

/** Why nothing can be started, as the short line the lower parts of the page show ('' when it can). The reason itself is in the one notice. @param {any} st */
export function blockedText(st) {
  if (lanParts(st)) return 'Not available: view only.';
  const v = stateView(st);
  if (v.ready) return '';
  if (v.state === 'confirm') return 'Not available until the program is confirmed.';
  if (v.state === 'off') return 'Not available: Model Forensic is switched off.';
  if (v.state === 'no_folder') return 'Not available until Model Forensic is set up.';
  if (v.state === 'unknown') return 'Not available: no answer from the backend.';
  return 'Not available until a Python environment can start Model Forensic.';
}

/**
 * The one notice of the page, by priority: view only, then confirm, then the state problem, then a left-over download. In the Setup view the state
 * problem is not a notice: the card that fixes it says it.
 * @param {any} st @param {boolean} inSetup @returns {'' | 'lan' | 'confirm' | 'state' | 'orphan'}
 */
export function noticeKind(st, inSetup) {
  if (!st) return '';
  if (lanParts(st)) return 'lan';
  const v = stateView(st);
  if (v.state === 'confirm' && confirmNeeded(st)) return 'confirm';
  if (!v.ready && v.state !== 'confirm' && !(inSetup && v.fix === 'setup')) return 'state';
  return orphanView(st) ? 'orphan' : '';
}

/**
 * A path short enough for one line: relative to a named folder when it lies in one ("downloads/runs/x/last.ckpt"), else with its middle folders
 * replaced by "…". The last part (the file name) always stays. The full path belongs on hover and behind Copy.
 * @param {any} path @param {{roots?: {name: string, path: any}[], max?: number}} [o] @returns {string}
 */
export function shortPath(path, o = {}) {
  const full = String(path || '');
  const max = Math.max(12, o.max || 56);
  const norm = (/** @type {string} */ x) => x.replace(/\\/g, '/').replace(/\/+$/, '');
  const win = /^[A-Za-z]:|^\\\\/.test(full);
  const same = (/** @type {string} */ x) => (win ? x.toLowerCase() : x);
  let rest = norm(full);
  let head = '';
  const roots = (o.roots || []).map((r) => ({ name: r.name, path: norm(String(r.path || '')) })).filter((r) => r.path.length > 1).sort((a, b) => b.path.length - a.path.length);
  for (const r of roots) {
    if (same(rest) === same(r.path) || same(rest).startsWith(`${same(r.path)}/`)) { head = r.name; rest = rest.slice(r.path.length); break; }
  }
  const whole = head ? head + rest : rest || full;
  if (whole.length <= max) return whole;
  const segs = rest.split('/').filter(Boolean);
  if (!head) head = (rest.startsWith('/') ? '/' : '') + (segs.shift() || '');
  /** @type {string[]} */ let tail = [];
  for (let i = segs.length - 1; i >= 0; i--) {
    const next = [segs[i], ...tail];
    if (tail.length && `${head}/…/${next.join('/')}`.length > max) break;
    tail = next;
  }
  const out = tail.length === segs.length ? `${head}/${tail.join('/')}` : `${head}/…/${tail.join('/')}`;
  if (out.length <= max) return out;
  const keep = Math.ceil((max - 1) * 0.6);                      // one very long name: cut its middle, keep the end
  return `${out.slice(0, max - 1 - keep)}…${out.slice(out.length - keep)}`;
}

/** The folders a path of this tab is shown relative to. @param {any} st the status answer */
export function pathRoots(st) {
  const s = st || {};
  return [{ name: 'downloads', path: s.cache_dir }, { name: 'checkpoints', path: s.checkpoint_dir }, { name: 'Model Forensic', path: s.path }].filter((r) => typeof r.path === 'string' && r.path);
}

/** @typedef {{id: 'folder' | 'root' | 'custom', title: string, path: string, state: 'ready' | 'packages' | 'broken' | 'missing' | 'unset', detail: string, missing: string[], fix: string, selected: boolean, automatic: boolean, commandId: string, program: string}} EnvRow */

const ENV_IDS = /** @type {const} */ (['folder', 'root', 'custom']);
/** @type {Record<string, string>} */
const ENV_TITLES = { folder: 'Model Forensic folder', root: 'Project root', custom: 'Another environment' };
const ENV_STATES = ['ready', 'packages', 'broken', 'missing', 'unset'];

/** An environment row of an older backend (no ``environments``), read from its candidates. @param {string} id @param {any} setup @param {ReturnType<typeof commandRows>} cands */
function envFromCandidates(id, setup, cands) {
  const typed = setup && setup.local && typeof setup.local.venv === 'string' ? setup.local.venv : '';
  const c = id === 'folder' ? cands.find((x) => x.id === 'folder_venv' && x.exists) || cands.find((x) => x.id === 'backend_venv' && x.exists) || cands.find((x) => x.id === 'folder_venv')
    : id === 'root' ? cands.find((x) => x.id.startsWith('parent_venv') && x.exists)
      : undefined;
  if (id === 'custom') {
    const own = typed && !cands.some((x) => x.venv === typed && (x.id === 'folder_venv' || x.id.startsWith('parent_venv'))) ? typed : '';      // one of the two rows above already: not a third one
    return { path: own, state: !own ? 'unset' : setup.venv_problem ? 'broken' : 'ready', detail: own ? String(setup.venv_problem || '') : '', selected: !!own && cands.some((x) => x.venv === own && x.selected) };
  }
  if (!c) return { state: 'missing' };
  return { path: c.venv || c.program, state: !c.exists ? 'missing' : c.broken ? 'broken' : 'ready', detail: c.broken, command_id: c.exists && !c.broken ? c.id : '', selected: c.selected };
}

/**
 * The three Python environments of the Setup view, always in this order: Model Forensic folder, project root, another one.
 * @param {any} setup the setup answer @returns {EnvRow[]}
 */
export function environmentRows(setup) {
  const given = setup && Array.isArray(setup.environments) && setup.environments.length ? setup.environments : null;
  const cands = commandRows(setup);
  return ENV_IDS.map((id) => {
    const r = (given ? given.find((/** @type {any} */ x) => x && x.id === id) : envFromCandidates(id, setup || {}, cands)) || {};
    const commandId = String(r.command_id || '');
    const cand = cands.find((c) => c.id === commandId);
    return { id, title: String(r.title || ENV_TITLES[id]), path: String(r.path || ''), state: ENV_STATES.includes(r.state) ? r.state : id === 'custom' ? 'unset' : 'missing', detail: String(r.detail || ''),
      missing: Array.isArray(r.missing) ? r.missing.map(String) : [], fix: String(r.fix || ''), selected: !!r.selected, automatic: !!r.automatic, commandId, program: cand ? cand.program : '' };
  });
}

/** The state of an environment in one or two words. @param {EnvRow} row @returns {{word: string, kind: string}} kind: a badge kind */
export function envStateView(row) {
  if (row.state === 'ready') return { word: 'ready', kind: 'tp' };
  if (row.state === 'packages') return { word: row.missing.length ? `missing ${row.missing.slice(0, 3).join(', ')}${row.missing.length > 3 ? ` +${row.missing.length - 3}` : ''}` : 'packages missing', kind: 'warn' };
  if (row.state === 'broken') return { word: 'broken', kind: 'fp' };
  return { word: row.state === 'unset' ? 'not chosen' : 'not found', kind: 'neutral' };
}

/** What to POST to use an environment, null when it cannot be used: a row id (folder, root) or a folder path (custom); never a command. @param {EnvRow} row @returns {{command_id: string} | {venv: string} | null} */
export function envChoice(row) {
  if (row.id === 'custom') return row.path && row.state === 'ready' ? { venv: row.path } : null;
  return row.commandId ? { command_id: row.commandId } : null;
}

/** Programs the backend found that are none of the three environments (the PATH, $VIRTUAL_ENV, another parent folder): listed under Advanced. @param {any} setup */
export function otherPrograms(setup) {
  const rows = environmentRows(setup);
  const norm = (/** @type {string} */ x) => x.replace(/\\/g, '/').replace(/\/+$/, '');
  return commandRows(setup).filter((c) => !rows.some((r) => (r.commandId && r.commandId === c.id) || (r.path && c.venv && norm(r.path) === norm(c.venv))));
}
