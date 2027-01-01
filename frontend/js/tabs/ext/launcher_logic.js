// @ts-check
/**
 * Run Control tab pure logic (W34): command grouping, form values and checks, run status presentation,
 * progress text, bounded log buffer, log line classes. No DOM, no fetch (tests/frontend/test_launcher.js).
 */

/** @typedef {{name: string, label: string, kind: string, required: boolean, help: string, choices: string[], advanced: boolean, default: string, default_source: string}} LParam */
/** @typedef {{id: string, script: string, title: string, group: string, description: string, needs: string[], duration: string, opens: string, params: LParam[], given?: string[]}} LCommand */

/** @param {LCommand[]} cmds @returns {{group: string, commands: LCommand[]}[]} catalog order kept */
export function groupCommands(cmds) {
  /** @type {Map<string, LCommand[]>} */ const m = new Map();
  for (const c of cmds || []) {
    if (/** @type {any} */ (c).hidden) continue;   // a fixed set-up that is now a preset of another command
    if (!m.has(c.group)) m.set(c.group, []);
    /** @type {LCommand[]} */ (m.get(c.group)).push(c);
  }
  return [...m.entries()].map(([group, commands]) => ({ group, commands }));
}

/**
 * Form values: what the user typed for this command before (kept per command), else the default
 * (env.local.sh or the script's own). @param {LCommand} cmd @param {Record<string, string> | undefined} saved
 * @returns {Record<string, string>}
 */
export function initialValues(cmd, saved) {
  /** @type {Record<string, string>} */ const out = {};
  for (const p of cmd.params) {
    const last = /** @type {any} */ (p).last;
    out[p.name] = saved && typeof saved[p.name] === 'string' ? saved[p.name]
      : typeof last === 'string' ? last : (p.default ?? '');   // the values of the last Start (form memory)
    // a value of an older version, or nothing to choose
    if (p.kind === 'choice' && p.choices && p.choices.length && !p.choices.includes(out[p.name]) && (p.default || onlyChoice(p))) out[p.name] = p.choices.includes(p.default) ? p.default : p.choices[0];
  }
  return runNamed(cmd, out);
}

// ------------------------------------------------------------------ the run name: config + "_" + what the user adds
/** What the user added to the name; '' also for a name that is not made from this config. @param {string} name @param {string} config */
export function nameSuffix(name, config) {
  return config && name.startsWith(`${config}_`) ? name.slice(config.length + 1) : '';
}
/** The name of a run; signs a folder cannot have become "_". @param {string} config @param {string} suffix */
export function runNameOf(config, suffix) {
  const s = String(suffix || '').replace(/[^A-Za-z0-9_.-]+/g, '_').replace(/^[_.]+|[_.]+$/g, '');
  return s ? `${config}_${s}` : config;
}
/** The name as the results carry it: what kind of run it was comes first (shown_name in tools/sensor_state/overnight.py). @param {string} mode @param {string} name */
export const typedName = (mode, name) => `${mode === 'rehearse' ? 'rehearse' : 'nightly'}_${name}`;
/** What to do of a command, '' = it has no such field. @param {any} cmd @param {Record<string, string>} v */
export const modeOf = (cmd, v) => { const p = /** @type {any[]} */ ((cmd && cmd.params) || []).find((x) => x.role === 'mode'); return p ? String(v[p.name] || '') : ''; };
/** The fields of a command that make the name, null = it has none. @param {any} cmd */
const nameFields = (cmd) => {
  const ps = /** @type {any[]} */ ((cmd && cmd.params) || []), name = ps.find((p) => p.role === 'run_name'), config = ps.find((p) => p.role === 'config');
  return name && config ? { name: String(name.name), config: String(config.name) } : null;
};
/** The values with a run name that begins with their config. @param {any} cmd @param {Record<string, string>} v @returns {Record<string, string>} */
export function runNamed(cmd, v) {
  const f = nameFields(cmd), config = f ? v[f.config] || '' : '';
  return f && config ? { ...v, [f.name]: runNameOf(config, nameSuffix(v[f.name] || '', config)) } : v;
}
/** The values with another config; the user's addition to the run name stays. @param {any} cmd @param {Record<string, string>} v @param {string} config */
export function withConfig(cmd, v, config) {
  const p = /** @type {any[]} */ ((cmd && cmd.params) || []).find((x) => x.role === 'config'), f = nameFields(cmd);
  if (!p) return v;
  return { ...v, [p.name]: config, ...(f ? { [f.name]: runNameOf(config, nameSuffix(v[f.name] || '', v[f.config] || '')) } : {}) };
}

/** A choice with one answer: shown as a fact, not as a control. @param {any} p @returns {boolean} */
export const onlyChoice = (p) => p.kind === 'choice' && (p.choices || []).length === 1;

/** The defaults (env.local.sh / Settings / script), not the last run's values: what Reset goes back to. @param {LCommand} cmd */
export function defaultValues(cmd) {
  /** @type {Record<string, string>} */ const out = {};
  for (const p of cmd.params) out[p.name] = p.default ?? '';
  return runNamed(cmd, out);
}

/** Suggestions for a text field: recent values first, then the field's own choices, no duplicates. @param {any} p */
export function suggestions(p) {
  return [...new Set([...(p.recent || []), ...(p.choices || [])].filter((x) => typeof x === 'string' && x))];
}

/**
 * Is a field used with the form's current values? A parameter with ``when`` ("NAME=a|b" or "NAME!=a|b", as the backend's
 * when_holds) belongs to one Source only (the Recording fields of 'Evaluate a checkpoint'): hidden otherwise, never
 * sent, never required. @param {any} p @param {Record<string, string>} v
 */
export function fieldShown(p, v) {
  const when = String((p && p.when) || '');
  if (!when) return true;
  const neg = when.includes('!=');
  const parts = when.split(neg ? '!=' : '=');
  if (parts.length !== 2) return true;   // a malformed rule never hides a field
  const [name, rest] = parts;
  const has = rest.split('|').includes(String((v && v[name]) ?? '').trim());
  return neg ? !has : has;
}

/** Do other fields appear or disappear, or does the run name say another type, with this change of the values (the form must be drawn again)? @param {any[]} params @param {Record<string, string>} before @param {Record<string, string>} after */
export function shownChanges(params, before, after) {
  const named = params.some((p) => p.role === 'run_name'), mode = params.find((p) => p.role === 'mode');
  return (named && !!mode && before[mode.name] !== after[mode.name]) || params.some((p) => fieldShown(p, before) !== fieldShown(p, after));
}

/**
 * Does a change of the Source add or remove the Recording fields (the form must be drawn again)?
 * @param {string | undefined} before @param {string | undefined} after
 */
export function crossesScene(before, after) {
  return (before === 'scene') !== (after === 'scene');
}

/**
 * The options of a choice that depends on the run chosen in another field (``p.by_run``; head-only re-run presets,
 * W38): every choice with the readable label and whether the run's sensors allow it. ``info`` is the answer of
 * ``GET replay_presets`` ({presets: {name: {ok, reason}}}) or null while it is not known (then every choice is ok).
 * @param {any} p @param {any} info @returns {{value: string, label: string, ok: boolean, reason: string}[]}
 */
export function runChoices(p, info) {
  const known = info && info.presets ? info.presets : {};
  return (p.choices || []).map((/** @type {string} */ x, /** @type {number} */ i) => {
    const k = known[x];
    return { value: x, label: (p.labels && p.labels[i]) || x, ok: !k || k.ok !== false, reason: k && k.ok === false ? String(k.reason || '') : '' };
  });
}

/**
 * Runs whose head-replay presets must be asked for when the form is drawn: the field a ``by_run`` choice depends on
 * already has a value and nothing was asked for that run yet.
 * @param {LCommand} c @param {Record<string, string>} v @param {Record<string, any>} [known] answers by run
 * @param {Record<string, any>} [tried] runs already asked @returns {string[]}
 */
export function replayRunsToLoad(c, v, known, tried) {
  /** @type {string[]} */ const out = [];
  for (const p of c.params) {
    const by = /** @type {any} */ (p).by_run;
    const run = by ? String(v[by] || '').trim() : '';
    if (run && !(known && known[run]) && !(tried && tried[run]) && !out.includes(run)) out.push(run);
  }
  return out;
}

/** Mirror of the backend's int check: -1 only with minus_one, up to 10 digits and <= max_value with max_value, else 6 digits, >= min_value. @param {{minus_one?: boolean, min_value?: number, max_value?: number}} p @param {string} x @returns {string} */
function intProblem(p, x) {
  const re = p.minus_one ? /^(-1|\d{1,6})$/ : p.max_value ? /^\d{1,10}$/ : /^\d{1,6}$/;
  if (!re.test(x)) return p.minus_one ? 'a whole number (or -1 = all)' : 'a whole number';
  const n = Number(x);
  if (p.max_value && n > p.max_value) return `at most ${p.max_value}`;
  if (p.min_value && n >= 0 && n < p.min_value) return `at least ${p.min_value}`;
  return '';
}

/** Quick checks before asking the backend (which checks everything again). @param {LCommand} cmd @param {Record<string, string>} v @param {Record<string, any>} [replay] the replay_presets answers by run */
export function formProblems(cmd, v, replay) {
  /** @type {string[]} */ const out = [];
  const by = replacedBy(cmd, v);
  for (const p of cmd.params) {
    if (by[p.name]) continue;   // set by the chosen preset: the form value is not used
    if (!fieldShown(p, v)) continue;   // a field of another Source
    const x = String(v[p.name] ?? '').trim();
    if (p.required && !x) out.push(`${p.label} is required`);
    else if (x && p.kind === 'preset' && !(p.choices || []).includes(x)) out.push(`${p.label}: not a preset`);
    else if (x && p.kind === 'int') { const m = intProblem(/** @type {any} */ (p), x); if (m) out.push(`${p.label}: ${m}`); }
    else if (x && p.kind === 'json' && !isJsonList(x)) out.push(`${p.label}: a JSON list, e.g. [{"op":"top_k","value":100}]`);
    else if (x && p.kind === 'name' && !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$/.test(x)) out.push(`${p.label}: letters, digits, _ . - only`);
    else if (x && p.kind === 'parallel' && !/^(auto|([1-9]|[12]\d|3[0-2]))$/i.test(x)) out.push(`${p.label}: auto or a number 1-32`);
    else if (x && p.kind === 'stages' && !/^S\d{1,2}(,\s*S\d{1,2})*$/i.test(x)) out.push(`${p.label}: e.g. S3 or S3,S5`);
    else if (x && p.kind === 'sha' && !x.split(/[\s,;]+/).filter(Boolean).every((s) => /^[0-9A-Za-z_-]{7,128}$/.test(s))) out.push(`${p.label}: SHAs of 7-128 letters / digits, comma-separated`);
    else if (x && p.kind === 'choice' && p.choices.length && !p.choices.includes(x)) out.push(`${p.label}: one of ${p.choices.join(', ')}`);
    else if (/[\n\r\0]/.test(x)) out.push(`${p.label}: one line only`);
  }
  for (const p of cmd.params) {   // a choice the chosen run's sensors do not allow (e.g. drop_lidar on a run without lidar)
    const by = /** @type {any} */ (p).by_run;
    const x = String(v[p.name] ?? '').trim();
    if (!by || !x || !fieldShown(p, v) || !replay) continue;
    const info = replay[String(v[by] ?? '')];
    const bad = runChoices(p, info).find((o) => o.value === x && !o.ok);
    if (bad) out.push(`${p.label} ${x}: ${bad.reason}`);
  }
  const scene = cmd.params.find((p) => p.name === 'EVAL_SCENE');
  if (scene && v.EVAL_DATA === 'scene' && !String(v.EVAL_SCENE ?? '').trim()) out.push('Recording is required when the Source is Recording (.scene)');
  return out;
}

/**
 * Either / or (owner request 2026-12-05): parameters that a chosen preset sets (param kind "preset", its
 * ``replaces``) -> the preset's readable name. Those fields are locked in the form and never sent to the script.
 * @param {LCommand} cmd @param {Record<string, string>} v @returns {Record<string, string>}
 */
export function replacedBy(cmd, v) {
  /** @type {Record<string, string>} */ const out = {};
  for (const p of cmd.params) {
    const x = String(v[p.name] ?? '').trim();
    if (/** @type {any} */ (p).kind !== 'preset' || !x) continue;
    for (const n of /** @type {any} */ (p).replaces || []) out[n] = presetLabel(p, x);
  }
  return out;
}

/** Readable name of a choice (``labels`` in the same order as ``choices``). @param {any} p @param {string} x */
export function presetLabel(p, x) {
  const i = (p.choices || []).indexOf(x);
  return (p.labels && i >= 0 && p.labels[i]) || x;
}

/** Only the values that differ from the defaults (for "reset" and the changed marker). @param {LCommand} cmd @param {Record<string, string>} v */
export function changedParams(cmd, v) {
  return cmd.params.filter((p) => String(v[p.name] ?? '') !== String(p.default ?? '')).map((p) => p.name);
}

/** @param {string[]} needs */
export function needsText(needs) {
  const t = { gpu: 'GPU', model_env: 'model environment (torch)', checkpoint: 'checkpoint' };
  return (needs || []).map((n) => /** @type {any} */ (t)[n] || n);
}

const STATUS = {
  starting: { label: 'starting', kind: 'learned', live: true, emoji: '⏳' },
  running: { label: 'running', kind: 'learned', live: true, emoji: '🏃' },
  stopping: { label: 'stopping', kind: 'warn', live: true, emoji: '🛑' },
  ok: { label: 'finished', kind: 'tp', live: false, emoji: '✅' },
  failed: { label: 'failed', kind: 'fp', live: false, emoji: '❌' },
  interrupted: { label: 'interrupted', kind: 'warn', live: false, emoji: '⏹️' },
  stopped: { label: 'stopped', kind: 'warn', live: false, emoji: '⏹️' },
  lost: { label: 'ended (no exit code)', kind: 'fp', live: false, emoji: '❔' },
  unknown: { label: 'unknown', kind: 'neutral', live: false, emoji: '❔' },
};

/** The question before a start that takes hours ('' = none); of a command with "What to do" only its night takes that long. @param {LCommand} cmd @param {Record<string, string>} v */
export function startQuestion(cmd, v) {
  const mode = /** @type {any[]} */ (cmd.params || []).find((p) => p.role === 'mode');
  const long = mode && /\bhours\b/.test(cmd.duration || '') ? v[mode.name] === 'night' : /h\b/.test(cmd.duration || '');
  return long ? `${cmd.title} takes ${cmd.duration}. Start it now?` : '';
}

/** @param {string} status @returns {{label: string, kind: string, live: boolean, emoji: string}} */
export function statusInfo(status) {
  return /** @type {any} */ (STATUS)[status] || { label: status || '?', kind: 'neutral', live: false, emoji: '❔' };
}

/** @param {number | null | undefined} s seconds */
export function fmtDuration(s) {
  if (s === null || s === undefined || !Number.isFinite(s) || s < 0) return '—';
  s = Math.round(s);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`;
  return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}m`;
}

/** Elapsed for a running run, total for a finished one (until its last log write). @param {any} row @param {number} now epoch s */
export function runElapsed(row, now) {
  if (!row || !row.started) return null;
  const live = statusInfo(row.status).live;
  const end = live ? now : (row.updated || now);
  return Math.max(0, end - row.started);
}

/** One-line progress: frames written, last heartbeat or last log line. @param {any} row */
export function progressText(row) {
  if (!row) return '';
  if (row.outcome && row.outcome.headline && !statusInfo(row.status).live) return String(row.outcome.headline);   // better than "finished: exit 1"
  const parts = [];
  if (row.frames_written !== null && row.frames_written !== undefined) parts.push(`${row.frames_written} frames written`);
  const last = String(row.last_line || '').replace(/^\d\d:\d\d:\d\d\s+/, '');
  // while a capture runs: its latest "frame 12/40: seq/idx (sequence 1/2, frame 12/20 of it; ...)" line
  if (row.progress_line && (statusInfo(row.status).live || !last)) parts.push(String(row.progress_line));
  else if (last && !/\[heartbeat\]/.test(last)) parts.push(last);
  else if (row.heartbeat) parts.push(String(row.heartbeat).replace(/^\d\d:\d\d:\d\d\s+\[heartbeat\]\s*/, '♥ '));
  const s = parts.join(' · ');
  return s.length > 160 ? `${s.slice(0, 157)}…` : s;
}

/** What says that work is missing: "night_c000: failed: ...", "3 failed", "15 not done"; not "0 failed". */
const NOT_DONE = /NOTHING WAS EVALUATED|\bNOT DONE\b|\bfailed: |: failed\b|\b[1-9]\d* (failed|not done|of \d+ parts are not complete)\b/;

/** The output of another program, passed on by the run (tools/sensor_state/log_follow.py): never what the run itself says. @param {string} line */
export function isDebugLine(line) {
  return /^(\d\d:\d\d:\d\d\s+)*DEBUG\b/.test(line);
}

/** CSS class for a log line. @param {string} line */
export function logLineKind(line) {
  if (isDebugLine(line)) return '';   // an "error" in it may be harmless: what counts, the run says itself
  if (/▶ step|=== S\d/.test(line)) return 'step';
  if (/\[heartbeat\]/.test(line)) return 'hb';
  if (NOT_DONE.test(line)) return 'err';   // before "done": "0 done, 15 not done" is no success
  if (/\b(Traceback|Error|ERROR|FAIL(ED)?|BLOCKED|exception|Killed)\b/.test(line)) return 'err';
  if (/\b(WARN(ING)?|warning|interrupted|terminated|stopped)\b/.test(line)) return 'warn';
  if (/\b(PASS|OK|finished: exit 0|done)\b/.test(line) && !/\b0(\/\d+)? done\b/.test(line)) return 'ok';
  if (/split-filter|plan: |data filter|timing|data setup/.test(line)) return 'data';
  return '';
}

/** Is any GPU command running (start of another GPU command is refused by the backend without force)? @param {any[]} rows */
export function busyGpu(rows) {
  return (rows || []).find((r) => r.gpu && statusInfo(r.status).live) || null;
}

/** The runs that can be stopped from here: live, with a process group, not the workbench itself. @param {any[]} rows */
export function stoppable(rows) {
  return (rows || []).filter((r) => r.group && !r.is_workbench && statusInfo(r.status).live);
}

/** Commands that go on where they were stopped: what is finished is kept. */
const CONTINUES = new Set(['overnight', 'scene_facts']);

/** What "Stop" asks, in words. @param {any} r a row of the runs table @param {number} [graceS] seconds until it is ended by force */
export function stopQuestion(r, graceS = 20) {
  const kept = CONTINUES.has(r.command) ? 'Finished parts are kept: start the same command again and it goes on from there. Only the part in work now is done again.'
    : 'What it has written so far stays.';
  return `Stop "${r.title}"?\n\n${kept}\n\nIt gets ${graceS} s to end by itself, then it is ended by force.`;
}

// ------------------------------------------------------------------ run manager (Runs table)
/** Status groups of the filter chips. */
export const RUN_FILTERS = [
  { id: 'all', label: 'All', test: () => true },
  { id: 'live', label: 'Running', test: (/** @type {string} */ s) => ['running', 'stopping', 'starting'].includes(s) },
  { id: 'ok', label: 'Finished', test: (/** @type {string} */ s) => s === 'ok' },
  { id: 'failed', label: 'Failed', test: (/** @type {string} */ s) => s === 'failed' || s === 'lost' },
  { id: 'stopped', label: 'Stopped', test: (/** @type {string} */ s) => s === 'interrupted' || s === 'stopped' },
];

/** @param {any[]} rows @returns {Record<string, number>} */
export function statusCounts(rows) {
  /** @type {Record<string, number>} */ const out = {};
  for (const f of RUN_FILTERS) out[f.id] = (rows || []).filter((r) => f.test(r.status)).length;
  return out;
}

/** Filter by status group and free text (title, run name, script, exported run, captures). @param {any[]} rows @param {{q?: string, status?: string}} o */
export function filterRuns(rows, o = {}) {
  const f = RUN_FILTERS.find((x) => x.id === (o.status || 'all')) || RUN_FILTERS[0];
  const words = String(o.q || '').toLowerCase().split(/\s+/).filter(Boolean);
  return (rows || []).filter((r) => {
    if (!f.test(r.status)) return false;
    if (!words.length) return true;
    const hay = [r.title, r.name, r.script, r.export_run, ...(r.captures || []), r.status].filter(Boolean).join(' ').toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

/** @param {any[]} rows @param {string} key started | title | status | time @param {'asc' | 'desc'} dir @param {number} now */
export function sortRuns(rows, key, dir, now) {
  const val = (/** @type {any} */ r) => (key === 'title' ? String(r.title || '').toLowerCase()
    : key === 'status' ? String(r.status || '') : key === 'time' ? (runElapsed(r, now) ?? -1) : (r.started ?? 0));
  const s = dir === 'asc' ? 1 : -1;
  return [...(rows || [])].sort((a, b) => {
    const x = val(a), y = val(b);
    if (x < y) return -s;
    if (x > y) return s;
    return String(b.name).localeCompare(String(a.name));   // stable: newest name first
  });
}

/** "just now", "5 min ago", "2 h ago", "yesterday", "3 d ago". @param {number | null | undefined} t epoch s @param {number} now epoch s */
export function relTime(t, now) {
  if (!t) return '—';
  const d = Math.max(0, now - t);
  if (d < 45) return 'just now';
  if (d < 3600) return `${Math.round(d / 60)} min ago`;
  if (d < 86400) return `${Math.round(d / 3600)} h ago`;
  if (d < 2 * 86400) return 'yesterday';
  return `${Math.round(d / 86400)} d ago`;
}

/** Fraction done from the progress of a night or the capture's "frame k/N" line, else null. @param {any} row */
export function progressFrac(row) {
  const p = row && row.progress;
  if (p && p.total > 0 && p.step !== 'facts') return Math.min(1, (p.done + (p.part && !p.part.second ? p.part.done : 0)) / p.total);
  const m = /frame (\d+)\/(\d+)/.exec(String((row && row.progress_line) || ''));
  if (!m) return null;
  const k = Number(m[1]), n = Number(m[2]);
  return n > 0 ? Math.max(0, Math.min(1, k / n)) : null;
}

/** @param {number | null | undefined} b */
export function fmtSize(b) {
  if (b === null || b === undefined || !Number.isFinite(b)) return '—';
  if (b < 1024) return `${b} B`;
  const u = ['KB', 'MB', 'GB', 'TB'];
  let v = b / 1024, i = 0;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${u[i]}`;
}

/** Jobs started here without a run folder (yet) as rows of the Runs table (name ``job:<id>``). @param {any[]} jobs */
export function jobRows(jobs) {
  return (jobs || []).map((j) => ({
    name: `job:${j.job}`, job: j.job, is_job: true, title: j.title || j.script, script: j.script, command: j.command,
    status: j.status, started: j.started, exit_code: j.exit_code, group: j.group || null,
    last_line: j.last_line || '', output: j.output || '', ...(j.facts ? { facts: j.facts } : {}),
  }));
}

/** Runs table rows: jobs without a run folder first (newest started first), then the run folders. @param {any[]} runs @param {any[]} jobs */
export function withJobs(runs, jobs) {
  const js = jobRows(jobs).sort((a, b) => (b.started || 0) - (a.started || 0));
  return [...js, ...(runs || [])];
}

/** The run folder a job got once it exists (the log follows it), else null. @param {any[]} runs @param {string} name */
export function runOfJob(runs, name) {
  if (!String(name || '').startsWith('job:')) return null;
  const id = String(name).slice(4);
  return (runs || []).find((r) => r.job === id) || null;
}

/**
 * The test captures a validation run wrote, best first, in words. Older servers only send the names.
 * @param {any} r a runs row
 * @returns {{name: string, label: string, about: string, opens: string, frames: number|null, sequences: number|null, state: string}[]}
 */
export function captureChoices(r) {
  if (Array.isArray(r.capture_info) && r.capture_info.length) {
    return r.capture_info.map((/** @type {any} */ c) => ({ name: c.name, label: c.label || c.name, about: c.about || '',
      opens: c.opens || 'detections', frames: typeof c.frames === 'number' ? c.frames : null,
      sequences: typeof c.sequences === 'number' ? c.sequences : null, state: c.state || '' }));
  }
  return (r.captures || []).map((/** @type {string} */ n) => ({ name: n, label: n, about: '', opens: 'detections', frames: null, sequences: null, state: '' }));
}

/** "12 frames · 2 sequences · failed": what a capture holds. @param {{frames: number|null, sequences: number|null, state: string}} c */
export function captureMeta(c) {
  const parts = [];
  if (c.frames !== null) parts.push(`${c.frames} frame${c.frames === 1 ? '' : 's'}`);
  if (c.sequences) parts.push(`${c.sequences} sequence${c.sequences === 1 ? '' : 's'}`);
  if (c.state && c.state !== 'finished') parts.push(c.state);
  return parts.join(' · ');
}

export const MY_CONFIGS = '★ My configs';

/**
 * Config picker (all configs of the reference's config_collection.py, catalog.configs from backend configs.py):
 * "My configs" (setting configs.favorites) first, then option groups in registry order, filtered by a text (every
 * word must appear in the name, builder or group); a value the registry does not know (env.local.sh, another
 * branch) is kept as its own group. A favourite appears only in "My configs".
 * @param {any} configs catalog.configs @param {string} value @param {string} [filter] @param {string[]} [favorites]
 * @returns {Array<{label: string, items: Array<{value: string, label: string, title: string}>}>}
 */
export function configOptions(configs, value, filter = '', favorites = []) {
  const list = (configs && Array.isArray(configs.configs)) ? configs.configs : [];
  const words = String(filter || '').toLowerCase().split(/\s+/).filter(Boolean);
  const hit = (/** @type {any} */ c) => words.every((w) => `${c.name} ${c.builder || ''} ${c.group || ''}`.toLowerCase().includes(w));
  const favs = [...new Set((Array.isArray(favorites) ? favorites : []).map((x) => String(x).trim()).filter(Boolean))];
  const known = new Map(list.map((/** @type {any} */ c) => [c.name, c]));
  const mine = favs.filter((n) => n === value || hit(known.get(n) || { name: n })).map((n) => ({
    value: n,
    label: `${n}${known.has(n) ? '' : ' (not registered)'}`,
    title: known.has(n) ? configInfo(configs, n) : 'not found in config_collection.py on this machine',
  }));
  /** @type {Map<string, Array<{value: string, label: string, title: string}>>} */ const groups = new Map();
  for (const c of list) {
    if (favs.includes(c.name)) continue;
    if (c.name !== value && !hit(c)) continue;
    const g = c.group || 'other';
    if (!groups.has(g)) groups.set(g, []);
    const isDefault = configs.default === c.name;
    /** @type {any} */ (groups.get(g)).push({
      value: c.name,
      label: `${c.name}${isDefault ? ' (default)' : ''}${c.deprecated ? ' (deprecated)' : ''}`,
      title: configInfo(configs, c.name),
    });
  }
  const out = [...groups].map(([label, items]) => ({ label, items }));
  if (mine.length) out.unshift({ label: MY_CONFIGS, items: mine });
  if (value && !list.some((/** @type {any} */ c) => c.name === value) && !favs.includes(value)) {
    out.unshift({ label: 'not in the config registry', items: [{ value, label: `${value} (not registered)`, title: 'not found in config_collection.py: the run fails unless this machine\'s reference registers it' }] });
  }
  return out;
}

/** One line about a config: builder function, its module, override registry. @param {any} configs @param {string} name */
export function configInfo(configs, name) {
  const c = configs && Array.isArray(configs.configs) ? configs.configs.find((/** @type {any} */ x) => x.name === name) : null;
  if (!c) return '';
  if (c.deprecated) return `deprecated${c.alternative ? `: use ${c.alternative}` : ''}`;
  const mod = c.module ? String(c.module).split('.').slice(-2).join('.') : '';
  return [c.builder ? `${mod ? `${mod}: ` : ''}${c.builder}` : '', c.override_registry ? `overrides: ${c.override_registry}` : 'overrides: release-temporal (default)'].filter(Boolean).join(' · ');
}

/** @param {string} x */
function isJsonList(x) {
  try { return Array.isArray(JSON.parse(x)); } catch { return false; }
}

// ------------------------------------------------------------------ Source (remote / local / mirror) of a config
/**
 * The form fields that pick a config's data (owner request 2026-12-06, as the dataset browser's remote / local switch):
 * the Source choice (a choice named *_DATA with remote among its choices), its Config, Split and Local data root.
 * null when the command has no such choice. @param {LCommand} cmd
 * @returns {{source: string, config: string, split: string, root: string, sha: string, choices: string[]} | null}
 */
export function sourceFields(cmd) {
  const ps = cmd && Array.isArray(cmd.params) ? cmd.params : [];
  const src = ps.find((p) => p.kind === 'choice' && /_DATA$/.test(p.name) && (p.choices || []).includes('remote'));
  if (!src) return null;
  const cfg = ps.find((p) => p.kind === 'config');
  const split = ps.find((p) => p.kind === 'split');
  const root = ps.find((p) => p.name === 'LOCAL_DATA_ROOT');
  const sha = ps.find((p) => p.kind === 'sha');   // a mirror is picked by split SHA too (25_eval_capture.sh)
  return { source: src.name, config: cfg ? cfg.name : '', split: split ? split.name : '', root: root ? root.name : '',
    sha: sha ? sha.name : '', choices: [...(src.choices || [])] };
}

/**
 * One row per source for the panel: where the data is for this config and split, and whether it is usable.
 * `info` is the backend's data_source answer ({state, result | error}); rows say "looking…" while it is probing.
 * @param {string[]} choices @param {any} info @param {string} split @param {string} rootOverride
 * @returns {{value: string, title: string, path: string, detail: string, tone: 'ok' | 'warn' | 'muted'}[]}
 */
export function sourceRows(choices, info, split, rootOverride = '') {
  const ready = info && info.state === 'ready' && info.result ? info.result : null;
  const wait = !info || info.state === 'probing';
  const why = info && info.state === 'error' ? `could not read the config: ${info.error || 'unknown error'}`
    : info && info.state === 'unavailable' ? (info.reason || 'not available here') : '';
  let first = true;   // a failure reason is said once, on the first row
  const pendingOnce = () => { const t = wait ? 'reading the config…' : (first ? why : ''); first = false; return t; };
  /** @type {{value: string, title: string, path: string, detail: string, tone: 'ok' | 'warn' | 'muted'}[]} */
  const rows = [];
  const ver = (/** @type {Record<string, any>} */ vs) => {
    if (!vs || !(split in vs)) return '';
    return vs[split] === null || vs[split] === undefined ? 'latest version' : `version ${vs[split]}`;
  };
  for (const value of choices || []) {
    if (value === 'remote') {
      const r = ready ? ready.remote || {} : null;
      rows.push({ value, title: 'Azure (remote)', path: r ? r.basepath || '(no dataset_basepath)' : '',
        detail: r ? [r.name, ver(r.versions)].filter(Boolean).join(' · ') + ' · streamed from Azure every run' : pendingOnce(),
        tone: r ? 'ok' : 'muted' });
    } else if (value === 'local') {
      const l = ready ? ready.local || {} : null;
      let detail = ready ? '' : pendingOnce();
      /** @type {'ok' | 'warn' | 'muted'} */ let tone = 'muted';
      if (l) {
        const has = split && Array.isArray(l.splits) && l.splits.includes(split);
        if (!l.basepath) { detail = 'the config has no local_dataset_basepath: set a Local data root'; tone = 'warn'; }
        else if (l.relative) { detail = l.note || 'a relative path'; tone = 'warn'; }
        else if (!l.exists) { detail = 'not found on this machine'; tone = 'warn'; }
        else if (has || l.flat) { detail = `${split || 'split'} found` + (l.splits && l.splits.length > 1 ? ` (also ${l.splits.filter((/** @type {string} */ s) => s !== split).join(', ')})` : ''); tone = 'ok'; }
        else { detail = `no ${split} here` + (l.splits && l.splits.length ? `; has ${l.splits.join(', ')}` : '; no dataset_index found'); tone = 'warn'; }
        if (l.from === 'config' && !rootOverride) detail += ' · from the config';
      }
      rows.push({ value, title: 'Local folder', path: l ? l.basepath || '' : rootOverride, detail, tone });
    } else if (value === 'scene') {
      rows.push({ value, title: 'Recording (.scene)', path: '',
        detail: 'a raw recording on the model machine, read without a dataset; no ground truth (matching, FP / FN numbers unavailable)', tone: 'muted' });
    } else if (value === 'mirror') {
      const ms = ready ? ((ready.mirrors || {})[split] || []) : null;
      let detail = ready ? '' : pendingOnce();
      /** @type {'ok' | 'warn' | 'muted'} */ let tone = 'muted';
      if (ms) {
        if (ms.length) {
          const m = ms[0];
          detail = `newest of ${ms.length}: ${m.recordings ?? '?'} recording(s)` + (m.split_shas && m.split_shas.length ? ` · SHA ${m.split_shas.join(', ')}` : ' · whole split') + (m.finished_utc ? ` · ${String(m.finished_utc).slice(0, 10)}` : '');
          tone = 'ok';
        } else {
          const shas = ready.split_shas && ready.split_shas.length ? ` with SHA ${ready.split_shas.join(', ')}` : '';
          detail = ready.mirror_dir ? `MIRROR_DIR ${ready.mirror_dir} is not a complete mirror of ${split || 'this split'}`
            : `no mirror of ${split || 'this split'}${shas} yet: make one with 'Mirror a split locally'`;
          tone = 'warn';
        }
      }
      rows.push({ value, title: 'Mirror (downloaded copy)', path: ms && ms.length ? ms[0].dir : (ready ? ready.mirror_root || '' : ''), detail, tone });
    }
  }
  return rows;
}
