// @ts-check
/**
 * "Overnight: facts, model, matches, tables" in Run Control (commands/63_overnight.sh): how a scene facts build leads to it, and what comes after
 * a run (check -> rehearse -> look at the results -> the night). Pure logic; overnight_open.js acts, tests/frontend/test_overnight_next.js.
 */
import { isDebugLine, statusInfo, typedName } from './launcher_logic.js';
import { FACTS_COMMAND, bareFolder, formSplit, sameFolder, splitFolder } from './scene_facts_logic.js';

export const NIGHT_COMMAND = 'overnight';
const FIRST_RUN_NAME = 'night';   // the default of NIGHT_RUN_NAME: its folders carry no name

/** @typedef {import('./scene_facts_logic.js').FactsUse & {base?: string, runs: string[], ids?: string[]}} NightUse a store with its dataset, and the names (and ids, from the log) of the model runs in it; ``base``: the store with its scene facts when it is a results folder */
/** @typedef {'results' | 'night' | 'rehearse' | 'continue' | 'match' | 'use'} NightStep */
/**
 * @typedef {Object} NightNext
 * @property {string} mode rehearse | night | tune | check | export, '' = not known
 * @property {string} status what the run did, in words, for the badge
 * @property {string} kind colour of the badge
 * @property {string} said what came out, in words
 * @property {string} problem the first line of the log that names a problem, without its times; '' = none
 * @property {{step: NightStep, label: string}[]} steps the buttons, the main one first
 * @property {NightUse | null} open what "Show results" opens
 * @property {boolean} [empty] parts were tried and none gave a result
 * @property {string} hint what to do by hand when there is no button
 */

/** The form of a night that takes what Tune found (overnight.py: use_tuning). */
export const BEST_OF_TUNE = { NIGHT_MODE: 'night', NIGHT_BATCH: 'auto', NIGHT_WORKERS: 'auto', NIGHT_CHUNK: 'auto' };

// ------------------------------------------------------------------ from the facts to the model
/**
 * Where the models of a store with scene facts go: the facts are only read, and every run makes a folder of its own, named by date and time, in the folder beside them.
 * @param {string} store the store with the scene facts @returns {Record<string, string>}
 */
export function modelFolders(store) {
  return { NIGHT_BASE: store, NIGHT_STORE: `${bareFolder(store)}_results`, NIGHT_RUNS: 'resume' };
}

/**
 * The form of the night for a finished scene facts build: the same data, split, dataset name and version, its store as the scene facts that are
 * only read, and a results folder for the new model; set to Rehearse. Config and checkpoint stay as they are in the form. ``missing``: what the run does not say.
 * @param {Record<string, string>} values the form as it is @param {any} facts the options of the build (its row) @param {{store: string, data: string, split: string} | null} use from its log
 * @returns {{values: Record<string, string>, missing: string[]}}
 */
export function modelValues(values, facts, use) {
  const f = facts || {}, u = use || { store: '', data: '', split: '' };
  const known = /** @type {[string, string, string][]} */ ([
    ['NIGHT_DATA', 'Dataset folder', f.data || u.data], ['NIGHT_BASE', 'Sensor state, read-only', f.store || u.store], ['NIGHT_SPLIT', 'Split', formSplit(f.split || u.split)],
    ['NIGHT_DATASET_NAME', 'Dataset name', f.name || ''], ['NIGHT_DATASET_VERSION', 'Dataset version', f.version || ''], ['NIGHT_LABELS', 'Labels', f.labels || 'auto']]);
  /** @type {Record<string, string>} */ const out = { ...values, NIGHT_MODE: 'rehearse' };
  for (const [name, , v] of known) if (v) out[name] = v;
  if (f.store || u.store) Object.assign(out, modelFolders(f.store || u.store));
  return { values: out, missing: known.filter((k) => !k[2]).map((k) => k[1]) };
}

// ------------------------------------------------------------------ what a run made
/**
 * The store a run wrote its results to (a rehearsal has its own, a named one too: settings_from_env in tools/sensor_state/overnight.py).
 * @param {any} facts the row's ``facts`` @param {string[]} [runs] names from the log @param {string[]} [ids] run ids from the log @returns {NightUse | null} null = not known
 */
export function nightStore(facts, runs = [], ids = []) {
  if (!facts || !facts.store) return null;
  const name = String(facts.run || FIRST_RUN_NAME);
  const named = (/** @type {string} */ first) => (name === FIRST_RUN_NAME ? [first] : [typedName(facts.mode, name), name]);   // the second: a run from before its name said its type
  if (facts.folder) {   // the run said itself where it writes (results_folder.json): a folder of its own below the chosen one
    const own = bareFolder(facts.folder), linked = bareFolder(facts.folder_base || '');
    return { store: own, ...(linked ? { base: linked } : {}), data: String(facts.data || ''), split: splitFolder(facts.split),
      runs: runs.length ? runs : named(linked ? own.split(/[\\/]/).pop() || name : name), ...(ids.length ? { ids } : {}) };
  }
  const base = bareFolder(facts.base || '');
  if (base) {   // a results folder names its model, also in its rehearsal
    const folder = bareFolder(facts.store);
    return { store: `${folder}${facts.mode === 'rehearse' ? '_rehearsal' : ''}`, base, data: String(facts.data || ''), split: splitFolder(facts.split), runs: runs.length ? runs : named(folder.split(/[\\/]/).pop() || name), ...(ids.length ? { ids } : {}) };
  }
  const own = name === FIRST_RUN_NAME ? '' : `_${name.replace(/^[._]+|[._]+$/g, '')}`;
  return { store: `${bareFolder(facts.store)}${facts.mode === 'rehearse' ? `${own}_rehearsal` : ''}`, data: String(facts.data || ''), split: splitFolder(facts.split), runs: runs.length ? runs : named(name),
    ...(ids.length ? { ids } : {}) };
}

const PROBLEM = /\bWARNING\b|\bCHECK FAILED\b|\bNOT DONE\b|\bTraceback\b|\b\w+Error\b/;
/** What names a failure itself; a warning before it (disk space, a camera name) is not the first thing to read. */
const FAILURE = /\bCHECK FAILED\b|: failed[ :(]|NOTHING WAS EVALUATED|\bNOT DONE\b/;
const QUOTED = /^(\d\d:\d\d:\d\d\s+)*\|/;   // lines of another log, shown below the failure they belong to
const PROGRESS = /^(\d\d:\d\d:\d\d\s+)*progress: /;   // it quotes the last line of the evaluator, whatever that is
const bare = (/** @type {string} */ line) => line.replace(/^(\d\d:\d\d:\d\d\s+)+/, '').trim().replace(/^\d+\. /, '');

/** The first line that names a failure, else a problem, as it stands in the log; '' = none. The run's own list at its end (closing.py) knows what was solved meanwhile. @param {string} text */
export function firstProblem(text) {
  const all = String(text || '').split('\n'), end = all.findLastIndex((l) => bare(l) === 'WHAT WENT WRONG');
  if (end >= 0 && all[end + 1]) return all[end + 1];
  const lines = all.filter((l) => !QUOTED.test(l) && !isDebugLine(l) && !PROGRESS.test(l));
  return lines.find((l) => FAILURE.test(l)) || lines.find((l) => PROBLEM.test(l)) || '';
}

/**
 * The summary the driver prints at its end (write_summary), in numbers.
 * @param {string} text @returns {{finished: boolean, unfinishedParts: boolean, sequences: number, frames: number, linked: number | null, failed: number, fewer: number,
 *   kept: number, parts: [number, number] | null, runs: string[], ids: string[], matched: boolean}} ``kept``: results of an earlier run; ``parts``: done and planned chunks
 */
export function nightOutcome(text) {
  const t = String(text || '');
  const last = (/** @type {RegExp} */ re) => [...t.matchAll(re)].pop();
  const plan = last(/plan: (\d+) recordings,/g), frames = last(/frames evaluated: (\d+), boxes/g);
  const end = t.slice(Math.max(0, t.lastIndexOf('overnight summary (')));   // the numbers of the last summary only
  let linked = 0, counted = false, matched = false;
  /** @type {string[]} */ const runs = [], ids = [];
  for (const m of end.matchAll(/(\{[^\n]*"run_name": [^\n]*\})/g)) {
    try {
      const r = JSON.parse(m[1]);
      runs.push(String(r.run_name));
      if (r.run_id) ids.push(String(r.run_id));
      if (typeof r.frames_linked === 'number') { linked += r.frames_linked; counted = true; }
      if (r.frames_linked > 0 || r.match === 'was already done') matched = true;
    } catch { /* a cut line: the numbers stay unknown */ }
  }
  let failed = 0, fewer = 0, kept = 0;
  for (const m of end.matchAll(/RECORDINGS .*?, (\d+) with fewer frames, (\d+) failed/g)) { fewer += Number(m[1]); failed += Number(m[2]); }
  for (const m of end.matchAll(/: (\d+) recordings were already in the store/g)) kept += Number(m[1]);
  const at = last(/STATUS evaluation: chunk (\S+) \((\d+)\/(\d+) done/g);   // written before the chunk starts
  /** @type {[number, number] | null} */ const parts = at ? [Number(at[2]) + (t.slice(at.index).includes(` ${at[1]}: done in `) ? 1 : 0), Number(at[3])] : null;
  return { finished: /STATUS finished/.test(t), unfinishedParts: /STATUS finished WITH PROBLEMS/.test(t), sequences: plan ? Number(plan[1]) : 0, frames: frames ? Number(frames[1]) : 0,
    linked: counted ? linked : null, failed, fewer, kept, parts, runs, ids, matched };
}

/** `339 of 340 sequences have results` when some have none; '' = all have one, or it cannot be said (several models). @param {ReturnType<typeof nightOutcome>} o */
function lacking(o) {
  return o.failed && o.runs.length <= 1 && o.failed < o.sequences ? `${o.sequences - o.failed} of ${o.sequences} sequences have results` : '';
}

/** What came out, in words; of a run that did not reach its end only how far it came (the plan is no result). @param {ReturnType<typeof nightOutcome>} o */
export function outcomeText(o) {
  const n = (/** @type {number} */ x, /** @type {string} */ word) => `${x} ${word}${x === 1 ? '' : 's'}`;
  if (!o.finished) return `Stopped before the end${o.parts ? `, ${o.parts[0]} of ${o.parts[1]} parts done` : ''}`;
  const some = lacking(o);
  return [some || (o.sequences ? n(o.sequences, 'sequence') : ''), o.frames ? n(o.frames, 'frame') : '', o.linked === null ? '' : `${o.linked} linked to the facts`,
    o.kept ? `${o.kept} kept from an earlier run` : '', some ? '' : o.failed ? `${o.failed} failed` : o.unfinishedParts ? '' : 'none failed', o.fewer ? `${o.fewer} with fewer frames` : ''].filter(Boolean).join(' · ');
}

// ------------------------------------------------------------------ the next step
/** The live run that writes to the store of the night, else null. @param {any} run @param {any[]} rows */
function liveNight(run, rows) {
  const store = run.facts && run.facts.store;
  return (rows || []).find((r) => r && r !== run && r.name !== run.name && statusInfo(r.status).live && r.facts && sameFolder(r.facts.store, store)
    && ((r.command === NIGHT_COMMAND && r.facts.mode === 'night') || (r.command === FACTS_COMMAND && r.facts.mode === 'build'))) || null;
}

/** What a tuning (tools/sensor_state/tune.py) found and what to do with it; it has no results to open. @param {any} run @param {string} text its log @returns {Partial<NightNext>} */
function tuned(run, text) {
  const line = (/** @type {string} */ name) => bare((text.split('\n').find((l) => bare(l).startsWith(`${name}: `)) || '')).replace(/\.$/, '');
  if (run.status === 'ok') {
    return { status: 'tuned', kind: 'tp', said: [line('WHAT HOLDS IT UP'), line('FASTEST')].filter(Boolean).join('. ') || 'Tuned',
      ...(run.rerun === false || run.is_job ? { hint: 'Next: set "What to do" to Night, leave Batch and Loader processes on Automatic, then Start.' } : { steps: [{ step: 'use', label: 'Use in the night run' }], hint: '' }) };
  }
  if (['interrupted', 'stopped'].includes(run.status)) return { status: 'tuning stopped', said: 'Stopped before the end: nothing was saved, the settings stay as they were' };
  return { status: run.exit_code === 2 ? 'not started: a check failed' : 'tuning without a result', kind: 'fp', said: 'Nothing was saved, the settings stay as they were', hint: 'Correct the first problem, then Start.' };
}

/**
 * What an ended run of the night means and what to do next; null for a run that is still going and for other commands.
 * @param {any} run a row of the runs table @param {string} [logText] @param {any[]} [rows] all rows @returns {NightNext | null}
 */
export function nightNext(run, logText = '', rows = []) {
  if (!run || run.command !== NIGHT_COMMAND || statusInfo(run.status).live) return null;
  const text = String(logText || '').split('\n').filter((l) => !isDebugLine(l)).join('\n'), said = /overnight\.py(?: --(rehearse|check|export|status))?/.exec(text);
  const mode = String((run.facts && run.facts.mode) || (/sensor_state\/tune\.py/.test(text) ? 'tune' : said ? said[1] || 'night' : ''));
  if (!mode || mode === 'status' || mode === 'export') return null;
  const known = !!(run.facts && run.facts.store) && run.rerun !== false && !run.is_job;   // its options are saved: not for a run of a terminal
  const ok = run.status === 'ok', line = ok ? '' : firstProblem(text), problem = bare(line);
  const out = nightOutcome(text);
  /** @type {NightNext} */ const next = { mode, status: '', kind: 'warn', said: '', problem, steps: [], open: null, hint: '' };
  if (mode === 'tune') return { ...next, ...tuned(run, text) };
  const live = liveNight(run, rows);
  /** @param {NightStep} step @param {string} label @param {string} byHand */
  const offer = (step, label, byHand) => {
    if (live && step !== 'rehearse') next.hint = `A run on this store is going: ${live.name}`;
    else if (known) next.steps.push({ step, label });
    else next.hint = byHand;
  };
  if (mode === 'check' && ok) {
    Object.assign(next, { status: 'checked, nothing evaluated yet', kind: 'neutral', said: 'Checked, nothing evaluated yet' });
    offer('rehearse', 'Rehearse', 'Next: set "What to do" to Rehearse in the form, then Start.');
    return next;
  }
  if (mode === 'check' || (!out.finished && run.exit_code === 2)) {   // a setting is wrong: doing the same again would not help
    return { ...next, status: mode === 'check' ? 'the check failed' : 'not started: a check failed', kind: 'fp', said: 'Nothing was evaluated', hint: 'Correct it in the form, then Start.' };
  }
  const again = 'Start the same command again: it continues and repeats nothing that is finished.';
  if (/STATUS stopped: NOTHING WAS EVALUATED/.test(text)) {
    Object.assign(next, { empty: true, status: 'nothing was evaluated', kind: 'fp', said: 'Nothing was evaluated. Correct the cause first; what is finished is kept' });
    offer('continue', 'Try again', again);
    return next;
  }
  if (!out.finished) {
    const stopped = ['interrupted', 'stopped'].includes(run.status);
    if (ok) return null;                                             // a log without its end: nothing is known
    Object.assign(next, { status: stopped ? 'stopped before the end' : 'ended before it was finished', kind: stopped ? 'warn' : 'fp', said: outcomeText(out) });
    offer('continue', 'Continue', again);
    return next;
  }
  const words = out.unfinishedParts ? (lacking(out) ? `finished, ${out.failed} without a result` : 'finished with problems') : ok ? '' : 'finished with a warning';
  next.said = outcomeText(out);
  next.status = mode === 'rehearse' ? (words ? `rehearsed, ${words}` : 'rehearsed') : words || 'finished';
  next.kind = words ? 'warn' : 'tp';
  if (out.matched) next.open = nightStore(run.facts, out.runs, out.ids);
  if (next.open) next.steps.push({ step: 'results', label: 'Show results' });
  else if (out.matched) next.hint = 'To see them: open Weak spots & queries, data source Sensor state, and choose the results store of this run.';
  // tried twice and only a few: a new start would not evaluate them again, and the results can be used (FEW in closing.py)
  if (lacking(out) && out.failed <= 0.05 * out.sequences) next.hint = next.hint || 'The results can be used: nothing has to run again';
  else if (out.unfinishedParts) offer('continue', 'Continue', again);
  else if (mode === 'rehearse' && out.matched) offer('night', 'Run the night', 'To run all: set "What to do" to Night in the form, then Start.');
  return next;
}

/** The status pill of a finished check in the runs table; null = the usual one. @param {any} run */
export function nightPill(run) {
  if (run && run.command === NIGHT_COMMAND && run.status === 'failed' && run.outcome && run.outcome.kind === 'warning') return { label: String(run.outcome.headline), kind: 'warn', title: 'It came to its end and its results can be used. The end of its log says what the warning is' };
  return run && run.command === NIGHT_COMMAND && run.status === 'ok' && run.facts && run.facts.mode === 'check'
    ? { label: 'checked', kind: 'neutral', title: 'Only checked: nothing was evaluated' } : null;
}

/** The results the runs table opens (its log, when it can be read, knows the names better: openRow in overnight_open.js); null = nothing to open. Exit 1 = the run came to its end, with a warning or with parts that failed. @param {any} run @returns {NightUse | null} */
export function nightOpen(run) {
  const ended = run && run.command === NIGHT_COMMAND && (run.status === 'ok' || run.exit_code === 1) && !statusInfo(run.status).live;
  return ended && run.facts && ['rehearse', 'night'].includes(run.facts.mode) ? nightStore(run.facts) : null;
}

/** The newest match set of one of these model runs (the list comes newest first), by id before name: results kept from an earlier run have its name. @param {any[]} sets @param {string[]} runs @param {string[]} [ids] */
export function matchSetOf(sets, runs, ids = []) {
  const all = sets || [];
  return all.find((m) => ids.includes(String(m.run_id))) || runs.map((r) => all.find((m) => String(m.run_name) === r)).find(Boolean) || null;
}
