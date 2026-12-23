// @ts-check
/**
 * "Build scene facts (no model)" in Run Control: the ways to it (the Results store card, the Sensor state folder form) and what comes after a
 * finished run (check -> build, try / build -> look at it in the player). Pure logic; the page code calls it (tests/frontend/test_scene_facts.js).
 *
 * The job (commands/64_scene_facts.sh) prints one line  SCENE_FACTS_USE {"store": ..., "data": ..., "split": ...}  at its end.
 */

import { statusInfo } from './launcher_logic.js';

export const FACTS_COMMAND = 'scene_facts';
const USE_TAG = 'SCENE_FACTS_USE ';
const SPLITS = ['TEST', 'VAL', 'TRAIN', 'TINY_VAL', 'TINY_TEST'];

/** The Run Control split name of a split folder name ("train" -> "TRAIN"), '' when the form has no such split. @param {string} name */
export function formSplit(name) {
  const s = String(name || '').trim().toUpperCase();
  const alias = /** @type {Record<string, string>} */ ({ VALIDATION: 'VAL', TRAINING: 'TRAIN' });
  const v = alias[s] || s;
  return SPLITS.includes(v) ? v : '';
}

/**
 * Put the known folders into Run Control's form for "Build scene facts" and choose that command (the launcher tab's remembered state;
 * "touched" keeps an automatic Recent setup from overwriting it). Empty values are not written. The mode is always the safe one: Check.
 * @param {Record<string, any>} launcherState ctx.tabState('launcher') @param {{store?: string, data?: string, split?: string}} known
 */
export function applyToLauncher(launcherState, known) {
  const put = /** @type {Record<string, string>} */ ({ FACTS_MODE: 'check' });
  if (known.store) put.FACTS_STORE = known.store;
  if (known.data) put.FACTS_DATA = known.data;
  const split = formSplit(known.split || '');
  if (split) put.FACTS_SPLIT = split;
  launcherState.command = FACTS_COMMAND;
  launcherState.values = launcherState.values || {};
  launcherState.touched = launcherState.touched || {};
  launcherState.values[FACTS_COMMAND] = { ...(launcherState.values[FACTS_COMMAND] || {}), ...put };
  launcherState.touched[FACTS_COMMAND] = true;
  return put;
}

/** The last SCENE_FACTS_USE line of a log: {store, data, split} or null. @param {string} text */
export function factsUseOf(text) {
  const at = String(text || '').lastIndexOf(USE_TAG);
  if (at < 0) return null;
  const line = text.slice(at + USE_TAG.length).split('\n')[0].trim();
  try {
    const o = JSON.parse(line);
    return o && typeof o.store === 'string' && o.store ? { store: o.store, data: String(o.data || ''), split: String(o.split || '') } : null;
  } catch { return null; }
}

/** The settings "Open in player" and "Show results" save (through the same route as the folder form). ``base``: ``store`` is the results folder of one model, and the
 *  scene facts are there. @param {{store: string, data: string, split: string, base?: string}} use */
export function useSettings(use) {
  /** @type {Record<string, any>} */ const v = { 'sensor_state.enabled': true, 'sensor_state.store_folder': use.base || use.store, 'sensor_state.results_folder': use.base ? use.store : '' };
  if (use.data) v['sensor_state.dataset_folder'] = use.data;
  if (use.split) v['sensor_state.split'] = use.split;
  return v;
}

/** @typedef {{store: string, data: string, split: string}} FactsUse the store of a run, its dataset folder and the split folder */
/**
 * @typedef {Object} FactsNext
 * @property {'check' | 'try' | 'build' | ''} mode '' = not known (an old log without its first lines)
 * @property {string} status what the run did, in words ('' = the usual "finished")
 * @property {string} build label of the button that starts the build with the run's values, '' = no such button
 * @property {FactsUse | null} open what "Open in player" shows, null = nothing to open
 * @property {string} hint what to do by hand when there is no button
 * @property {boolean} [model] a finished build: the next step is a model run on this store (overnight_logic.js modelValues)
 */

/** The dataset's folder name of a Run Control split ("TEST" -> "test"). @param {string} split */
export const splitFolder = (split) => (formSplit(split) || String(split || '').trim()).toLowerCase();

/**
 * The store a run wrote to (or checked), from the options on its row; null when they are not known. A try has its own store beside the real one.
 * @param {any} facts the row's ``facts`` @returns {FactsUse | null}
 */
export function factsStore(facts) {
  if (!facts || !facts.store) return null;
  return { store: `${facts.store}${facts.mode === 'try' ? '_rehearsal' : ''}`, data: String(facts.data || ''), split: splitFolder(facts.split) };
}

/** The plan of a run from its log or its row: how many sequences it chose and how many are not in the store yet. @param {string} text */
function planOf(text) {
  const all = [...String(text || '').matchAll(/(\d+) sequences chosen; .*?(\d+) still to compute/g)];
  const m = all[all.length - 1];
  return m ? { chosen: Number(m[1]), todo: Number(m[2]) } : null;
}

/** A folder without the slash at its end; the root stays. @param {any} s */
export const bareFolder = (s) => String(s || '').trim().replace(/(?!^)[\\/]+$/, '');

/** The same folder, written with or without a slash at its end? An empty one is never the same. @param {any} a @param {any} b */
export function sameFolder(a, b) {
  return !!bareFolder(a) && bareFolder(a) === bareFolder(b);
}

/** The builds of a store among the rows of the runs table. @param {string} store @param {any[]} rows */
const buildsOf = (store, rows) => (rows || []).filter((r) => r && r.command === FACTS_COMMAND && r.facts && r.facts.mode === 'build' && sameFolder(r.facts.store, store));

/** The build of this store that is running now (a second one would use the same work files), else null. @param {string} store @param {any[]} rows */
export function liveBuild(store, rows) {
  return buildsOf(store, rows).find((r) => statusInfo(r.status).live) || null;
}

/** The newest ended build of the same store, dataset and split that was started after this run, else null. @param {any} run @param {any[]} rows */
function buildSince(run, rows) {
  const f = run.facts || {};
  const later = buildsOf(f.store, rows).filter((r) => !statusInfo(r.status).live && r.started > run.started && r.facts.data === f.data && r.facts.split === f.split);
  return later.sort((a, b) => b.started - a.started)[0] || null;
}

/**
 * What a FINISHED "Build scene facts" run means and what to do next; null for every other run. The mode comes from the options the run was
 * started with (the row's ``facts``), else from the command line at the top of its log.
 * What was built since then counts too: an old check must not say "nothing built yet" or start a second build of a store beside a running one.
 * @param {any} run a row of the runs table @param {string} [logText] @param {any[]} [rows] all rows of the runs table @returns {FactsNext | null}
 */
export function factsNext(run, logText = '', rows = []) {
  const next = nextOf(run, logText);
  if (!next || next.mode === 'build' || !run.facts) return next;
  const live = liveBuild(run.facts.store, rows);
  const since = live ? null : buildSince(run, rows);
  const check = next.mode === 'check' && !next.open;   // a check that found work to do
  if (live) return { ...next, status: check ? 'checked, a build is running' : next.status, build: '', hint: `A build of this store is running: ${live.name}` };
  if (!since) return next;
  const ok = since.status === 'ok';
  return { ...next, status: !check ? next.status : ok ? 'checked, built since then' : 'checked, a build since then did not finish',
    open: check && ok ? factsStore(run.facts) : next.open,
    build: next.build && (ok ? 'Build what is missing' : 'Continue the build') };
}

/** The next step from the run alone. @param {any} run @param {string} logText @returns {FactsNext | null} */
function nextOf(run, logText) {
  if (!factsEnded(run)) return null;
  const text = String(logText || '');
  const known = !!(run.facts && run.facts.store && run.facts.data) && run.rerun !== false && !run.is_job;   // its options are saved: not for a run of a terminal
  const said = /--mode (check|try|build)\b/.exec(text);
  const mode = /** @type {FactsNext['mode']} */ ((run.facts && run.facts.mode) || (said ? said[1] : ''));
  const store = factsUseOf(text) || factsStore(run.facts);
  const plan = planOf(text) || planOf(run.plan);
  const byHand = 'To build: set "What to do" to Build in the form, then Start.';
  if (mode === 'check') {
    if (plan && plan.todo === 0) {
      return { mode, status: 'checked, everything is already built', build: '', open: store, hint: store ? '' : 'All facts are in the store already.' };
    }
    const some = plan && plan.todo < plan.chosen;   // "nothing built yet" would be wrong
    return { mode, status: some ? `checked, ${plan.todo} of ${plan.chosen} sequences still to build` : 'checked, nothing built yet',
      build: known ? 'Build now' : '', open: null, hint: known ? '' : byHand };
  }
  if (mode === 'try') {
    const done = /sequences done: (\d+) of/.exec(text);
    const n = done ? Number(done[1]) : plan ? plan.chosen : 0;
    return { mode, status: n ? `tried on ${n} sequence${n === 1 ? '' : 's'}` : 'tried on a few sequences',
      build: known ? (run.facts.sequences ? 'Build' : 'Build all') : '', open: store, hint: known ? '' : byHand };
  }
  if (run.status !== 'ok') {   // some sequences failed: the others are in the store and can be looked at
    const s = [...text.matchAll(/sequences done: (\d+) of (\d+)/g)].pop(), use = factsUseOf(text);
    if (mode !== 'build' || !s || !Number(s[1]) || !use) return null;
    return { mode, status: `built, ${Number(s[2]) - Number(s[1])} sequences failed`, build: known ? 'Try the rest again' : '', open: use, hint: '', model: true };
  }
  return store ? { mode, status: '', build: '', open: store, hint: '', model: mode === 'build' } : null;
}

/** A scene facts run that came to its end: finished, or finished with some sequences that failed (exit code 1). @param {any} run */
export function factsEnded(run) {
  return !!run && run.command === FACTS_COMMAND && (run.status === 'ok' || (run.status === 'failed' && run.exit_code === 1));
}

/** What a finished build or try made, in words, from its log: "5 of 5 sequences · 5849 labelled objects"; '' = the log does not say. @param {string} text */
export function factsDone(text) {
  const last = (/** @type {RegExp} */ re) => [...String(text || '').matchAll(re)].pop();
  const s = last(/sequences done: (\d+) of (\d+)/g), n = last(/labelled objects in the store: (\d+)/g);
  return s ? `${s[1]} of ${s[2]} sequences${n ? ` · ${n[1]} labelled objects` : ''}` : '';
}

/** The form values of a run started before: its values over the defaults (only fields the form has), then what is different this time.
 * @param {Record<string, string>} defaults every field of the form @param {Record<string, string>} values @param {Record<string, string>} change */
export function valuesOfRun(defaults, values, change) {
  const out = { ...defaults };
  for (const k of Object.keys(out)) if (typeof values[k] === 'string') out[k] = values[k];
  return { ...out, ...change };
}

/** The form values that build what a check or a try looked at. @param {Record<string, string>} defaults @param {Record<string, string>} values */
export const buildValues = (defaults, values) => valuesOfRun(defaults, values, { FACTS_MODE: 'build' });

/** The status pill of a finished check in the runs table; null = the usual one. @param {any} run */
export function factsPill(run) {
  return run && run.command === FACTS_COMMAND && run.status === 'ok' && run.facts && run.facts.mode === 'check'
    ? { label: 'checked', kind: 'neutral', title: 'Only checked: nothing was built' } : null;
}

/** The store the runs table opens for a finished try or build; null = nothing to open. @param {any} run @returns {FactsUse | null} */
export function factsOpen(run) {
  const mode = factsEnded(run) && run.facts ? run.facts.mode : '';
  return mode === 'try' || mode === 'build' ? factsStore(run.facts) : null;
}

/** The recordings of a store that have facts, by key. @param {any[]} recordings the answer of the recordings route @returns {Set<string>} */
export function withFacts(recordings) {
  return new Set((recordings || []).filter((r) => r && r.objects > 0).map((r) => r.recording_key));
}

/**
 * The first sequence of a run whose recording has facts (a sequence names its recording by its split hash), null = none.
 * @param {any[]} sequences of the run's manifest @param {Set<string>} have @param {string | null} [not] a recording to leave out
 * @returns {{seq: string, recording: string} | null}
 */
export function firstWithFacts(sequences, have, not = null) {
  const q = (sequences || []).find((x) => x.split_sha && x.split_sha !== not && have.has(x.split_sha));
  return q ? { seq: q.id, recording: q.split_sha } : null;
}
