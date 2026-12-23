// @ts-check
/**
 * "Take over an earlier model run" in Run Control (commands/65_take_run.sh): a run of a store that several models share gets a results folder of its
 * own, without a GPU. The values of its form, and what comes after it (matched: show the results; not matched: match again). Pure logic.
 */
import { statusInfo } from './launcher_logic.js';
import { firstProblem } from './overnight_logic.js';
import { bareFolder } from './scene_facts_logic.js';

export const TAKE_COMMAND = 'take_run';
const USE_TAG = 'TAKE_RUN_USE ';

/** A folder name out of the name of a run: what the command and every file system accept. @param {string} name */
export function folderName(name) {
  return String(name || '').trim().replace(/[^A-Za-z0-9_.-]+/g, '_').replace(/^[._-]+|[._-]+$/g, '').slice(0, 80) || 'model';
}

/** The form for one run of a store. The store holds the scene facts too, so it is both ends. @param {string} store @param {{run_id: string, name: string}} run @returns {Record<string, string>} */
export function takeValues(store, run) {
  return { TAKE_MODE: 'take', TAKE_FROM: store, TAKE_RUN: run.run_id, TAKE_STORE: `${bareFolder(store)}_results/${folderName(run.name)}`, TAKE_BASE: store };
}

/** The run a finished job names in its log; null = none. @param {string} text @returns {{run_id: string, run_name: string} | null} */
export function takenRun(text) {
  const at = String(text || '').lastIndexOf(USE_TAG);
  if (at < 0) return null;
  try {
    const o = JSON.parse(text.slice(at + USE_TAG.length).split('\n')[0]);
    return o && typeof o.run_id === 'string' ? { run_id: o.run_id, run_name: String(o.run_name || '') } : null;
  } catch { return null; }
}

/** What "Show results" opens after such a job. @param {any} facts @param {string} [text] its log @returns {import('./overnight_logic.js').NightUse | null} */
export function takenStore(facts, text = '') {
  if (!facts || !facts.store || !facts.base) return null;
  const run = takenRun(text);
  return { store: bareFolder(facts.store), base: bareFolder(facts.base), data: '', split: '', runs: [(run && run.run_name) || String(facts.run || '')], ids: [run ? run.run_id : String(facts.run || '')] };
}

/**
 * What an ended job means and what to do next; null for one that is still going and for other commands.
 * @param {any} run a row of the runs table @param {string} [logText] @returns {import('./overnight_logic.js').NightNext | null}
 */
export function takeNext(run, logText = '') {
  if (!run || run.command !== TAKE_COMMAND || statusInfo(run.status).live) return null;
  const mode = (run.facts && run.facts.mode) || 'take', known = !!(run.facts && run.facts.store) && run.rerun !== false && !run.is_job;
  /** @type {import('./overnight_logic.js').NightNext} */ const next = { mode, status: '', kind: 'warn', said: '', problem: '', steps: [], open: null, hint: '' };
  if (run.status === 'ok') {
    next.open = takenStore(run.facts, logText);
    return { ...next, status: mode === 'match' ? 'matched' : 'taken over', kind: 'tp', said: mode === 'match' ? 'The run is matched to these scene facts' : 'The run has its own results folder now', steps: next.open ? [{ step: 'results', label: 'Show results' }] : [] };
  }
  if (mode === 'take' && run.exit_code === 1) {
    return { ...next, status: 'taken over, not matched yet', said: 'The boxes are there, but they were matched to other scene facts',
      ...(known ? { steps: [{ step: 'match', label: 'Match again (CPU)' }] } : { hint: 'Next: set "What to do" to Match again in the form, then Start.' }) };
  }
  next.problem = firstProblem(logText).replace(/^(\d\d:\d\d:\d\d\s+)+/, '').trim();
  if (run.exit_code === 2) return { ...next, status: 'not started: a check failed', kind: 'fp', said: 'Nothing was taken over', hint: 'Correct it in the form, then Start.' };
  return { ...next, status: 'ended before it was finished', said: 'Not finished', ...(known ? { steps: [{ step: 'continue', label: 'Continue' }] } : { hint: 'Start the same command again: it continues.' }) };
}

/** The results the runs table opens for a finished job; null = nothing. @param {any} run */
export function takeOpen(run) {
  return run && run.command === TAKE_COMMAND && run.status === 'ok' ? takenStore(run.facts) : null;
}
