// @ts-check
/** The block "Data quality: what would we lose?" of the page GT quality in words: which run counts, its state, the next step, the rows of its tables. Pure functions. Tests: tests/frontend/test_data_quality.js. */
import { GROUPS } from './gt_quality_logic.js';

export const REPORT = 'report/data_quality.json';
const LIVE = ['running', 'stopping', 'starting'];
const NAMES = /** @type {Map<string, string>} */ (new Map(GROUPS.flatMap((g) => g.rules.map((r) => [r.id, r.name]))));
const n = (/** @type {number} */ v) => v.toLocaleString('en-US');

/** @param {string} count */
export const faultName = (count) => NAMES.get(count) || count.replace(/_/g, ' ');

/** A share that never hides a few behind 0 %. @param {number} part @param {number} [whole] */
export function percent(part, whole = 1) {
  if (!whole) return '–';
  const p = 100 * part / whole;
  return !part ? '0 %' : p < 0.1 ? '< 0.1 %' : p < 10 ? `${p.toFixed(1)} %` : `${Math.round(p)} %`;
}

/**
 * The runs the block needs. A label check counts when it was a Run over all recordings, not a Try or a selection, and came to its end. @param {any[]} runs rows of Run Control, newest first
 * @returns {{last: any, shown: any, checks: any[], labels: any, labelsLive: boolean, selection: any}} the newest start, the newest one with a result, the finished label checks and the newest of them, whether one is running, and the newest one that finished on a selection only
 */
export function lossRuns(runs) {
  const mine = runs.filter((r) => r.command === 'data_quality'), files = (/** @type {any} */ r) => r.report_files || [];
  const all = runs.filter((r) => r.command === 'dataset_check' && r.facts && r.facts.check === 'label_quality' && r.facts.mode === 'run');
  const whole = (/** @type {any} */ r) => r.facts.labels === 'all' && ['', '0'].includes(r.facts.recordings || ''), labels = all.filter(whole);
  const checks = labels.filter((r) => r.status === 'ok' && files(r).includes('report/dataset_check.json'));
  return { last: mine[0] || null, shown: mine.find((r) => files(r).includes(REPORT)) || null,
    checks, labels: checks[0] || null, labelsLive: labels.some((r) => LIVE.includes(r.status)), selection: all.find((r) => r.status === 'ok' && !whole(r)) || null };
}

const splitOf = (/** @type {any} */ page) => (partOf(page.report).train ? 'TRAIN' : 'VAL');

/** Whether a label check of the same split came to its end after the shown result was started, so that the result may not have its numbers. @param {ReturnType<typeof lossRuns>} found @param {any} page */
export const labelsNewer = ({ shown, checks }, page) => checks.some((r) => String(r.facts.split).toUpperCase() === splitOf(page) && r.ended > shown.started);

/**
 * The label check over everything, in the result folder of an earlier one, so that it goes on there: the one the shown result was made from, else the newest.
 * Results of older rules cannot go on, so their folder stays empty. @param {ReturnType<typeof lossRuns>} found @param {any} page @returns {Record<string, string>}
 */
export function labelForm({ shown, labels, selection }, page) {
  const near = (labels || selection || {}).facts || {}, used = page && shown.facts && shown.facts.results;
  const out = !used ? near.out : page.rules === 'older' ? '' : used.replace(/[\\/]label_quality[\\/]*$/, ''), split = page ? splitOf(page) : near.split;
  return { DCHECK_NAME: 'label_quality', DCHECK_MODE: 'run', DCHECK_LABELS: 'all', DCHECK_RECORDINGS: '', ...(out === undefined ? {} : { DCHECK_OUT: out }), ...(split ? { DCHECK_SPLIT: split } : {}) };
}

/** @param {any} doc */
const partial = (doc) => doc.missing + doc.failed > 0;

export const dayOf = (/** @type {number} */ s) => new Date(s * 1000).toLocaleDateString([], { day: 'numeric', month: 'short' });

/** @param {ReturnType<typeof lossRuns>} found @param {any} page the report file of the shown run, or nothing @returns {{text: string, live: boolean}} */
export function lossState(found, page) {
  const { last, shown, labels, labelsLive } = found;
  if (last && LIVE.includes(last.status)) return { text: 'Running', live: true };
  if (last && last !== shown) return { text: ['failed', 'lost'].includes(last.status) ? 'The last start failed' : 'Stopped before it had a result', live: false };
  if (page) {
    const doc = page.report, day = shown.started ? dayOf(shown.started) : '';
    return { text: [partial(doc) ? 'Partial' : '', doc.list_written ? 'List written' : doc.mode === 'select' ? 'No list written' : 'Report only', day].filter(Boolean).join(' · '), live: false };
  }
  if (labels) return { text: 'Not run yet', live: false };
  return { text: labelsLive ? 'The label check is still running' : 'Needs the label check first', live: false };
}

/** The part of the report that is shown: the training splits, or the validation splits when only they were measured. @param {any} doc @returns {{part: any, train: boolean}} */
export const partOf = (doc) => (doc.usages.train ? { part: doc.usages.train, train: true } : { part: doc.usages.val, train: false });

const ORDER = ['piles up', 'spread evenly', 'too few to tell'];
/** The faults of one kind of labels, those that pile up first. @param {any} part @param {string} kind @returns {{rows: any[], none: string[]}} */
export function faults(part, kind) {
  const all = part.spread.filter((/** @type {any} */ r) => r.labels === kind), rows = all.filter((/** @type {any} */ r) => r.fired);
  rows.sort((/** @type {any} */ a, /** @type {any} */ b) => ORDER.indexOf(a.verdict) - ORDER.indexOf(b.verdict) || b.fired / b.checked - a.fired / a.checked);
  return { rows, none: all.filter((/** @type {any} */ r) => !r.fired).map((/** @type {any} */ r) => faultName(r.count)) };
}

const STATUS = { not_measurable: 'cannot be judged', failed: 'failed to read', missing: 'missing, not measured yet', not_applicable: 'not concerned, always used' };
/** What was not measured, with the reasons, one line each. @param {any} part @returns {string[]} */
export function gaps(part) {
  return Object.values(part.checks).flatMap((/** @type {any} */ c) => Object.entries(STATUS).filter(([key]) => c.status[key]).map(([key, words]) => {
    const why = Object.entries(c.why[key] || {}).map(([text, count]) => `${n(/** @type {number} */ (count))} × ${text}`).join(', ');
    return `${n(c.status[key])} ${words}${why ? `: ${why}` : ''}`;
  }));
}

/** A row of the group tables in words. @param {{group: string, value: string}} r */
export function groupName(r) {
  if (r.group === 'all') return 'All splits';
  const name = r.group === 'label_kind' ? 'labels' : r.group.replace(/_/g, ' ');
  return `${name[0].toUpperCase()}${name.slice(1)}: ${r.value}`;
}

/** What to do now: one sentence, and the buttons that go with it. @param {any} page @returns {{text: string, go: ('labels' | 'form' | 'policy' | 'guide')[]}} */
export function nextStep(page) {
  const doc = page.report, open = partial(doc), again = page.rules === 'older' ? 'run the label check again in a new result folder: with other rules it cannot continue' : 'start the label check again: it continues with what is missing';
  if (doc.list_written) return { text: 'Give the list to the training. The guide shows how, how to check that it worked, and how to undo it.', go: ['guide'] };
  if (doc.mode === 'select') return { text: `Change the policy so that the reasons above no longer hold${open ? `, or ${again}` : ''}. Then decide again.`, go: open ? ['labels', 'form', 'policy'] : ['form', 'policy'] };
  if (open) return { text: `${again[0].toUpperCase()}${again.slice(1)}. Then look again.`, go: ['labels', 'form'] };
  const piles = [...new Set(partOf(doc).part.spread.filter((/** @type {any} */ r) => r.verdict === 'piles up').map((/** @type {any} */ r) => faultName(r.count)))];
  if (piles.length && !doc.blocked.length) return { text: `Look at 30 cases each of: ${piles.join(', ')}. worst.csv in the report folder of the label check names the recordings. If they are real faults, click the fault to see what a limit would cost, and write a policy.`, go: ['policy', 'form'] };
  return { text: page.next ? page.next[0].toUpperCase() + page.next.slice(1) : '', go: doc.blocked.length ? ['form', 'policy'] : [] };
}
