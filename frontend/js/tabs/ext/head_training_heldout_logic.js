// @ts-check
/**
 * Page "Head in training", the check on unseen recordings: the rows of its table and the lines of its picture. Input:
 * {heldout} or {heldout: null, why} (backend/gtdebug_backend/headstats/heldout.py). No DOM here
 * (tests/frontend/test_head_training_heldout.js).
 */

/** @typedef {{found: number, labels: number, share: number | null, change: number | null, low: number | null, high: number | null}} Group */
/** @typedef {{step: number, run: string, state: string, why: string, limit: number | null, false_per_frame: number | null, groups: Record<string, Group> | null}} Row */
/** @typedef {{heldout: any, why?: string}} Answer */

export const COMMAND = 'Run Control > Check checkpoints on unseen recordings, or: HO_TRAINING=<name> sh commands/74_check_checkpoints.sh';

/** @type {Record<string, string>} */
const NAMES = { all: 'All', far: 'Beyond 50 m', frames_1_10: 'First 10 frames', frames_11_on: 'Later frames' };
const ORDER = ['all', 'class', 'far', 'frames_1_10', 'frames_11_on'];
/** @type {Record<string, string>} */
const STATE = { ok: '', too_few: 'Too few boxes', failed: 'Failed', waiting: 'Not captured yet', captured: 'Captured' };

/** @param {string} key */
export const groupName = (key) => NAMES[key] || (key.startsWith('class:') ? key.slice(6) : key);
/** @param {any} v */
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
/** @param {number} v */
const signed = (v) => `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toFixed(1)}`;

/** The groups of any step, in reading order. @param {Row[]} rows */
export function groupKeys(rows) {
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r.groups || {})))];
  const rank = (/** @type {string} */ k) => ORDER.indexOf(k.split(':')[0]);
  return keys.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

/** One cell: the share, and below it the change against the reference with its range. @param {Group | undefined} g @param {boolean} reference */
export function cell(g, reference) {
  if (!g || !isNum(g.share)) return { value: '—', change: '', level: '', title: g ? 'no label of this group' : '' };
  const ranged = isNum(g.low) && isNum(g.high);
  const level = !ranged ? '' : /** @type {number} */ (g.low) > 0 ? 'up' : /** @type {number} */ (g.high) < 0 ? 'down' : '';
  const change = reference || !isNum(g.change) ? ''
    : `${signed(/** @type {number} */ (g.change))}${ranged ? ` (${signed(/** @type {number} */ (g.low))} to ${signed(/** @type {number} */ (g.high))})` : ''}`;
  return { value: `${/** @type {number} */ (g.share).toFixed(1)} %`, change, level, title: `${g.found} of ${g.labels} labels found` };
}

/** @param {Row} r @param {number | null} reference */
export const stepName = (r, reference) => `${r.step}${r.step === reference ? ' (reference)' : ''}`;
/** What stands instead of numbers, or beside them. @param {Row} r */
export const note = (r) => (r.state === 'ok' ? (r.why ? 'Lower bound' : '') : STATE[r.state] || r.state);

/** Share per step, one line per group of the picture (classes are only in the table). @param {Row[]} rows */
export function lines(rows) {
  const dash = /** @type {Record<string, number[] | undefined>} */ ({ all: undefined, far: [6, 3], frames_1_10: [2, 3], frames_11_on: [9, 3, 2, 3] });
  const measured = rows.filter((r) => r.groups);
  return {
    x: measured.map((r) => r.step),
    series: Object.keys(dash).filter((k) => measured.some((r) => isNum(r.groups?.[k]?.share)))
      .map((k) => ({ name: groupName(k), dash: dash[k], values: measured.map((r) => r.groups?.[k]?.share ?? null) })),
  };
}

/** What the check was made of, in one line. @param {any} d */
export function basis(d) {
  const much = `${d.recordings} recordings, ${d.frames} frames (${d.split})`;
  const at = isNum(d.false_per_frame) ? `, compared at ${d.false_per_frame.toFixed(2)} false boxes per frame` : '';
  return `${much}${at}.`;
}

/** What the reader must know before reading the numbers. @param {any} d @returns {string} */
export function warning(d) {
  if (d.status === 'running') return 'Not finished: it is still running, or it was stopped. Starting the check again goes on where it stopped.';
  if (d.status === 'partly') return 'Partly: some steps failed. Starting the check again repeats only those.';
  return d.rehearsal ? 'A rehearsal: it shows that the check runs, not which step finds more.' : '';
}
