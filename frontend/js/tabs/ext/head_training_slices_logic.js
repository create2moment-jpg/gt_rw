// @ts-check
/**
 * Page "Head in training", the parts that look closer: loss and hits by class, distance and size, class mix, time and own
 * motion, sensor signal, the pair and the unseen recordings. What the tables and sentences say; no DOM here
 * (tests/frontend/test_head_training_slices.js).
 */
import { kindName, percent, number } from './head_training_ledger_logic.js';

/** @param {any} v */
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

/** One line for a part this ledger does not have. @param {any} ledger @param {string} what */
export const notRecorded = (ledger, what) => `${what}: not recorded (${ledger.start.extras === undefined ? 'older training' : 'switched off or failed'}).`;

/** @param {any} slices @param {number} i */
export const className = (slices, i) => slices.classes[i] || `class ${i}`;

/** Column heads of the bins between the edges. @param {number[]} edges */
export const binNames = (edges) => [`under ${edges[0]} m`, ...edges.slice(1).map((e, i) => `${edges[i]} to ${e} m`), `${edges[edges.length - 1]} m and more`];

/** @param {any} slices @param {'distance' | 'size'} view */
const rowsOf = (slices, view) => (view === 'size' ? slices.length : slices.rows);

/** The kinds of label that have a cell. @param {any} slices @returns {string[]} */
export function sliceKinds(slices) {
  const order = ['manual', 'auto', 'both', 'unknown'];
  return [...new Set(/** @type {string[]} */ (slices.rows.map((/** @type {any} */ r) => r.kind)))].sort((a, b) => order.indexOf(a) - order.indexOf(b));
}

/** @typedef {{found: string, labels: number, grey: boolean, note: string, other: string}} Cell */

/** Class x distance (or size) of one kind of label. A cell without labels is null; a grey one says "few".
 * @param {any} slices @param {'distance' | 'size'} view @param {string} kind @param {any} [other] slices of the other training */
export function sliceTable(slices, view, kind, other) {
  const key = view === 'size' ? 'length' : 'range';
  const head = binNames(slices.bins[key === 'range' ? 'range' : 'length']);
  const mine = rowsOf(slices, view).filter((/** @type {any} */ r) => r.kind === kind);
  const theirs = other ? rowsOf(other, view).filter((/** @type {any} */ r) => r.kind === kind) : [];
  const classes = [...new Set(/** @type {number[]} */ (mine.map((/** @type {any} */ r) => r.class)))].sort((a, b) => a - b);
  return {
    head: ['Class', ...head],
    rows: classes.map((c) => ({
      name: className(slices, c),
      cells: head.map((_, b) => {
        const r = mine.find((/** @type {any} */ q) => q.class === c && q[key] === b);
        if (!r) return null;
        // the other training may count its classes differently: match by name
        const o = theirs.find((/** @type {any} */ q) => className(other, q.class) === className(slices, c) && q[key] === b);
        return /** @type {Cell} */ ({
          found: percent(r.found), labels: r.labels, grey: r.grey,
          note: `loss per label ${number(r.obj)}, distance ${number(r.dist)} m${isNum(r.false) ? `, ${r.false} false boxes` : ''}`,
          other: other ? (!o ? 'no labels' : o.grey ? 'few' : percent(o.found)) : '',
        });
      }),
    })),
  };
}

/** Classes in the labels: one line per class that any kind has, one column per kind; a class that one kind lacks says so. @param {any} slices @returns {{head: string[], rows: string[][]}} */
export function classMix(slices) {
  const seen = /** @type {Record<string, number[]>} */ (slices.seen);
  const kinds = Object.keys(seen), total = kinds.map((k) => seen[k].reduce((a, b) => a + b, 0));
  /** @type {string[][]} */
  const rows = [];
  for (let i = 0; i < Math.max(0, ...kinds.map((k) => seen[k].length)); i += 1) {
    if (!kinds.some((k) => seen[k][i])) continue;
    rows.push([className(slices, i), ...kinds.map((k, j) => (seen[k][i] ? `${percent(seen[k][i] / total[j], 1)} (${seen[k][i]})` : 'none'))]);
  }
  return { head: ['Class', ...kinds.map(kindName)], rows };
}

/** @param {any} signal */
export const signalRows = (signal) => signal.rows.map((/** @type {any} */ r) => [kindName(r.kind), r.sensor, String(r.frames), percent(r.off / r.frames, 1), percent(r.silent / r.frames, 1)]);

const WHAT = /** @type {Record<string, [string, string]>} */ ({
  bad_step: ['missing, negative or unusual time step', 's'], mismatch: ['time step does not match the timestamps', 's off'],
  too_fast: ['impossible speed', 'm/s'], no_reset: ['another recording, no fresh start', 'place in clip'],
});

/** @param {any} example of time: {what, value} */
export function timeExample(example) {
  const [words, unit] = WHAT[example.what] || [example.what, ''];
  return [words, example.value === null ? 'none' : `${number(example.value)} ${unit}`.trim()];
}

/** The sentence that answers "is a difference real": the pair first, else the settings. @param {any} pair @param {string} otherwise */
export const pairSentence = (pair, otherwise) => (pair && pair.said.length ? pair.said[0] : otherwise);

/** Sentences of the check on unseen recordings of the chosen trainings. @param {Array<[string, any]>} answers [training, answer] */
export const unseenSentences = (answers) => answers.flatMap(([run, a]) => (a && a.heldout ? a.heldout.sentences.map((/** @type {string} */ s) => `${run}: ${s}`) : []));
