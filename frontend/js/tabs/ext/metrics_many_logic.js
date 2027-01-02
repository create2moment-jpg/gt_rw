// @ts-check
/**
 * Three or four models at once (Query & Cohorts, data source "sensor state"), without a DOM: which runs are chosen, and the rows of their one table.
 * The choice is `a`, `b` and `more` (the third and fourth); `back` holds the table an opened pair came from, so everything that knows two runs
 * (causes, lists, weak spots, report) works on the pair as it is. Tests: tests/frontend/test_metrics_many.js.
 */
import { labelOnlyFact } from './metrics_logic.js';

export const MAX_MODELS = 4;
/** What the runs are called in texts, in their order. */
export const LETTERS = 'ABCD';

/** @typedef {{a: string, b: string, more: string[], back: {b: string, more: string[]} | null, run: string, list: string, why: string}} Choice match set ids; '' = none */

// ---------------------------------------------------------------------------------------------- the choice

/** The chosen runs in their order. @param {{a: string, b: string, more: string[]}} st @returns {string[]} */
export const chosenRuns = (st) => (st.b ? [st.a, st.b, ...st.more] : [st.a]);

/** @param {Choice} st @param {string[]} ids the first one is A */
function put(st, ids) {
  [st.a, st.b = '', ...st.more] = ids;
  st.back = null;
  if (!st.b) st.run = 'a';
  if (st.more.length) { st.list = st.why = ''; st.run = 'a'; }              // lists and causes belong to one or two runs
}

/** Another run for A or B. Of three or more, one that is chosen already as A comes first and the others stay. @param {Choice} st @param {'a' | 'b'} k @param {string} id '' for B: no comparison */
export function chooseRun(st, k, id) {
  if (k === 'a' && st.more.length && chosenRuns(st).includes(id)) { makeFirst(st, id); return; }
  st[k] = id;
  put(st, !st.b || st.a === st.b ? [st.a] : [st.a, st.b, ...st.more.filter((x) => x !== st.a && x !== st.b)]);
}

/** The run at a place from B on becomes another one; the place after the last adds it. @param {Choice} st @param {number} at @param {string} id */
export function setRunAt(st, at, id) { const ids = chosenRuns(st); ids[at] = id; put(st, ids); }

/** @param {Choice} st @param {string} id */
export function removeRun(st, id) { put(st, chosenRuns(st).filter((x) => x !== id)); }

/** @param {Choice} st @param {string} id */
export function makeFirst(st, id) { put(st, [id, ...chosenRuns(st).filter((x) => x !== id)]); }

/** One of the table against A, as two runs; `closePair` leads back. @param {Choice} st @param {string} id */
export function openPair(st, id) {
  const back = { b: st.b, more: st.more };
  put(st, [st.a, id]);
  Object.assign(st, { back, list: '', why: '', run: 'a' });
}

/** @param {Choice} st */
export function closePair(st) { if (st.back) put(st, [st.a, st.back.b, ...st.back.more]); }

/** Another match set of the same run takes its place, wherever it is chosen. @param {Choice} st @param {(id: string) => string} now */
export function replaceRuns(st, now) {
  st.a = now(st.a);
  st.b = now(st.b);
  st.more = st.more.map(now);
  if (st.back) st.back = { b: now(st.back.b), more: st.back.more.map(now) };
}

/** What was remembered, or given by another page, as far as the store has it. @param {Choice} st @param {string[]} ids of the store */
export function usableRuns(st, ids) {
  if (!ids.includes(st.a)) st.a = ids[0];
  const some = (/** @type {string[]} */ of) => [...new Set(of)].filter((x) => x !== st.a && ids.includes(x)).slice(0, MAX_MODELS - 1);
  const others = st.b ? some([st.b, ...(st.more || [])]) : [], table = st.back && others.length === 1 ? some([st.back.b, ...st.back.more]) : [];
  [st.b = '', ...st.more] = others;
  st.back = table.length > 1 && table.includes(st.b) ? { b: table[0], more: table.slice(1) } : null;
}

// ---------------------------------------------------------------------------------------------- the table

/** @typedef {{value: number | null, difference: number | null, interval: number[] | null, note: string, title: string}} Cell note: why there is no value, or what it is not */
/** @typedef {{key: string, head: string, sub: string, digits: number, unit: string, title: string}} Column */

/** @param {any} m one of `many` @returns {Column[]} */
export function columnsOf(m) {
  const metres = m.map_distances || [];
  return [
    { key: 'recall', head: 'Found', sub: 'recall', digits: 2, unit: '', title: 'Of the labelled objects, the share that was found.' },
    { key: 'precision', head: 'Correct', sub: 'precision', digits: 2, unit: '', title: 'Of the boxes, the share that is right.' },
    { key: 'f1', head: 'F1', sub: 'both in one', digits: 2, unit: '', title: 'Precision and recall in one number (harmonic mean).' },
    { key: 'fp', head: 'False boxes', sub: 'per 100 frames', digits: 1, unit: '', title: 'Boxes that belong to no object.' },
    { key: 'equal', head: 'Found', sub: "at A's number of false boxes", digits: 2, unit: '', title: 'The score limit of each model is moved until it has no more false boxes than A, so a model that only scores higher gains nothing.' },
    { key: 'map', head: 'mAP', sub: metres.length ? `mean of ${metres.join(' / ')} m` : '', digits: 2, unit: '', title: 'Average precision over all stored scores, mean of the classes and of the match distances all models have.' },
    { key: 'position', head: 'Position error', sub: 'found by all', digits: 2, unit: ' m', title: 'How far the box is from the object, seen from above: half of them are nearer. Only objects that every model found.' },
  ];
}

/** @param {any} doc @param {number} run @param {string} key @returns {string} why this model has no such number, as far as the answer says it */
function reasonOf(doc, run, key) {
  const only = labelOnlyFact(doc);
  if (only && ['precision', 'f1', 'fp'].includes(key)) return `a false box has no ${only}`;
  if (key === 'precision') return 'no boxes here';
  if (key === 'recall' || key === 'f1' || key === 'equal') return 'no objects here';
  if (key === 'position') return 'no object was found by all';
  if (key !== 'map') return '';
  if (doc.operating_point.any_class) return 'not given for "any class"';
  if (!(doc.many.map_distances || []).length) return 'no match distance that all models have';
  const a = doc.answers.find((/** @type {any} */ x) => x.run === run), ap = a && a.ap;
  return !ap ? '' : ap.available ? `shown from ${ap.min_labels} objects of one class` : String(ap.reason || '').replace(/[.\s]+$/, '');
}

/**
 * The rows of the table, one per model. Differences are "this model minus A" on the ground of all. mAP has none; the position error has no interval,
 * because the one of the pair counts other objects. @param {any} doc the answer for one kind of labels (`forKind`) @returns {{run: number, cells: Record<string, Cell>}[]}
 */
export function manyRows(doc) {
  const first = doc.many.models[0], minus = (/** @type {number | null} */ x, /** @type {number | null} */ y) => (x === null || y === null ? null : x - y);
  return doc.many.models.map((/** @type {any} */ m) => {
    const cmp = doc.pairs.find((/** @type {any} */ c) => c.b === m.run), at = (/** @type {string} */ name) => (cmp ? cmp.rows.find((/** @type {any} */ r) => r.name === name) : null);
    const same = at('same_limit'), equal = at('equal_false_boxes');
    /** @param {string} key @param {number | null | undefined} v @param {number | null} [difference] @param {any} [interval] @returns {Cell} */
    const cell = (key, v, difference = null, interval = null) => ({ value: v ?? null, difference, interval: Array.isArray(interval) ? interval : null, note: v === null || v === undefined ? reasonOf(doc, m.run, key) : '', title: '' });
    const own = (/** @type {any} */ row, /** @type {string} */ key) => (row && row.difference[key] ? row.difference[key].difference : null), iv = (/** @type {any} */ row) => (row && row.interval && row.interval.interval) || {};
    // the module gives the interval of the number of false boxes; the table shows them per 100 frames, on the same frames for all
    const some = m.fp ? m : first, scale = some.fp ? some.fp_per_100_frames / some.fp : null, fp = iv(same).fp;
    const moved = m.run === 0 ? cell('equal', m.recall) : cell('equal', equal && equal.b ? equal.b.recall : null, own(equal, 'recall'), iv(equal).recall);
    if (equal && equal.note && moved.value !== null) Object.assign(moved, { note: 'still fewer false boxes', title: equal.note });
    return { run: m.run, cells: {
      recall: cell('recall', m.recall, own(same, 'recall'), iv(same).recall), precision: cell('precision', m.precision, own(same, 'precision'), iv(same).precision), f1: cell('f1', m.f1, own(same, 'f1'), iv(same).f1),
      fp: cell('fp', m.fp_per_100_frames, own(same, 'fp_per_100_frames'), Array.isArray(fp) && scale ? fp.map((/** @type {number} */ x) => x * scale) : null),
      equal: moved, map: cell('map', m.map), position: cell('position', m.position_error_m, m.run === 0 ? null : minus(m.position_error_m, first.position_error_m)) } };
  });
}

/** A reason every row shares is said once under the table. @param {ReturnType<typeof manyRows>} rows @param {Column[]} columns @returns {{column: Column, reason: string}[]} */
export const sharedReasons = (rows, columns) => columns.flatMap((column) => { const c = rows.map((r) => r.cells[column.key]); return c[0].value === null && c[0].note && c.every((x) => x.value === null && x.note === c[0].note) ? [{ column, reason: c[0].note }] : []; });

/** What each model has that does not count here, because another one does not cover it. @param {any} doc @returns {{run: number, text: string}[]} only models that lost something */
export function lostBy(doc) {
  const n = (/** @type {number} */ x, /** @type {string} */ one, /** @type {string} */ many) => (x ? `${x.toLocaleString('en-US')} ${x === 1 ? one : many}` : '');
  return doc.many.models.map((/** @type {any} */ m) => ({ run: m.run, text: [n(m.left_out.frames, 'frame', 'frames'), n(m.left_out.labels, 'object', 'objects'), n(m.left_out.boxes, 'box', 'boxes')].filter(Boolean).join(', ') }))
    .filter((/** @type {any} */ x) => x.text);
}

/** What the first model decides for all: not what was chosen on the page. @param {any} doc @param {boolean} setChosen a sensor set was chosen @returns {string} '' when nothing */
export function firstDecides(doc, setChosen) {
  const set = doc.first_decides && doc.first_decides.sensor_set && !setChosen, own = !doc.operating_point.score_given;
  return own && set ? 'The score limits and the sensor set of A hold for all.' : own ? 'The score limits of A hold for all.' : set ? 'The sensor set of A holds for all.' : '';
}
