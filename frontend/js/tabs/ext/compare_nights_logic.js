// @ts-check
/**
 * Compare several nights: everything without a DOM. Which nights can be ticked, and what the table of all chosen models says.
 * Tests: tests/frontend/test_compare_nights.js. The dialog is compare_nights.js, the table compare_group.js, the copy backend night_compare.py.
 */
import { forKind, compareLines, detectionOf } from './metrics_logic.js';
import { runEntries, whenLabel } from './run_menu_logic.js';

/** @typedef {import('./run_menu_logic.js').Night} Night */
/** @typedef {{night: Night, name: string, when: string, title: string, facts: string, group: string, why: string, added?: boolean}} Row  added: a folder that was added by hand; group: its scene facts; why: it cannot be compared */

export const MAX_NIGHTS = 8;          // the player draws at most this many models at once (result_layers.js)

/**
 * The nights to choose from, newest first; runs that share a results folder are one row, one in the trash is left out. @param {Night[]} nights newest first
 * @param {Record<string, any> | null} infos GET launcher/nights @param {string[]} [trashed] results folders in the trash @returns {Row[]}
 */
export function nightRows(nights, infos, trashed = []) {
  return runEntries([], nights, infos, { trashed }).filter((e) => e.night).map((e) => {
    const night = /** @type {Night} */ (e.night), c = e.info && /** @type {any} */ (e.info).compare;
    return { night, name: night.name, when: e.time === null ? '' : whenLabel(e.time), title: e.title, group: c ? String(c.facts || '') : '',
      facts: [night.rehearsal ? 'rehearsal' : '', e.facts, e.folder.split(/[\\/]/).pop() || ''].filter(Boolean).join(' · '),
      why: !c ? 'its numbers are not known: restart the workbench if it was just updated' : String(c.why || '') };
  });
}

/**
 * The nights and the folders that were added by hand, newest first. An added one has no run in Run Control, so `night.use` is null.
 * @param {Night[]} nights newest first @param {{nights?: Record<string, any>, added?: Record<string, any>}} got GET launcher/nights @param {string[]} [trashed] @returns {Row[]}
 */
export function allRows(nights, got, trashed = []) {
  const own = nightRows(nights, got.nights || {}, trashed);
  const added = Object.entries(got.added || {}).map(([name, i]) => ({ name, added: true, title: String(i.title), when: i.started ? whenLabel(i.started * 1000) : '', group: String(i.compare.facts || ''), why: String(i.compare.why || ''),
    facts: ['added by hand', i.evaluated ? `${i.evaluated} recording${i.evaluated === 1 ? '' : 's'}` : '', String(i.folder).split(/[\\/]/).pop() || ''].filter(Boolean).join(' · '),
    night: /** @type {any} */ ({ name, started: i.started, config: i.title, rehearsal: false, run: null, use: null }) }));
  return [...own, ...added].sort((a, b) => (b.night.started || 0) - (a.night.started || 0));
}

/**
 * For the recording on screen: the rows that have it and are not in the list of models yet, and the names of those that are drawn now.
 * @param {Row[]} rows @param {Record<string, any>} infos with `has` and `runs` (GET launcher/nights?recording=)
 * @param {{listed: string[], shown: string[], together?: string[]}} now run ids; together: names of the rows that were put together last @returns {{rows: Row[], open: string[], alone: string[]}} alone: shown runs that are of none of the rows
 */
export function otherRows(rows, infos, now) {
  const runs = (/** @type {Row} */ r) => /** @type {string[]} */ ((infos[r.name] && infos[r.name].runs) || []);
  const open = rows.filter((r) => runs(r).some((i) => now.shown.includes(i))).map((r) => r.name);
  const more = rows.filter((r) => infos[r.name] && infos[r.name].has && !runs(r).every((i) => now.listed.includes(i)));
  const alone = now.shown.filter((i) => i && !rows.some((r) => !r.why && runs(r).includes(i)));
  const beside = (/** @type {Row} */ r) => open.length > 0 && (now.together || []).includes(r.name);             // it is in the open folder and still not listed
  return { open, alone, rows: more.map((r) => (!r.why && beside(r) ? { ...r, why: 'the same checkpoint with the same settings is in the list above' } : r)) };
}

/** Why this row cannot be ticked now; '' = it can (a ticked one can always be taken off). @param {Row} row @param {Row[]} ticked */
export function blocked(row, ticked) {
  if (row.why) return row.why;
  if (ticked.includes(row)) return '';
  return ticked.length >= MAX_NIGHTS ? `at most ${MAX_NIGHTS} nights` : '';
}

/**
 * Rows for the models on screen that belong to no night and no added folder: whatever is added, what is on screen stays.
 * @param {{run_id: string, name: string}[]} models @param {any} got GET launcher/nights @returns {Row[]}
 */
export function screenRows(models, got) {
  const open = (got && got.open) || {};
  return models.map((m) => ({ name: `open:${m.run_id}`, title: m.name, when: 'on screen', facts: String(open.folder || '').split(/[\\/]/).pop() || '', group: String(open.facts || ''), why: '',
    night: /** @type {any} */ ({ name: `open:${m.run_id}`, started: 0, config: m.name, rehearsal: false, run: null, use: null }) }));
}

/** The night whose scene facts judge all that are ticked: the first ticked one that has them here, null = none has. @param {Row[]} ticked in the order they were ticked @returns {Row | null} */
export const judgeOf = (ticked) => ticked.find((r) => r.group) || null;

/** What happens to a row with other scene facts than the rest, '' = nothing. @param {Row} row @param {Row[]} ticked */
export function rematchLine(row, ticked) {
  const judge = judgeOf(ticked);
  return judge && !row.why && row.group !== judge.group ? 'is matched with the labels of the others first (CPU only)' : '';
}

/** The night whose results folder is open. @param {Row[]} rows @param {Record<string, any> | null} infos @param {string} folder the setting @returns {string[]} */
export function nightOfFolder(rows, infos, folder) {
  const plain = (/** @type {any} */ p) => String(p || '').replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
  return folder ? rows.filter((r) => infos && infos[r.name] && plain(infos[r.name].folder) === plain(folder)).map((r) => r.name) : [];
}

/** The match sets of these runs that have one, in the order given. @param {any[]} sets metrics overview, newest first @param {string[]} runs @returns {string[]} */
export function setsOf(sets, runs) {
  return runs.map((id) => (sets || []).find((m) => String(m.run_id) === id)).filter(Boolean).map((m) => String(m.match_set_id));
}

/**
 * The models that were chosen together. They are remembered as runs: one that was not matched with the labels yet, or is matched again, then joins by itself.
 * After the page was loaded again it is all models of a folder that holds nothing but chosen nights. @template {{run_id?: string}} M
 * @param {M[]} models ready ones @param {string[] | null | undefined} runs @param {string} folder the results folder that is open @returns {M[]}
 */
export function chosenModels(models, runs, folder) {
  if (runs) return models.filter((m) => runs.includes(String(m.run_id)));
  return /[\\/]_compare[\\/]/.test(folder || '') ? models.slice(0, MAX_NIGHTS) : [];
}

/** What to say when a chosen run is not among the models: the catalogue lists the same model (checkpoint, config and limits) once. @param {any[]} all every model of the catalogue @param {string[] | null | undefined} runs @returns {string} */
export function hiddenLine(all, runs) {
  const n = (runs || []).filter((id) => !all.some((m) => String(m.run_id) === id)).length;
  return n ? `${n} of the ${/** @type {string[]} */ (runs).length} chosen results ${n === 1 ? 'is' : 'are'} not listed: the same checkpoint with the same settings is shown once.` : '';
}

/** @typedef {{found: number | null, right: number | null, recall: number | null, precision: number | null, f1: number | null, fp: number | null, ap: number | null, position: number | null}} Values */
/** @typedef {{values: Values, reference: Values, change: number | null, better: string, objects: number, kind: string}} GroupRow  change: F1, model minus reference; objects: both were counted on these */

/**
 * One model against the reference, from the answer of `metrics/run` with [reference, model]: the same numbers as the comparison of two models shows. Precision to
 * AP are counted on the frames both have; "found" and "right class" are of each model alone. @param {any} answer @param {string} kind label kind @returns {GroupRow | null}
 */
export function groupRow(answer, kind) {
  const doc = forKind(answer, kind), cmp = doc && doc.comparison;
  if (!cmp || !cmp.rows || !cmp.rows.length || doc.answers.length < 2) return null;
  const lines = Object.fromEntries(compareLines(cmp.rows[0], cmp).map((l) => [l.key, l]));
  const side = (/** @type {'a' | 'b'} */ k) => {
    const d = detectionOf(doc.answers[k === 'a' ? 0 : 1]), v = (/** @type {string} */ key) => (lines[key] ? lines[key][k] : null);
    return { found: d ? d.found : null, right: d ? d.right : null, recall: v('recall'), precision: v('precision'), f1: v('f1'), fp: v('fp'), ap: v('ap'), position: v('position_error_m') };
  };
  return { values: side('b'), reference: side('a'), change: lines.f1.difference, better: lines.f1.better, objects: cmp.common.labels, kind: doc.answers[1].label_kind || '' };
}

/**
 * The label kind for the whole table: the wanted one, else the one with most objects that every pair has. Each pair on its own would take its largest kind, and
 * rows with manual and with automatic labels would stand below each other. @param {any[]} answers of `metrics/run` @param {string} wanted @returns {string}
 */
export function commonKind(answers, wanted) {
  if (wanted) return wanted;
  const size = (/** @type {any} */ doc, /** @type {string} */ k) => doc.answers.filter((/** @type {any} */ a) => a.run === 1 && a.label_kind === k).reduce((/** @type {number} */ n, /** @type {any} */ a) => n + a.counts.labels, 0);
  const kinds = [...new Set(answers.flatMap((d) => d.answers.map((/** @type {any} */ a) => String(a.label_kind))))].filter((k) => answers.every((d) => size(d, k) > 0));
  const total = (/** @type {string} */ k) => answers.reduce((n, d) => n + size(d, k), 0);
  return kinds.sort((x, y) => total(y) - total(x))[0] || '';
}

/** Were the pairs counted on different objects? Then the rows are fair against the reference, not against each other. @param {(GroupRow | null)[]} rows */
export const unevenPairs = (rows) => new Set(rows.filter(Boolean).map((r) => /** @type {GroupRow} */ (r).objects)).size > 1;
