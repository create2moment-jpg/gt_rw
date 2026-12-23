// @ts-check
/**
 * Overview: everything without a DOM. Which page is shown (nothing / scene facts / models / capture) and its sentences.
 * The data: GET /api/x/sensor_state, GET /api/x/result_layers/catalogue, the captures and the running commands.
 * Tests: tests/frontend/test_overview_logic.js. Design: worklog/gui_experience.md section 2.
 */

/** @typedef {import('./ext/result_layers_picker.js').Model} Model */
/** @typedef {import('./ext/result_layers_picker.js').Catalogue} Catalogue */
/** @typedef {{name: string, command?: string, title?: string, status: string, started?: number}} Run a row of Run Control */
/** @typedef {{message: string, action: 'folder' | 'again'}} Problem why the results store cannot be shown */
/**
 * @typedef {Object} OverviewState
 * @property {'nothing' | 'facts' | 'one' | 'many' | 'capture'} state
 * @property {'store' | 'capture'} subject
 * @property {boolean} both  there are scene facts and captures: the page offers the switch
 * @property {Model[]} models  ready ones, newest first
 * @property {Model[]} other  matched with another data version only: listed, not selectable
 * @property {string | null} a
 * @property {string | null} b  the model compared with
 * @property {Run | null} running
 * @property {Problem | null} problem
 */

const count = (/** @type {number} */ n, /** @type {string} */ word) => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`;

/** Models whose numbers can be asked for, newest first. @param {Catalogue | null} catalogue @returns {Model[]} */
export function readyModels(catalogue) {
  return ((catalogue && catalogue.models) || []).filter((m) => m.state === 'ready' && m.n_recordings > 0).reverse();
}

/** Models that are not ready, or ready for a part only: none is left out silently. @param {Catalogue | null} catalogue */
export function notReady(catalogue) {
  return ((catalogue && catalogue.models) || []).filter((m) => m.state !== 'ready' || (/** @type {any} */ (m).waiting || 0) > 0).reverse();
}

/** Models that were matched with another version of the data than the one shown. @param {Catalogue | null} catalogue */
export function otherVersion(catalogue) {
  const version = catalogue && catalogue.dataset_version;
  return ((catalogue && catalogue.models) || []).filter((m) => {
    const made = /** @type {any} */ (m).matched_version;
    return m.state !== 'ready' && !!made && !!version && made !== version;
  }).reverse();
}

/** What is said about a model that is not (fully) ready. @param {Model} m @param {string} name */
export function notReadyLine(m, name) {
  const waiting = /** @type {any} */ (m).waiting || 0;
  return m.state === 'ready' ? `${name}: labels not connected yet for ${count(waiting, 'sequence')}` : `${name}: boxes are stored, labels not connected yet`;
}

/**
 * Why the store cannot be shown, or null. A store folder that is not set is no problem: there is no store yet.
 * @param {any} status @param {any} statusError @param {any} catalogueError @returns {Problem | null}
 */
export function storeProblem(status, statusError, catalogueError) {
  if (statusError) return { message: `The results store cannot be checked: ${statusError.message || statusError}`, action: 'again' };
  if (!status || !status.enabled || !String((status.settings && status.settings.store_folder) || '').trim()) return null;
  if (status.store && status.store.state !== 'ok') return { message: String(status.store.message || 'The results store cannot be read.'), action: 'folder' };
  if (catalogueError) return { message: `The results store cannot be read: ${catalogueError.message || catalogueError}`, action: 'again' };
  return null;
}

/**
 * @param {{status: any, statusError?: any, catalogue: Catalogue | null, catalogueError: any, captures: any[], live: Run[],
 *   choice?: {subject?: string, a?: string | null, b?: string | null}}} input  status null: the plug-in is off; choice: what the user picked
 * @returns {OverviewState}
 */
export function overviewState({ status, statusError, catalogue, catalogueError, captures, live, choice = {} }) {
  const facts = !!(catalogue && catalogue.store && catalogue.store.facts);
  const has = captures.length > 0;
  const models = readyModels(catalogue);
  const other = otherVersion(catalogue);
  const ids = models.map((m) => m.id);
  const a = choice.a && ids.includes(choice.a) ? choice.a : ids[0] || null;
  const b = choice.b && choice.b !== a && ids.includes(choice.b) ? choice.b : null;
  const capture = facts ? has && choice.subject === 'capture' : has;
  const state = capture ? 'capture' : !facts ? 'nothing' : !models.length ? 'facts' : models.length === 1 ? 'one' : 'many';
  return { state, subject: capture ? 'capture' : 'store', both: facts && has, models, other, a, b, running: live[0] || null, problem: storeProblem(status, statusError, catalogueError) };
}

/** "Scene facts are ready: 340 sequences, 1,200 frames · name, version 1a2b3c4d". @param {Catalogue} catalogue */
export function factsLine(catalogue) {
  const f = /** @type {any} */ (catalogue.store && catalogue.store.facts) || {};
  const data = [f.dataset_name, catalogue.dataset_version ? `version ${catalogue.dataset_version.slice(0, 8)}` : ''].filter(Boolean).join(', ');
  const size = [typeof f.recordings === 'number' ? count(f.recordings, 'sequence') : '', f.frames ? count(f.frames, 'frame') : ''].filter(Boolean).join(', ');
  return [`Scene facts are ready${size ? `: ${size}` : ''}`, data].filter(Boolean).join(' · ');
}

/** "{command title} is running · started {HH:MM}". @param {Run} run */
export function runningLine(run) {
  const at = run.started ? new Date(run.started * 1000) : null;
  const time = at ? `${String(at.getHours()).padStart(2, '0')}:${String(at.getMinutes()).padStart(2, '0')}` : '';
  return `${run.title || run.command || run.name} is running${time ? ` · started ${time}` : ''}`;
}

/** The recording with the most missed objects in the answer of `metrics/run` with `by: 'recording_key'`, or null. @param {any} answer one run's answer */
export function worstSequence(answer) {
  const rows = ((answer && answer.by) || []).filter((/** @type {any} */ r) => r.fn > 0);
  rows.sort((/** @type {any} */ x, /** @type {any} */ y) => y.fn - x.fn || (y.fp || 0) - (x.fp || 0));
  return rows.length ? String(rows[0].group) : null;
}

/**
 * The table of question 3: one row per class with objects or false boxes, most objects first. @param {any} answer one run's answer with `by: 'class'`
 * @returns {{name: string, objects: number, found: number, missed: number, false: number | null, recall: number | null, precision: number | null}[]}
 */
export function classRows(answer) {
  return ((answer && answer.by) || []).filter((/** @type {any} */ r) => r.labels || r.fp).map((/** @type {any} */ r) => ({
    name: String(r.group), objects: r.labels, found: r.tp, missed: r.fn, false: r.fp ?? null, recall: r.recall ?? null, precision: r.precision ?? null,
  })).sort((/** @type {any} */ x, /** @type {any} */ y) => y.objects - x.objects);
}

/** A condition that selects one class in the query view. @param {string} name */
export const classCondition = (name) => `class = '${name.replace(/'/g, "''")}'`;

/**
 * The rows of question 2: with one model the most costly situations of its misses, with two the situations that are clearly better or worse.
 * @param {any} doc answer of `metrics/weakspots` @param {number} n @returns {{kind: 'misses' | 'changed', rows: any[]}}
 */
export function topWeak(doc, n) {
  const changed = doc && doc.compare && doc.compare.misses;
  if (changed) return { kind: 'changed', rows: changed.rows.filter((/** @type {any} */ r) => r.verdict !== 'no clear change').slice(0, n) };
  return { kind: 'misses', rows: ((doc && doc.misses && doc.misses.rows) || []).slice(0, n) };
}

/** The label kinds an answer has, the one with the most objects first. @param {any} doc answer of `metrics/run` */
export function labelKinds(doc) {
  const size = (/** @type {any} */ a) => a.counts.labels + a.unknown.labels;
  const own = ((doc && doc.answers) || []).filter((/** @type {any} */ a) => a.run === 0 && a.label_kind).sort((/** @type {any} */ x, /** @type {any} */ y) => size(y) - size(x));
  return [...new Set(own.map((/** @type {any} */ a) => String(a.label_kind)))];
}
