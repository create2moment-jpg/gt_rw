// @ts-check
/**
 * Result layers, the picker: choose a sequence, see which models were computed for it, tick the ones to compare (RESULT_LAYERS.md section 4,
 * STORAGE.md section 4).
 *
 * As a dialog (the panel of the player, the card "Results store"):
 *     openPicker({ ...the options below, onClose? })      -> close()
 * In a place of the page:
 *     const p = mountPicker(host, { base, current, selected, onCompare, onlyTicked?, onLook?, colorOf?, fetchImpl? })     -> { setCurrent, reload, selection, destroy }
 *   base      backend origin ('' = same origin); the list is one request:  GET <base>/api/x/result_layers/catalogue  (catalogue.py, shape below)
 *   current   recording key of the player now (the picker starts there, else at the first sequence); p.setCurrent(key) when the player moves
 *   selected  model ids ticked at the start (e.g. the layers now in the player); the picker remembers the ticks when you pick another sequence
 *   onlyTicked  start with "Only sequences that all ticked models have"
 *   onCompare(recordingKey, modelIds)   "Compare selected": the ticked models that have this sequence (match set ids = layer ids, 2 or more)
 *   onMore()  "Add other runs …": every run has a results folder of its own and this list shows the open one; without it the button is left out
 *   onLook()  a name, role or "about" was changed here, or an import became ready
 *   colorOf(slot) -> css colour of a model slot (default: Okabe-Ito, as the style of the layers); the line style comes from the model
 *   p.reload() after an import; p.selection() -> the ticked ids; p.destroy()
 * Catalogue answer: see the header of backend result_layers/catalogue.py. A null in meta is "not recorded": left out of the row, told once in Details.
 * The pure logic below needs no page and is tested in tests/frontend/test_result_layers_picker.js; what is said about a model is result_layers_model.js.
 */
import { h, clear } from '../../core/util.js';
import { EditorSlot, META_FIELDS, createPrepare, detailList, explanation, injectModelStyles, lineSwatch, lookEditor, metaText, modelNames, outsideText, plural, rowMeta, sequenceName, waitingOf } from './result_layers_model.js';
import { injectResultLayersStyles } from './result_layers_style.js';

/** @typedef {{model_family: string | null, config_name: string | null, checkpoint_sha256: string | null, change_note: string | null, created_utc: string | null,
 *   source_kind: string | null, lowest_score: number | null, max_boxes: number | null, sensors: string | null, training_step: string | null, training_data: string | null,
 *   training_run?: string | null, checkpoint_name?: string | null, tags?: string | null, remark?: string | null, other_file?: boolean}} Meta */
/** @typedef {{id: string, run_id: string, model_key: string, name: string, role: string, slot: number, line: string, about?: string, state: 'ready' | 'not_matched', note: string | null,
 *   n_recordings: number, imported?: number | null, waiting?: number, not_in_facts?: number, matched_version?: string | null, bytes?: number, matching_bytes?: number, family?: string, limits?: any, distances: number[], release_limit: number | null,
 *   release_limit_per_class: boolean, synthetic?: boolean, meta: Meta}} Model */
/** @typedef {{recording_key: string, frames: number | null, labelled: boolean, layers: Record<string, number>, waiting?: string[], replaced?: string[], words?: string[], labelled_s?: number | null,
 *   labelled_frames?: number | null}} Rec */
/** @typedef {{name: string, path: string, rehearsal: boolean, changed_utc: string | null, dataset_folder: boolean, bytes: {boxes: number, matching: number},
 *   facts: {id: string, created_utc: string | null, dataset_name: string | null, recordings: number, frames: number | null, bytes: number, complete: boolean} | null, facts_path?: string}} StoreDoc  facts_path: only of a results folder, the store with its scene facts */
/** @typedef {{version?: number, dataset_version?: string | null, models: Model[], recordings: Rec[], words?: string, store?: StoreDoc}} Catalogue */
/** @typedef {{rec: Rec, n: number}} SeqRow  n = models that computed this sequence */
/** @typedef {{model: Model, here: 'here' | 'absent' | 'waiting' | 'replaced' | 'unmatched', evaluated: number, rec: Rec | undefined, selected: boolean}} ModelRow
 *   replaced: it was computed and matched here, but a newer import of the same model family is the one that counts;
 *   waiting: its boxes for this sequence are in the store, but not connected with the labels; unmatched: the same is true for the whole import */

export const MAX_ROWS = 400;
export const MAX_COMPARE = 8;         // the player draws at most this many models at once
export const OKABE = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#999999'];
const WORDS_AGAIN_MS = 1500;          // the words of the sequences are still being read: ask again

// ------------------------------------------------------------------------------------------------ logic (no page needed)
/** Labelled time: "4.2 s", "3.5 min". @param {number} s */
const duration = (s) => (s < 90 ? `${Number(s.toFixed(1))} s` : `${Number((s / 60).toFixed(1))} min`);

/** What a sequence is, in words: road type, time of day, weather, labelled time. Only what the scene facts have. @param {Rec} r */
export function sequenceWords(r) {
  return [...(r.words || []), r.labelled_s ? `${duration(r.labelled_s)} labelled` : '', r.labelled ? '' : 'no labels'].filter(Boolean).join(' · ');
}

/**
 * Sequences to list. query: every word must be in the key or in the words of the sequence (any case; a pasted key works); minModels: at least that
 * many models computed it; mustHave: model ids that all have it (the reverse filter). Most models first, then by key.
 * @param {Catalogue} cat @param {{query?: string, minModels?: number, mustHave?: Iterable<string>}} [f] @returns {SeqRow[]}
 */
export function sequenceRows(cat, f = {}) {
  const q = (f.query || '').toLowerCase().split(/[\s,·]+/).filter(Boolean), min = f.minModels || 0, must = [...(f.mustHave || [])];
  /** @type {SeqRow[]} */ const out = [];
  for (const rec of cat.recordings) {
    if (q.length) {
      const text = `sequence ${rec.recording_key} ${sequenceWords(rec)}`.toLowerCase();
      if (!q.every((w) => text.includes(w))) continue;
    }
    const n = Object.keys(rec.layers).length;
    if (n < min || !must.every((id) => (rec.layers[id] || 0) > 0 || (rec.replaced || []).includes(id))) continue;
    out.push({ rec, n });
  }
  return out.sort((a, b) => b.n - a.n || (a.rec.recording_key < b.rec.recording_key ? -1 : 1));
}

/**
 * The models for one sequence: those that computed it first, then those a newer import replaced here, then those whose boxes for it wait for the labels, then those that did not compute it,
 * then the imports that are not ready at all. Catalogue order inside each group.
 * @param {Catalogue} cat @param {string} key @param {Set<string>} selected @returns {ModelRow[]}
 */
export function modelRows(cat, key, selected) {
  const rec = cat.recordings.find((r) => r.recording_key === key), waits = new Set(rec ? rec.waiting || [] : []);
  const rank = { here: 0, replaced: 1, waiting: 2, absent: 3, unmatched: 4 }, old = new Set(rec ? rec.replaced || [] : []);
  const rows = cat.models.map((model, i) => {
    const evaluated = rec && model.state === 'ready' ? rec.layers[model.id] || 0 : 0;
    /** @type {ModelRow['here']} */ const here = model.state !== 'ready' ? 'unmatched' : evaluated > 0 ? 'here' : old.has(model.id) ? 'replaced' : waits.has(model.id) ? 'waiting' : 'absent';
    return { i, row: /** @type {ModelRow} */ ({ model, here, evaluated, rec, selected: selected.has(model.id) }) };
  });
  return rows.sort((a, b) => rank[a.row.here] - rank[b.row.here] || a.i - b.i).map((x) => x.row);
}

/**
 * What "Compare selected" would open for this sequence: the ticked models that have it (in catalogue order), the ticked ones that do not, and
 * whether there are too few (a comparison needs two).
 * @param {Catalogue} cat @param {string} key @param {Set<string>} selected
 * @returns {{ids: string[], missing: Model[], ready: boolean}}
 */
export function compareChoice(cat, key, selected) {
  const rows = modelRows(cat, key, selected).filter((r) => r.selected);
  const ids = cat.models.filter((m) => rows.some((r) => r.model.id === m.id && r.here === 'here')).map((m) => m.id);
  return { ids, missing: rows.filter((r) => r.here !== 'here').map((r) => r.model), ready: ids.length >= 2 && ids.length <= MAX_COMPARE };
}

/**
 * Meta fields whose value is not the same in all of these models (two or more). "Not recorded" in one and a value in another differs;
 * "not recorded" in all does not. The day of the import and the kind of file it was read from are no difference of the model.
 * @param {Model[]} models @returns {Set<string>}
 */
export function metaDiff(models) {
  /** @type {Set<string>} */ const out = new Set();
  if (models.length < 2) return out;
  for (const f of META_FIELDS) if (f.key !== 'created_utc' && f.key !== 'source_kind' && new Set(models.map((m) => metaText(m, f.key))).size > 1) out.add(f.key);
  return out;
}

/** What a model has of the sequence: `full`, `312 of 400 labelled frames`, `not ready`, `–`, with a sentence for it. @param {ModelRow} r @returns {{word: string, why: string}} */
export function cellOf(r) {
  if (r.here === 'unmatched' || r.here === 'waiting') return { word: 'not ready', why: 'Its boxes are in the store, but not connected with the labels yet.' };
  if (r.here === 'replaced') return { word: 'newer import used', why: 'This model was computed for this sequence, but a newer import of it covers the sequence too: that one is compared.' };
  if (r.here === 'absent' || !r.rec) return { word: '–', why: 'This model was not computed for this sequence.' };
  const labelled = r.rec.labelled_frames ?? null, all = r.rec.frames, kind = labelled !== null && labelled === all ? 'labelled frames' : 'frames';
  if (all !== null && r.evaluated >= all) return { word: 'full', why: `All ${all} ${kind} of this sequence.` };
  return { word: `${r.evaluated}${all === null ? '' : ` of ${all}`} ${kind}`, why: 'The model did not run on the other frames: they count neither as found nor as missed.' };
}

/** Model ids still in the catalogue (a selection must not keep ids of models that are gone). @param {Catalogue} cat @param {Iterable<string>} ids */
export function keepKnown(cat, ids) {
  const known = new Set(cat.models.filter((m) => m.state === 'ready').map((m) => m.id));
  return new Set([...ids].filter((i) => known.has(i)));
}

// ------------------------------------------------------------------------------------------------ backend
export class CatalogueApi {
  /** @param {string} base @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** An error has `status` and `fix` (what the backend says has to be set). @returns {Promise<Catalogue>} */
  async catalogue() {
    const data = await this.get('catalogue');
    if (!data || !Array.isArray(data.models) || !Array.isArray(data.recordings)) throw new Error('The model list has an unexpected shape.');
    return data;
  }

  /** @param {string} route a GET route of the result layers @returns {Promise<any>} */
  get(route) { return this.ask(route, { cache: 'no-store' }); }

  /** @param {string} route @param {any} doc @returns {Promise<any>} */
  post(route, doc) { return this.ask(route, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) }); }

  /** @param {string} route @param {any} init @returns {Promise<any>} */
  async ask(route, init) {
    const res = await this.fetch(`${this.base}/api/x/result_layers/${route}`, init);
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) {
      const env = (data && data.error) || {};
      throw Object.assign(new Error(env.message || `${res.status} ${res.statusText}`), { status: res.status, fix: (env.details && env.details.fix) || '' });
    }
    return data;
  }
}

// ------------------------------------------------------------------------------------------------ the page
const CSS = `
.rlp { display: grid; grid-template-columns: minmax(280px, 4fr) minmax(360px, 6fr); gap: 10px 22px; font-size: var(--fs-md); }
.rlp > .rlp-top { grid-column: 1 / -1; display: flex; flex-direction: column; gap: 8px; }
.rlp-col { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.rlp h4 { margin: 0; font-size: var(--fs-md); font-weight: 650; display: flex; align-items: center; gap: 8px; min-height: 22px; }
.rlp h4 small { font-weight: 400; color: var(--text-dim); font-size: var(--fs-sm); }
.rlp-tools { display: flex; flex-direction: column; gap: 6px; font-size: var(--fs-sm); color: var(--text-dim); }
.rlp-tools .input { width: 100%; box-sizing: border-box; height: 28px; }
.rlp-tools label { display: flex; gap: 6px; align-items: center; }
.rlp-list { display: flex; flex-direction: column; background: var(--fill); border-radius: 10px; overflow: auto; max-height: 48vh; }
.rlp-list > * { flex: none; }
.rlp-seq { text-align: left; border: 0; border-bottom: 0.5px solid var(--border); background: transparent; color: var(--text); font: inherit; padding: 7px 12px; cursor: pointer; display: grid; grid-template-columns: 1fr auto; gap: 1px 10px; }
.rlp-seq:last-child, .rlp-model:last-child { border-bottom: 0; }
.rlp-seq b { font-weight: 550; } .rlp-seq .sub { grid-column: 1 / -1; } .rlp-seq .sub::first-letter { text-transform: uppercase; }
.rlp-seq .sub, .rlp-seq .n, .rlp-sub { font-size: var(--fs-sm); color: var(--text-dim); }
.rlp-seq:hover { background: var(--fill); } .rlp-seq:focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
.rlp-seq[aria-selected="true"] { background: var(--accent); color: var(--accent-ink); } .rlp-seq[aria-selected="true"] .sub, .rlp-seq[aria-selected="true"] .n { color: inherit; opacity: .85; }
.rlp-model { display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto; gap: 2px 9px; align-items: center; padding: 8px 10px 8px 12px; border-bottom: 0.5px solid var(--border); }
.rlp-model > .wide { grid-column: 3 / -1; min-width: 0; }
.rlp-model:not(.here) .rlp-name { color: var(--text-dim); } .rlp-model:not(.here) svg { opacity: .5; }
.rlp-title { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; } .rlp-name { font-weight: 600; overflow-wrap: anywhere; }
.rlp-end { display: flex; align-items: center; gap: 6px; font-size: var(--fs-sm); font-variant-numeric: tabular-nums; } .rlp-end .late { color: var(--warn); } .rlp-end .none { color: var(--text-dim); }
.rlp-about { font-size: var(--fs-sm); line-height: 1.4; overflow-wrap: anywhere; }
.rlp-meta { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 6px; font-size: var(--fs-sm); color: var(--text-dim); }
.rlp-meta > span + span::before { content: "·"; margin-right: 6px; display: inline-block; }
.rlp-meta .diff { color: var(--text); text-decoration: underline dotted; text-underline-offset: 3px; }
.rlp-link { border: 0; background: none; color: var(--accent); font: inherit; font-size: var(--fs-sm); padding: 0; cursor: pointer; } .rlp-link:hover { text-decoration: underline; }
.rlp-foot { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; } .rlp-foot .spacer { flex: 1; }
.rlp-warn { font-size: var(--fs-sm); color: var(--warn); }
.rlp-err { color: var(--err); font-size: var(--fs-sm); }
.rlp-empty { padding: 12px; color: var(--text-dim); font-size: var(--fs-sm); line-height: 1.5; }
@media (max-width: 720px) { .rlp { grid-template-columns: minmax(0, 1fr); } }
`;

/** @typedef {{base?: string, current?: string, selected?: Iterable<string>, onlyTicked?: boolean, onCompare: (recordingKey: string, ids: string[]) => void, onLook?: () => void, onMore?: () => void,
 *   colorOf?: (slot: number) => string, fetchImpl?: typeof fetch}} PickerOptions */

/**
 * Mount the picker into `host`. Returns {setCurrent, reload, selection, destroy}.
 * @param {HTMLElement} host @param {PickerOptions} o
 */
export function mountPicker(host, o) {
  injectModelStyles();
  const api = new CatalogueApi(o.base || '', o.fetchImpl);
  const colorOf = o.colorOf || ((slot) => OKABE[((slot % OKABE.length) + OKABE.length) % OKABE.length]);
  /** @type {{cat: Catalogue | null, key: string, selected: Set<string>, q: string, two: boolean, all: boolean, error: string, loading: boolean, help: boolean, open: Set<string>}} */
  const st = { cat: null, key: o.current || '', selected: new Set(o.selected || []), q: '', two: false, all: !!o.onlyTicked, error: '', loading: true, help: false, open: new Set() };
  const editor = new EditorSlot();        // by run id: it stays when the import is matched
  let dead = false;
  /** @type {ReturnType<typeof setTimeout> | null} */ let again = null;
  const style = h('style', null, CSS);
  const root = h('div', { class: 'rlp' });
  const prepare = createPrepare({ base: o.base, fetchImpl: o.fetchImpl, done: () => { if (o.onLook) o.onLook(); void reload(); } });
  host.append(style, root);
  const cat = () => /** @type {Catalogue} */ (st.cat);

  /** @param {boolean} [quiet] only the words of the sequences are new: nothing on screen is disturbed when it fails */
  async function reload(quiet = false) {
    if (again) { clearTimeout(again); again = null; }
    if (!quiet) { st.loading = true; st.error = ''; draw(); }
    try {
      const got = await api.catalogue();
      if (dead) return;
      st.cat = got;
      st.selected = keepKnown(got, st.selected);
      if (!got.recordings.some((r) => r.recording_key === st.key)) {
        const first = sequenceRows(got, { mustHave: st.all ? st.selected : [] })[0];
        st.key = first ? first.rec.recording_key : '';
      }
      if (got.words === 'reading') again = setTimeout(() => { void reload(true); }, WORDS_AGAIN_MS);
    } catch (e) {
      if (dead || quiet) return;
      st.error = String(/** @type {any} */ (e).message || e);
    }
    st.loading = false;
    draw(true);
  }

  /** @param {string} id */
  function toggle(id) {
    if (st.selected.has(id)) st.selected.delete(id); else st.selected.add(id);
    draw();
  }

  /** @param {HTMLElement} list @param {KeyboardEvent} e arrow keys move between the rows of a list */
  function arrows(list, e) {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const items = /** @type {HTMLElement[]} */ ([...list.querySelectorAll('[data-nav]')]);
    const i = items.indexOf(/** @type {HTMLElement} */ (document.activeElement));
    if (i < 0) return;
    const j = Math.max(0, Math.min(items.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)));
    if (items[j]) { e.preventDefault(); items[j].focus(); }
  }

  const check = (/** @type {string} */ id, /** @type {boolean} */ on, /** @type {boolean} */ off, /** @type {(v: boolean) => void} */ set, /** @type {string} */ text) => h('label', null,
    h('input', { type: 'checkbox', id, checked: on, disabled: off, onchange: (/** @type {Event} */ e) => { set(/** @type {HTMLInputElement} */ (e.target).checked); draw(); } }), text);

  function drawSequences() {
    const every = cat().recordings.length, rows = sequenceRows(cat(), { query: st.q, minModels: st.two ? 2 : 0, mustHave: st.all ? st.selected : [] });
    const search = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input', placeholder: 'Search: urban, night, rain, or a key', 'aria-label': 'Search sequence', value: st.q }));
    search.addEventListener('input', () => { st.q = search.value; draw(true); });
    const list = h('div', { class: 'rlp-list', role: 'listbox', 'aria-label': 'Sequences', dataset: { list: 'sequences' } },
      ...rows.slice(0, MAX_ROWS).map((s) => {
        const k = s.rec.recording_key, words = sequenceWords(s.rec);
        return h('button', { type: 'button', class: 'rlp-seq', role: 'option', 'aria-selected': k === st.key ? 'true' : 'false', title: k, dataset: { nav: '1', key: k }, onclick: () => { st.key = k; draw(); } },
          h('b', null, sequenceName(k)), h('span', { class: 'n' }, s.n ? plural(s.n, 'model') : 'no model'), h('span', { class: 'sub' }, words || (s.rec.frames === null ? '' : plural(s.rec.frames, 'frame'))));
      }),
      rows.length ? null : h('div', { class: 'rlp-empty' }, !every ? 'No scene facts yet. The models are listed, but they can be compared only after the scene facts were computed from the original data.'
        : st.all && st.selected.size ? 'No sequence has all ticked models.' : 'No sequence matches.'),
      rows.length > MAX_ROWS ? h('div', { class: 'rlp-empty' }, `Showing ${MAX_ROWS} of ${rows.length}. Narrow the search.`) : null);
    list.addEventListener('keydown', (e) => arrows(list, e));
    return h('div', { class: 'rlp-col' }, h('h4', null, '1. Sequence', h('small', null, rows.length === every ? String(every) : `${rows.length} of ${every}`)),
      h('div', { class: 'rlp-tools' }, search, check('rlp-two', st.two, false, (v) => { st.two = v; }, 'Computed by at least 2 models'),
        check('rlp-all', st.all, st.selected.size === 0, (v) => { st.all = v; }, 'Only sequences that all ticked models have')), list);
  }

  /** @param {ModelRow} r @param {Map<string, {name: string, line: string}>} names @param {Set<string>} diff */
  function modelRow(r, names, diff) {
    const m = r.model, id = `rlp-${m.id}`, shown = names.get(m.id) || { name: m.name, line: m.line }, mark = r.selected && r.here === 'here', cell = cellOf(r), open = st.open.has(m.id), late = waitingOf(m);
    const link = (/** @type {string} */ what, /** @type {string} */ text, /** @type {() => void} */ onclick, /** @type {any} */ more) => h('span', null, h('button', { class: 'rlp-link', type: 'button', id: `${id}-${what}`, onclick, ...more }, text));
    return h('div', { class: `rlp-model ${r.here}` },
      h('input', { type: 'checkbox', id, checked: r.selected, disabled: r.here === 'unmatched', dataset: { nav: '1' }, onchange: () => toggle(m.id) }), lineSwatch(colorOf(m.slot), shown.line),
      h('div', { class: 'rlp-title' }, h('label', { for: id, class: 'rlp-name' }, shown.name), m.role ? h('span', { class: 'rlm-role' }, m.role) : null,
        m.synthetic ? h('span', { class: 'rlm-tag', title: 'Made from the labels with known noise, not a real model' }, 'synthetic') : null),
      h('div', { class: 'rlp-end' }, h('span', { class: cell.word === 'not ready' ? 'late' : cell.word === '–' || r.here === 'replaced' ? 'none' : '', title: cell.why }, cell.word),
        h('button', { class: 'btn btn-icon', type: 'button', id: `${id}-edit`, title: 'Name, role and a note about this model', 'aria-label': `Edit ${shown.name}`, 'aria-expanded': String(editor.key === m.run_id),
          onclick: () => { if (editor.key === m.run_id) editor.close(); else openEditor(m); draw(); } }, '✎')),
      m.about ? h('div', { class: 'wide rlp-about' }, m.about) : null,
      h('div', { class: 'wide rlp-meta' }, ...rowMeta(m).map((x) => h('span', { class: mark && diff.has(x.key) ? 'diff' : '' }, x.text)),
        link('details', open ? 'Hide details' : 'Details', () => { if (open) st.open.delete(m.id); else st.open.add(m.id); draw(); }, { 'aria-expanded': String(open) }),
        late && cat().dataset_version !== null ? link('prepare', m.state === 'ready' ? `Prepare the other ${late}` : 'Prepare', () => prepare.ask(m.run_id, shown.name), { title: 'Connect its boxes with the labels' }) : null,
        outsideText(m) ? h('span', null, outsideText(m)) : null),
      open ? h('div', { class: 'wide' }, detailList(m, mark ? diff : undefined)) : null,
      editor.key === m.run_id ? h('div', { class: 'wide' }, editor.el) : null);
  }

  /** @param {Model} m */
  function openEditor(m) {
    editor.open(m.run_id, lookEditor(m, { base: o.base, fetchImpl: o.fetchImpl, close: () => { editor.close(); draw(); },
      saved: (look) => { for (const x of cat().models) if (x.model_key === m.model_key) Object.assign(x, look); editor.close(); draw(); if (o.onLook) o.onLook(); } }));
  }

  function drawModels() {
    const rows = modelRows(cat(), st.key, st.selected), choice = compareChoice(cat(), st.key, st.selected), names = modelNames(cat().models);
    const diff = metaDiff(rows.filter((r) => r.selected && r.here === 'here').map((r) => r.model)), rec = cat().recordings.find((r) => r.recording_key === st.key);
    const list = h('div', { class: 'rlp-list', role: 'group', 'aria-label': 'Models of this sequence', dataset: { list: 'models' } }, ...rows.map((r) => modelRow(r, names, diff)));
    list.addEventListener('keydown', (e) => arrows(list, e));
    const go = h('button', { type: 'button', class: 'btn btn-primary', disabled: !choice.ready, onclick: () => o.onCompare(st.key, choice.ids) }, 'Compare selected');
    const nameOf = (/** @type {ModelRow} */ r) => (names.get(r.model.id) || r.model).name, off = rows.filter((r) => r.selected && r.here !== 'here');
    const missing = off.filter((r) => r.here !== 'replaced').map(nameOf), older = off.filter((r) => r.here === 'replaced').map(nameOf);
    return h('div', { class: 'rlp-col' }, h('h4', null, '2. Models', rec ? h('small', null, `for ${sequenceName(st.key)}${rec.frames === null ? '' : `, ${plural(rec.frames, 'frame')}`}`) : null),
      prepare.el, list,
      missing.length ? h('div', { class: 'rlp-warn', role: 'status' }, `Missing here: ${missing.join(', ')}.`) : null,
      older.length ? h('div', { class: 'rlp-warn', role: 'status' }, `A newer import is used here instead of: ${older.join(', ')}.`) : null,
      diff.size ? h('div', { class: 'rlp-sub' }, `The ticked models differ in: ${META_FIELDS.filter((f) => diff.has(f.key)).map((f) => f.label.toLowerCase()).join(', ')}.`) : null,
      h('div', { class: 'rlp-foot' }, go, h('span', { class: 'rlp-sub', role: 'status' }, choice.ready ? `${choice.ids.length} models` : choice.ids.length > MAX_COMPARE ? `${choice.ids.length} models are ticked; the player shows at most ${MAX_COMPARE} at once.` : 'Tick two or more models that have this sequence.'),
        h('span', { class: 'spacer' }), h('button', { type: 'button', class: 'btn', onclick: () => { void reload(); } }, 'Reload list')),
      o.onMore ? h('div', { class: 'rlp-foot' }, h('button', { type: 'button', class: 'btn', onclick: o.onMore }, 'Add other runs …'), h('span', { class: 'rlp-sub' }, 'This list shows the run that is open. Tick more of your runs to see them together.')) : null);
  }

  /** @param {boolean} [keepSearch] the search box keeps its focus while the list changes */
  function draw(keepSearch = false) {
    if (dead) return;
    const active = document.activeElement && root.contains(document.activeElement) ? /** @type {HTMLElement} */ (document.activeElement) : null;
    const had = keepSearch && active && active.matches('input[type=search]') ? /** @type {HTMLInputElement} */ (active) : null, pos = had ? had.selectionStart : null;
    const focusId = active && !had ? active.id || (active.dataset && active.dataset.key) || '' : '';
    editor.hold();
    const scroll = new Map([...root.querySelectorAll('[data-list]')].map((x) => [/** @type {HTMLElement} */ (x).dataset.list, x.scrollTop]));
    clear(root);
    const top = (/** @type {any[]} */ ...xs) => root.append(h('div', { class: 'rlp-top' }, ...xs));
    if (st.error) { top(h('div', { class: 'rlp-err', role: 'alert' }, st.error), h('div', null, h('button', { type: 'button', class: 'btn', onclick: () => { void reload(); } }, 'Try again'))); return; }
    if (!st.cat) { top(h('div', { class: 'rlp-sub' }, st.loading ? 'Loading the models …' : 'No model list.')); return; }
    top(h('div', { class: 'rlp-foot rlp-sub' }, h('span', null, 'Pick a sequence, tick models that were computed for it, and compare them in the player.'),
      h('button', { class: 'btn btn-icon rlm-help', type: 'button', id: 'rlp-help', title: 'What is stored, in one minute', 'aria-label': 'What is stored', 'aria-expanded': String(st.help), onclick: () => { st.help = !st.help; draw(); } }, '?')),
    st.help ? explanation() : null);
    if (!st.cat.models.length) { top(h('div', { class: 'rlp-sub' }, 'No model results in the store yet. Use Add results to import the output folder of an evaluation.')); return; }
    root.append(drawSequences(), drawModels());
    for (const x of root.querySelectorAll('[data-list]')) x.scrollTop = scroll.get(/** @type {HTMLElement} */ (x).dataset.list) || 0;
    if (!scroll.size) { const at = root.querySelector('.rlp-seq[aria-selected="true"]'); if (at) at.scrollIntoView({ block: 'nearest' }); }
    if (had) {
      const next = /** @type {HTMLInputElement | null} */ (root.querySelector('input[type=search]'));
      if (next) { next.focus(); if (pos !== null) next.setSelectionRange(pos, pos); }
    } else if (focusId) {
      const el = /** @type {HTMLElement | null} */ (root.querySelector(`[id="${CSS_escape(focusId)}"], [data-key="${CSS_escape(focusId)}"]`));
      if (el) el.focus({ preventScroll: true });
    }
    editor.restore();
  }

  void reload();
  void prepare.watch();
  return {
    /** @param {string} key */
    setCurrent(key) { st.key = key; draw(); },
    reload,
    selection: () => [...st.selected],
    destroy() { dead = true; if (again) clearTimeout(again); prepare.destroy(); style.remove(); root.remove(); },
  };
}

/**
 * The picker as a dialog over the page. @param {PickerOptions & {onClose?: () => void}} o @returns {() => void} close
 */
export function openPicker(o) {
  injectResultLayersStyles();
  const host = h('div', { class: 'rl-dialog-body' });
  const box = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'rl-dialog', 'aria-label': 'Choose the models to compare' },
    h('div', { class: 'rl-head' }, h('b', null, 'Compare models'), h('span', { class: 'spacer' }), h('button', { class: 'btn btn-icon', type: 'button', 'aria-label': 'Close', title: 'Close (Esc)', onclick: () => box.close() }, '✕')), host));
  box.addEventListener('keydown', (x) => x.stopPropagation());        // the shortcuts of the workbench stay out, and Esc closes the dialog
  document.body.append(box);
  const more = o.onMore;
  const picker = mountPicker(host, { ...o, onMore: more && (() => { box.close(); more(); }), onCompare: (key, ids) => { box.close(); o.onCompare(key, ids); } });
  box.addEventListener('close', () => { picker.destroy(); box.remove(); if (o.onClose) o.onClose(); });
  box.showModal();
  return () => box.close();
}

/** @param {string} s @returns {string} */
function CSS_escape(s) { return s.replace(/["\\]/g, '\\$&'); }
