// @ts-check
/**
 * Result layers, the picker: choose a sequence, see which models were computed for it, tick the ones to compare (RESULT_LAYERS.md section 4).
 *
 * FOR THE PANEL (ext/result_layers.js): mount it where the layer list lives (a popover or a section of the player, no new tab):
 *     const p = mountPicker(host, { base, current, selected, onCompare, colorOf?, fetchImpl? })     -> { setCurrent, reload, selection, destroy }
 *   base      backend origin ('' = same origin); the one route it reads is  GET <base>/api/x/result_layers/catalogue  (catalogue.py, shape below)
 *   current   recording key of the player now (the picker starts there); p.setCurrent(key) when the player moves
 *   selected  model ids ticked at the start (e.g. the layers now in the player); the picker remembers the ticks when you pick another sequence
 *   onCompare(recordingKey, modelIds)   "Compare selected": the ticked models that have this sequence (match set ids = layer ids, 2 or more)
 *   colorOf(slot) -> css colour of a model slot (default: Okabe-Ito, as the style of the layers); the line style comes from the model
 *   p.reload() after an import; p.selection() -> the ticked ids; p.destroy()
 * Catalogue answer (backend result_layers/catalogue.py): {models: [{id, run_id, model_key, name, role, slot, line, state: 'ready' | 'not_matched',
 *   note, n_recordings, distances, release_limit, release_limit_per_class, meta: {model_family, config_name, checkpoint_sha256, change_note,
 *   created_utc, source_kind, lowest_score, max_boxes, sensors, training_step, training_data}}], recordings: [{recording_key, frames, labelled,
 *   layers: {model id: evaluated frames}}]}. A null in meta is "not recorded".
 * The pure logic below needs no page and is tested in tests/frontend/test_result_layers_picker.js.
 */
import { h, clear } from '../../core/util.js';

/** @typedef {{model_family: string | null, config_name: string | null, checkpoint_sha256: string | null, change_note: string | null, created_utc: string | null,
 *   source_kind: string | null, lowest_score: number | null, max_boxes: number | null, sensors: string | null, training_step: string | null, training_data: string | null}} Meta */
/** @typedef {{id: string, run_id: string, model_key: string, name: string, role: string, slot: number, line: string, state: 'ready' | 'not_matched', note: string | null,
 *   n_recordings: number, distances: number[], release_limit: number | null, release_limit_per_class: boolean, synthetic?: boolean, meta: Meta}} Model */
/** @typedef {{recording_key: string, frames: number | null, labelled: boolean, layers: Record<string, number>}} Rec */
/** @typedef {{version?: number, dataset_version?: string, models: Model[], recordings: Rec[]}} Catalogue */
/** @typedef {{rec: Rec, n: number}} SeqRow  n = models that computed this sequence */
/** @typedef {{model: Model, here: 'here' | 'absent' | 'unmatched', evaluated: number, frames: number | null, selected: boolean}} ModelRow */

export const NOT_RECORDED = 'not recorded';
export const MAX_ROWS = 400;
export const MAX_COMPARE = 8;         // the player draws at most this many models at once
export const OKABE = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#999999'];
/** Meta fields in the order shown. `main`: in the row itself, the rest under "Details". */
export const META_FIELDS = /** @type {const} */ ([
  { key: 'model_family', label: 'Model family', main: true }, { key: 'config_name', label: 'Config', main: true },
  { key: 'checkpoint_sha256', label: 'Checkpoint', main: true }, { key: 'change_note', label: 'Change note', main: true },
  { key: 'created_utc', label: 'Imported', main: true }, { key: 'source_kind', label: 'Source', main: false },
  { key: 'lowest_score', label: 'Lowest stored score', main: false }, { key: 'max_boxes', label: 'Most boxes per frame', main: false },
  { key: 'sensors', label: 'Sensors', main: false }, { key: 'training_step', label: 'Training step', main: false }, { key: 'training_data', label: 'Training data', main: false },
]);

// ------------------------------------------------------------------------------------------------ logic (no page needed)
/** Recording keys are hashes: show the start and the end, the title carries the whole key. @param {string} k */
export function shortKey(k) { return k.length > 16 ? `${k.slice(0, 8)}…${k.slice(-4)}` : k; }

/**
 * Sequences to list. query: part of the key (any case); minModels: at least that many models computed it; mustHave: model ids that all have it
 * (the reverse filter). Most models first, then by key.
 * @param {Catalogue} cat @param {{query?: string, minModels?: number, mustHave?: Iterable<string>}} [f] @returns {SeqRow[]}
 */
export function sequenceRows(cat, f = {}) {
  const q = (f.query || '').trim().toLowerCase(), min = f.minModels || 0, must = [...(f.mustHave || [])];
  /** @type {SeqRow[]} */ const out = [];
  for (const rec of cat.recordings) {
    if (q && !rec.recording_key.toLowerCase().includes(q)) continue;
    const n = Object.keys(rec.layers).length;
    if (n < min || !must.every((id) => (rec.layers[id] || 0) > 0)) continue;
    out.push({ rec, n });
  }
  return out.sort((a, b) => b.n - a.n || (a.rec.recording_key < b.rec.recording_key ? -1 : 1));
}

/**
 * The models for one sequence: those that computed it first, then those that did not ("not computed for this sequence"), then the ones
 * imported but not matched yet. Catalogue order inside each group.
 * @param {Catalogue} cat @param {string} key @param {Set<string>} selected @returns {ModelRow[]}
 */
export function modelRows(cat, key, selected) {
  const rec = cat.recordings.find((r) => r.recording_key === key);
  const rank = { here: 0, absent: 1, unmatched: 2 };
  const rows = cat.models.map((model, i) => {
    const evaluated = rec && model.state === 'ready' ? rec.layers[model.id] || 0 : 0;
    /** @type {ModelRow['here']} */ const here = model.state !== 'ready' ? 'unmatched' : evaluated > 0 ? 'here' : 'absent';
    return { i, row: /** @type {ModelRow} */ ({ model, here, evaluated, frames: rec ? rec.frames : null, selected: selected.has(model.id) }) };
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

/** Text of one meta value: a missing one is "not recorded", never guessed. @param {Model} m @param {string} key */
export function metaText(m, key) {
  const v = /** @type {any} */ (m.meta || {})[key];
  if (v === null || v === undefined || v === '') return NOT_RECORDED;
  return typeof v === 'number' ? String(Number(v.toPrecision(6))) : String(v);
}

/**
 * Meta fields whose value is not the same in all of these models (two or more). "Not recorded" in one and a value in another differs;
 * "not recorded" in all does not.
 * @param {Model[]} models @returns {Set<string>}
 */
export function metaDiff(models) {
  /** @type {Set<string>} */ const out = new Set();
  if (models.length < 2) return out;
  for (const f of META_FIELDS) if (new Set(models.map((m) => metaText(m, f.key))).size > 1) out.add(f.key);
  return out;
}

/** The score limit line of a model: one limit is used; per-class limits are not applied. @param {Model} m */
export function limitText(m) {
  if (m.release_limit === null || m.release_limit === undefined) return 'Release score: not known';
  return `Release score ${Number(m.release_limit.toFixed(4))}${m.release_limit_per_class ? ' (other limits for some classes)' : ''}`;
}

/** Line under a model name. @param {ModelRow} r */
export function hereText(r) {
  if (r.here === 'unmatched') return r.model.note || 'not matched yet';
  if (r.here === 'absent') return 'not computed for this sequence';
  return `${r.evaluated} of ${r.frames === null ? '?' : r.frames} frames`;
}

/** Text of a sequence row: how many models and the frames. @param {SeqRow} s @param {number} total models that can be compared at all */
export function sequenceText(s, total) {
  const f = s.rec.frames === null ? '' : `${s.rec.frames} frames`;
  return `${s.n} of ${total} models${f ? ` · ${f}` : ''}${s.rec.labelled ? '' : ' · no labels'}`;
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

  /** @returns {Promise<Catalogue>} */
  async catalogue() {
    const res = await this.fetch(`${this.base}/api/x/result_layers/catalogue`, { cache: 'no-store' });
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) throw new Error(data && data.error ? data.error.message : `${res.status} ${res.statusText}`);
    if (!data || !Array.isArray(data.models) || !Array.isArray(data.recordings)) throw new Error('The model list has an unexpected shape.');
    return data;
  }
}

// ------------------------------------------------------------------------------------------------ the page
const CSS = `
.rlp { display: grid; grid-template-columns: minmax(200px, 5fr) minmax(280px, 7fr); gap: 12px; min-height: 260px; }
.rlp-col { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.rlp h4 { margin: 0; font-size: var(--fs-sm); color: var(--text-dim); font-weight: 600; }
.rlp-tools { display: flex; flex-direction: column; gap: 4px; font-size: var(--fs-sm); }
.rlp-tools label { display: flex; gap: 6px; align-items: center; }
.rlp-list { display: flex; flex-direction: column; border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: auto; max-height: 46vh; }
.rlp-seq { text-align: left; border: 0; border-bottom: 0.5px solid var(--border); background: transparent; color: var(--text); font: inherit; padding: 4px 10px; cursor: pointer; display: flex; flex-direction: column; }
.rlp-seq:hover, .rlp-seq:focus-visible { background: var(--bg-3); outline: none; }
.rlp-seq[aria-selected="true"] { box-shadow: inset 3px 0 0 var(--accent); background: var(--bg-3); }
.rlp-seq .sub, .rlp-sub { font-size: var(--fs-sm); color: var(--text-dim); }
.rlp-model { display: grid; grid-template-columns: auto auto 1fr; gap: 2px 8px; align-items: start; padding: 6px 8px; border-bottom: 0.5px solid var(--border); }
.rlp-model.absent, .rlp-model.unmatched { opacity: 0.6; }
.rlp-sw { width: 26px; height: 0; border-top: 3px solid; margin-top: 9px; }
.rlp-name { font-weight: 600; } .rlp-role { font-size: var(--fs-sm); color: var(--text-dim); margin-left: 6px; }
.rlp-meta { grid-column: 3; display: flex; flex-wrap: wrap; gap: 2px 12px; font-size: var(--fs-sm); color: var(--text-dim); }
.rlp-meta .diff { color: var(--text); font-weight: 600; text-decoration: underline dotted; }
.rlp-meta .diff::before { content: "\\2260\\00a0"; }
.rlp details { grid-column: 3; font-size: var(--fs-sm); }
.rlp details dl { display: grid; grid-template-columns: 11em 1fr; gap: 2px 8px; margin: 4px 0 0; }
.rlp details dt { color: var(--text-dim); } .rlp details dd { margin: 0; overflow-wrap: anywhere; }
.rlp-foot { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.rlp-foot .spacer { flex: 1; }
.rlp-warn { font-size: var(--fs-sm); color: var(--warn); }
.rlp-err { color: var(--err); font-size: var(--fs-sm); }
@media (max-width: 640px) { .rlp { grid-template-columns: 1fr; } }
`;

/**
 * Mount the picker into `host`. Returns {setCurrent, reload, selection, destroy}.
 * @param {HTMLElement} host
 * @param {{base?: string, current?: string, selected?: Iterable<string>, onCompare: (recordingKey: string, ids: string[]) => void,
 *   colorOf?: (slot: number) => string, fetchImpl?: typeof fetch}} o
 */
export function mountPicker(host, o) {
  const api = new CatalogueApi(o.base || '', o.fetchImpl);
  const colorOf = o.colorOf || ((slot) => OKABE[((slot % OKABE.length) + OKABE.length) % OKABE.length]);
  /** @type {{cat: Catalogue | null, key: string, selected: Set<string>, q: string, two: boolean, all: boolean, error: string, loading: boolean}} */
  const st = { cat: null, key: o.current || '', selected: new Set(o.selected || []), q: '', two: false, all: false, error: '', loading: true };
  let dead = false;
  const style = h('style', null, CSS);
  const root = h('div', { class: 'rlp' });
  host.append(style, root);

  async function reload() {
    st.loading = true;
    st.error = '';
    draw();
    try {
      const cat = await api.catalogue();
      if (dead) return;
      st.cat = cat;
      st.selected = keepKnown(cat, st.selected);
    } catch (e) {
      if (dead) return;
      st.error = String(/** @type {any} */ (e).message || e);
    }
    st.loading = false;
    draw();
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
    const j = Math.max(0, Math.min(items.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)));
    if (items[j]) { e.preventDefault(); items[j].focus(); }
  }

  /** @param {Catalogue} cat */
  function drawSequences(cat) {
    const rows = sequenceRows(cat, { query: st.q, minModels: st.two ? 2 : 0, mustHave: st.all ? st.selected : [] });
    const total = cat.models.filter((m) => m.state === 'ready').length;
    const search = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input', placeholder: 'Search sequence', 'aria-label': 'Search sequence', value: st.q }));
    search.addEventListener('input', () => { st.q = search.value; draw(true); });
    const two = h('input', { type: 'checkbox', checked: st.two, onchange: (/** @type {Event} */ e) => { st.two = /** @type {HTMLInputElement} */ (e.target).checked; draw(); } });
    const all = h('input', { type: 'checkbox', checked: st.all, disabled: st.selected.size === 0,
      onchange: (/** @type {Event} */ e) => { st.all = /** @type {HTMLInputElement} */ (e.target).checked; draw(); } });
    const list = h('div', { class: 'rlp-list', role: 'listbox', 'aria-label': 'Sequences' },
      ...rows.slice(0, MAX_ROWS).map((s) => {
        const k = s.rec.recording_key;
        const b = h('button', { type: 'button', class: 'rlp-seq', role: 'option', 'aria-selected': k === st.key ? 'true' : 'false', title: k, dataset: { nav: '1', key: k },
          onclick: () => { st.key = k; draw(); } },
        h('span', { class: 'mono' }, shortKey(k)), h('span', { class: 'sub' }, sequenceText(s, total)));
        return b;
      }),
      rows.length ? null : h('div', { class: 'rlp-sub', style: 'padding:8px' }, st.all ? 'No sequence has all ticked models.' : 'No sequence matches.'),
      rows.length > MAX_ROWS ? h('div', { class: 'rlp-sub', style: 'padding:4px 10px' }, `Showing ${MAX_ROWS} of ${rows.length}. Narrow the search.`) : null);
    list.addEventListener('keydown', (e) => arrows(list, e));
    return h('div', { class: 'rlp-col' }, h('h4', null, `Sequences (${rows.length})`),
      h('div', { class: 'rlp-tools' }, search, h('label', null, two, 'Computed by at least 2 models'), h('label', null, all, 'Only sequences that all ticked models have')), list);
  }

  /** @param {Catalogue} cat */
  function drawModels(cat) {
    const rows = modelRows(cat, st.key, st.selected);
    const choice = compareChoice(cat, st.key, st.selected);
    const diff = metaDiff(rows.filter((r) => r.selected && r.here === 'here').map((r) => r.model));
    const list = h('div', { class: 'rlp-list', role: 'group', 'aria-label': 'Models of this sequence' },
      ...rows.map((r) => {
        const m = r.model, id = `rlp-${m.id}`, mark = r.selected && r.here === 'here';
        const cb = h('input', { type: 'checkbox', id, checked: r.selected, disabled: r.here === 'unmatched', dataset: { nav: '1' }, onchange: () => toggle(m.id) });
        const sw = h('span', { class: 'rlp-sw', style: `border-top-color:${colorOf(m.slot)};border-top-style:${m.line === 'dashed' ? 'dashed' : m.line === 'dotted' ? 'dotted' : 'solid'}`, 'aria-hidden': 'true' });
        const main = META_FIELDS.filter((f) => f.main).map((f) => h('span', { class: mark && diff.has(f.key) ? 'diff' : '', title: f.label }, `${f.label} ${metaText(m, f.key)}`));
        return h('div', { class: `rlp-model ${r.here}` }, cb, sw,
          h('label', { for: id }, h('span', { class: 'rlp-name' }, m.name), m.role ? h('span', { class: 'rlp-role' }, m.role) : null, h('div', { class: 'rlp-sub' }, hereText(r))),
          h('div', { class: 'rlp-meta' }, ...main),
          h('details', null, h('summary', null, 'Details'), h('dl', null,
            ...META_FIELDS.filter((f) => !f.main).flatMap((f) => [h('dt', null, f.label), h('dd', { class: mark && diff.has(f.key) ? 'diff' : '' }, metaText(m, f.key))]),
            h('dt', null, 'Score limit'), h('dd', null, limitText(m)),
            h('dt', null, 'Matched at'), h('dd', null, m.distances.length ? `${m.distances.join(', ')} m` : 'not matched'),
            h('dt', null, 'Recordings'), h('dd', null, String(m.n_recordings)),
            h('dt', null, 'Checkpoint'), h('dd', { class: mark && diff.has('checkpoint_sha256') ? 'diff' : '' }, metaText(m, 'checkpoint_sha256')),
            m.synthetic ? h('dt', null, 'Note') : null, m.synthetic ? h('dd', null, 'made up for tests, not a real model') : null)));
      }));
    list.addEventListener('keydown', (e) => arrows(list, e));
    const go = h('button', { type: 'button', class: 'btn primary', disabled: !choice.ready, onclick: () => o.onCompare(st.key, choice.ids) }, 'Compare selected');
    return h('div', { class: 'rlp-col' }, h('h4', null, st.key ? `Models for ${shortKey(st.key)}` : 'Models'),
      list,
      choice.missing.length ? h('div', { class: 'rlp-warn', role: 'status' }, `Missing here: ${choice.missing.map((m) => m.name).join(', ')}.`) : null,
      diff.size ? h('div', { class: 'rlp-sub' }, `Differs between the chosen models: ${META_FIELDS.filter((f) => diff.has(f.key)).map((f) => f.label.toLowerCase()).join(', ')}.`) : null,
      h('div', { class: 'rlp-foot' }, go, h('span', { class: 'rlp-sub' }, choice.ready ? `${choice.ids.length} models` : choice.ids.length > MAX_COMPARE ? `${choice.ids.length} models are ticked; the player shows at most ${MAX_COMPARE} at once.` : 'Tick two or more models that have this sequence.'),
        h('span', { class: 'spacer' }), h('button', { type: 'button', class: 'btn', onclick: () => { void reload(); } }, 'Reload list')));
  }

  /** @param {boolean} [keepSearch] the search box keeps its focus while the list changes */
  function draw(keepSearch = false) {
    if (dead) return;
    const had = keepSearch ? /** @type {HTMLInputElement | null} */ (root.querySelector('input[type=search]')) : null;
    const pos = had ? had.selectionStart : null;
    const focused = document.activeElement && root.contains(document.activeElement) && !keepSearch ? /** @type {HTMLElement} */ (document.activeElement) : null;
    const focusId = focused ? focused.id || (focused.dataset && focused.dataset.key) || '' : '';
    clear(root);
    if (st.error) { root.append(h('div', { class: 'rlp-err', role: 'alert' }, st.error, ' ', h('button', { type: 'button', class: 'btn', onclick: () => { void reload(); } }, 'Try again'))); return; }
    if (!st.cat) { root.append(h('div', { class: 'rlp-sub' }, st.loading ? 'Loading the models...' : 'No model list.')); return; }
    if (!st.cat.models.length) { root.append(h('div', { class: 'rlp-sub' }, 'No model results in the store yet. Use Add results to import a saver folder.')); return; }
    root.append(drawSequences(st.cat), drawModels(st.cat));
    if (had) {
      const next = /** @type {HTMLInputElement | null} */ (root.querySelector('input[type=search]'));
      if (next) { next.focus(); if (pos !== null) next.setSelectionRange(pos, pos); }
    } else if (focusId) {
      const el = /** @type {HTMLElement | null} */ (root.querySelector(`[id="${CSS_escape(focusId)}"], [data-key="${CSS_escape(focusId)}"]`));
      if (el) el.focus();
    }
  }

  void reload();
  return {
    /** @param {string} key */
    setCurrent(key) { st.key = key; draw(); },
    reload,
    selection: () => [...st.selected],
    destroy() { dead = true; style.remove(); root.remove(); },
  };
}

/** @param {string} s @returns {string} */
function CSS_escape(s) { return s.replace(/["\\]/g, '\\$&'); }
