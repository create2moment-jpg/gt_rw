// @ts-check
/**
 * Storage tab, the card "Results store" (docs/architecture/STORAGE.md section 4): where the scene facts, the boxes of the models and their matching
 * are, how they belong together, and which model is ready to compare. Read only; nothing is deleted from here.
 *
 *     const card = mountResultsStore(host, { ctx, scan, rescan, fetchImpl? })      -> { update(), destroy() }
 *   scan()     the last size scan of the tab (`inventory.results_store`), null while there is none; call card.update() when it changed
 *   rescan()   the folder is another one now: measure again
 *
 * Every number comes from one request, GET /api/x/result_layers/catalogue (sizes from the manifests of the store); only the line "Also here" and the
 * size on disk come from the scan. `storeView` turns both into what the card says and needs no page (tests/frontend/test_storage_results.js).
 */
import { h, clear, copyText, isAbortError } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { SLOT_COLORS } from './result_layers_draw.js';
import { EditorSlot, createPrepare, detailList, explanation, injectModelStyles, lineSwatch, lookEditor, metaText, modelNames, NOT_RECORDED, outsideText, plural, rowMeta, waitingOf } from './result_layers_model.js';
import { plainName } from './result_layers_logic.js';
import { CatalogueApi, openPicker } from './result_layers_picker.js';
import { SensorStateApi } from './sensor_state_api.js';
import { ageText, sizeText } from './storage_logic.js';
import { applyToLauncher } from './scene_facts_logic.js';
import { helpButton, loadSets, oldStoreNote, setSelect } from './sets_ui.js';
import { TAKE_COMMAND, takeValues } from './take_run_logic.js';
import { openCommand } from './open_command.js';
import { runSet } from './sets_logic.js';
import { setShown } from './shown_model.js';
import { inUseText, newerVersion, olderText, versionName, versionsLine } from './dataset_versions_logic.js';

/** @typedef {import('./result_layers_picker.js').Model} Model */
/** @typedef {{path: string, bytes: number, objects: number, compact: number, export: number, nights: {count: number, bytes: number}, complete: boolean}} StoreScan */
/** @typedef {{title: string, count: string, size: string, keep: string, strong?: boolean}} FlowStep */
/** @typedef {{model: Model, apart: string, date: string, ready: boolean, text: string, state: string, size: string, prepare: string}} ImportLine */
/** @typedef {{key: string, name: string, line: string, model: Model, known: string[], imports: ImportLine[]}} ModelBlock */

// ------------------------------------------------------------------------------------------------ logic (no page needed)
/** Why there is no list, and what helps. @param {any} err @returns {{text: string, action: 'folder' | 'plugin' | 'again'}} */
export function problemOf(err) {
  if (err && err.fix === 'set sensor_state.enabled') return { text: 'No results store is chosen yet. It is one folder with what the models produced and with the facts of your sequences.', action: 'folder' };
  if (err && err.fix === 'set sensor_state.store_folder') {
    const said = String(err.message || ''), gone = /does not exist/.test(said) && !/results folder/i.test(said);   // a results folder that needs another store says which
    return { text: gone ? 'The folder of the results store is not there any more. Choose where it is now.' : said && !/\bnot set\b/.test(said) ? said
      : 'No results store is chosen yet. It is one folder with what the models produced and with the facts of your sequences.', action: 'folder' };
  }
  if (err && err.fix === 'set sensor_state.results_folder') return { text: err.message, action: 'folder' };
  if (err && err.status === 404) return { text: 'Comparing models is switched off, so the results store is not shown. Switch on the plug-ins "task.sensor_state" and "task.result_layers" on the page Solution, then reload the page.', action: 'plugin' };
  return { text: `The results store cannot be read: ${(err && err.message) || err}`, action: 'again' };
}

/** @param {Model} m @param {string} apart @param {boolean} facts there are scene facts @returns {ImportLine} */
function importLine(m, apart, facts) {
  const n = m.imported ?? m.n_recordings, late = waitingOf(m), ready = m.state === 'ready', low = metaText(m, 'lowest_score');
  const text = [low === NOT_RECORDED ? '' : `lowest score ${low}`, `boxes for ${plural(n, 'sequence')}`].filter(Boolean).join(' · ');
  const state = [ready ? (m.n_recordings < n ? `${m.n_recordings} ready to compare` : n === 1 ? 'ready to compare' : 'all ready to compare') : !facts ? 'not ready: no scene facts yet' : late ? 'not ready: labels not connected' : 'not ready', facts ? outsideText(m) : ''].filter(Boolean).join(', ');
  return { model: m, apart, date: metaText(m, 'created_utc') === NOT_RECORDED ? '' : metaText(m, 'created_utc'), ready, text, state, size: sizeText(m.bytes ?? null),
    prepare: !facts || !late ? '' : ready ? `Prepare the other ${late}` : 'Prepare now' };
}

/**
 * What the card says. @param {import('./result_layers_picker.js').Catalogue} cat @param {StoreScan | null} scan @param {number} [now] ms
 * @returns {{name: string, path: string, rehearsal: boolean, subtitle: string, flow: FlowStep[], models: ModelBlock[], also: string[], measured: boolean}}
 */
export function storeView(cat, scan, now = Date.now()) {
  const s = /** @type {import('./result_layers_picker.js').StoreDoc} */ (cat.store), f = s.facts, names = modelNames(cat.models), ready = cat.models.filter((m) => m.state === 'ready' && m.n_recordings > 0 && !waitingOf(m)).length;
  /** @type {Map<string, ModelBlock>} */ const blocks = new Map();
  for (const m of [...cat.models].reverse()) {                              // the newest first
    const shown = /** @type {{line: string, apart: string}} */ (names.get(m.id));
    let b = blocks.get(m.model_key);
    if (!b) {
      b = { key: m.model_key, name: plainName(m), line: m.line, model: m, known: rowMeta(m).filter((x) => x.key !== 'created_utc').map((x) => x.text), imports: [] };
      blocks.set(m.model_key, b);
    }
    b.imports.push(importLine(m, shown.apart, !!f));
  }
  const used = (f ? f.bytes : 0) + s.bytes.boxes + s.bytes.matching, spare = scan && scan.complete ? scan.objects - used : 0;
  const also = !scan ? [] : [scan.compact ? `fast copy ${sizeText(scan.compact)}` : '', scan.export ? `export ${sizeText(scan.export)}` : '',
    scan.nights.count ? `${plural(scan.nights.count, 'night work folder')} beside it ${sizeText(scan.nights.bytes)}` : '', spare > 0 ? `older versions and unused files ${sizeText(spare)}` : ''].filter(Boolean);
  return {
    name: s.name, path: s.path, rehearsal: s.rehearsal, measured: !!scan,
    subtitle: [scan ? `${sizeText(scan.bytes)} on disk${scan.complete ? '' : ' or more (not measured completely)'}` : 'size on disk not measured yet', s.changed_utc ? `changed ${ageText(s.changed_utc, now)}` : ''].filter(Boolean).join(' · '),
    flow: [
      { title: 'Original data', count: s.dataset_folder ? (f && f.dataset_name) || 'folder is set' : 'folder not set', size: '', keep: 'yours: only read, never copied' },
      { title: 'Scene facts', count: f ? [plural(f.recordings, 'sequence'), f.frames ? plural(f.frames, 'frame') : ''].filter(Boolean).join(', ') : 'none yet', size: f ? sizeText(f.bytes) : '', keep: f && !f.complete ? 'not complete: some sequences were left out' : 'with the labels; made again on the CPU' },
      { title: 'Matching', count: cat.models.length ? `${ready} of ${plural(cat.models.length, 'import')} ready` : 'nothing to match yet', size: s.bytes.matching ? sizeText(s.bytes.matching) : '', keep: 'connects boxes with labels; made again on the CPU' },
      { title: 'Model boxes', count: cat.models.length ? plural(blocks.size, 'model') : 'none yet', size: s.bytes.boxes ? sizeText(s.bytes.boxes) : '', keep: 'keep: a loss means a new GPU run', strong: true },
    ],
    models: [...blocks.values()], also,
  };
}

// ------------------------------------------------------------------------------------------------ the card
const STYLE_ID = 'storage-results-styles';
const CSS = `
.sr-flow { display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr); gap: 8px; align-items: stretch; margin: 2px 0 14px; }
.sr-step { background: var(--fill); border-radius: 10px; padding: 9px 12px; display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.sr-step b { font-weight: 650; } .sr-step span { overflow-wrap: anywhere; } .sr-step small { color: var(--text-dim); font-size: var(--fs-sm); line-height: 1.35; margin-top: 2px; } .sr-step.strong small { color: var(--text); font-weight: 550; }
.sr-arrow { align-self: center; color: var(--text-dim); font-size: 16px; }
.sr h4 { margin: 0 0 2px; font-size: var(--fs-md); font-weight: 650; }
.sr-model { padding: 9px 0; border-top: 0.5px solid var(--border); }
.sr-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; } .sr-head b { font-weight: 600; } .sr-head .grow { flex: 1; }
.sr-dim { color: var(--text-dim); font-size: var(--fs-sm); } .sr-about { font-size: var(--fs-sm); margin: 2px 0 0 32px; line-height: 1.4; overflow-wrap: anywhere; }
.sr-import { display: flex; align-items: center; gap: 4px 6px; flex-wrap: wrap; margin: 3px 0 0 32px; font-size: var(--fs-sm); color: var(--text-dim); } .sr-import .grow { flex: 1; } .sr-import .late { color: var(--warn); }
.sr-import > span + span::before { content: "·"; margin-right: 6px; color: var(--text-dim); } .sr-import b { font-weight: 550; color: var(--text); }
.sr-set { display: inline-flex; align-items: center; gap: 6px; } .sr-set .select { max-width: 150px; } .sr-setinfo { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin: 0 0 6px 32px; } .sr-setinfo .st-sethelp { flex-basis: 100%; }
.sr-more { margin-left: 32px; } .sr-foot { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; border-top: 0.5px solid var(--border); padding-top: 10px; } .sr-foot .grow { flex: 1; }
.sr-path { display: flex; align-items: center; gap: 8px; background: var(--fill); border-radius: 8px; padding: 6px 10px; margin-bottom: 10px; font-size: var(--fs-sm); overflow-wrap: anywhere; }
.sr-note { line-height: 1.5; margin: 0 0 8px; max-width: 90ch; }
.st-dialog.sr-dialog { padding: 0; border: 0; background: none; width: min(640px, 92vw); }
.sr .rlm-explain, .sr .rlm-prepare { margin-bottom: 10px; }
@media (max-width: 900px) { .sr-flow { grid-template-columns: minmax(0, 1fr); } .sr-arrow { display: none; } }
`;

/**
 * @param {HTMLElement} host
 * @param {{ctx: import('../registry.js').AppContext, scan: () => StoreScan | null, rescan: () => void, fetchImpl?: typeof fetch}} o
 */
export function mountResultsStore(host, o) {
  const { ctx } = o, base = ctx.client.base || '';
  injectModelStyles();
  if (!document.getElementById(STYLE_ID)) document.head.append(h('style', { id: STYLE_ID }, CSS));
  const api = new CatalogueApi(base, o.fetchImpl);
  /** @type {import('./result_layers_picker.js').Catalogue | null} */ let cat = null;
  /** @type {any} */ let failure = null;
  /** @type {import('./sets_logic.js').Listing | null} the sensor sets and the set of every run */ let sets = null;
  /** @type {import('./dataset_versions_logic.js').DataVersion[] | null} only when the store has several with other data */ let versions = null;
  /** @type {string[] | null} what changed between the two newest, once asked for */ let changed = null;
  let assigning = '', switching = false;
  let dead = false, path = false, help = false;
  const editor = new EditorSlot();
  const open = new Set();
  /** @type {(() => void) | null} */ let closeDialog = null;
  /** @type {(() => void) | null} */ let unwatch = null;
  const prepare = createPrepare({ base, fetchImpl: o.fetchImpl, done: () => { void load(); } });
  const button = (/** @type {string} */ text, /** @type {() => void} */ onclick, /** @type {any} */ more = {}) => h('button', { class: 'btn btn-sm', type: 'button', onclick, ...more }, text);
  const color = (/** @type {number} */ slot) => SLOT_COLORS[document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'][slot % 8];

  async function load() {
    try { cat = await api.catalogue(); failure = null; } catch (err) { if (isAbortError(err)) return; cat = null; failure = err; }
    if (cat && !failure) void loadVersions();
    if (cat && !failure) sets = await loadSets(new SensorStateApi(base, o.fetchImpl)).catch(() => null);
    if (!dead) draw();
  }

  /** After the card is there: the first time the module compares the descriptions of the versions, which takes a moment. */
  async function loadVersions() {
    const got = await api.get('versions').catch(() => null);
    versions = got && Array.isArray(got.versions) ? got.versions : null;
    changed = null;
    if (!dead && versions && versions.length) draw();
  }

  async function showChanges() {
    changed = ['Comparing the two versions …'];
    draw();
    try { changed = (await api.get('changes')).changes.words; } catch (err) { changed = [`Cannot be compared: ${/** @type {any} */ (err).message || err}`]; }
    if (!dead) draw();
  }

  /** Every part of the tool works on this version from now on. @param {import('./dataset_versions_logic.js').DataVersion} v */
  async function switchTo(v) {
    switching = true;
    draw();
    try { await api.post('versions/use', { id: v.id }); toast(`In use now: ${versionName(v)}`, 'info'); ctx.bus.emit('reload-data'); } catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); }
    switching = false;
    if (!dead) await load();
  }

  /** What is in use when that is not the newest, and the way to the newest (a results folder belongs to one version). @param {string} used */
  function inUsePart(used) {
    const newer = cat && cat.store && !cat.store.facts_path ? newerVersion(versions, cat.dataset_version) : null;
    return h('div', null, used, ' ', newer ? [button(switching ? 'Changing …' : `Use ${newer.number ? `version ${newer.number}` : 'the newest'}`, () => { void switchTo(newer); }, { class: 'btn btn-sm btn-primary', disabled: switching }),
      h('div', { class: 'sr-dim' }, 'Player, GT quality and scores then work on it. Models matched with the other version need Prepare once (no GPU).')] : null);
  }

  function versionsPart() {
    const line = versionsLine(versions);
    const used = inUseText(versions, cat && cat.dataset_version);
    return !line ? null : h('div', { class: 'sr-note' }, h('span', { class: 'sr-dim' }, line, ' '), used ? inUsePart(used) : null,
      changed ? h('div', { role: 'status' }, changed.map((t) => h('div', null, t))) : button('What changed', () => { void showChanges(); }));
  }

  /** The run uses another set from now on (one entry in the catalog of the store; the run and its boxes stay). @param {string} runId @param {string} name */
  async function assign(runId, name) {
    assigning = runId;
    draw();
    try { sets = { ...(sets || { sets: [], runs: [], parts: null }), ...(await new SensorStateApi(base, o.fetchImpl).post('metrics/sets/assign', { run_id: runId, set: name })) }; toast(`Sensor set ${name} for this import`, 'info'); }
    catch (err) { toast(/** @type {any} */ (err).message || String(err), 'error'); }
    assigning = '';
    if (!dead) draw();
  }

  // ------------------------------------------------------------------ where the buttons go
  /** The sequences of a model, in the picker; "Compare selected" there opens the player. @param {string[]} ids */
  function showSequences(ids) {
    closeDialog = openPicker({ base, fetchImpl: o.fetchImpl, selected: ids, onlyTicked: true, colorOf: color, onLook: () => { void load(); }, onClose: () => { closeDialog = null; },
      onCompare: (recording, layers) => {
        setShown(null);
        Object.assign(ctx.tabState('player'), { sensorStateOpen: { recording_key: recording }, resultLayersOpen: { recording, ids: layers } });
        ctx.navigate('player', { playing: false });
      } });
  }

  /** A run of a store that several models share gets its own folder: the form in Run Control, nothing is started. @param {ModelBlock} b @param {string} runId */
  function ownFolder(b, runId) {
    const store = cat && cat.store;
    if (store) openCommand(ctx, TAKE_COMMAND, takeValues(store.path, { run_id: runId, name: b.name }));
  }

  /** The scores of an import, in Query & Cohorts. @param {string} id */
  function showScores(id) {
    const to = ctx.tabState('cohorts');
    Object.assign(to, { source: 'sensor_state', metrics: { ...to.metrics, a: id, b: '', mode: 'query', text: '', name: '', list: '', why: '' } });
    ctx.navigate('cohorts', { playing: false });
  }

  async function addResults() {
    const { openImportDialog } = await import('./result_layers_import.js');
    if (!dead) closeDialog = openImportDialog({ base, onDone: () => { void load(); } });
  }

  /** Run Control with "Build scene facts" chosen and the known folders filled in. @param {{store?: string, data?: string, split?: string}} known */
  function buildFacts(known) {
    if (closeDialog) closeDialog();
    applyToLauncher(ctx.tabState('launcher'), known);
    ctx.navigate('launcher');
  }

  /** The store with the scene facts: not the folder on this card when that is the results folder of one model. */
  const factsPath = () => (cat && cat.store ? cat.store.facts_path || cat.store.path : '');

  /** The same, with the folders of the sensor state settings (the card only knows whether the dataset folder is set). @param {string} [store] */
  async function buildFactsHere(store) {
    let cfg = /** @type {any} */ ({});
    try { cfg = ((await new SensorStateApi(base, o.fetchImpl).status(new AbortController().signal)) || {}).settings || {}; } catch { /* the form opens without them */ }
    buildFacts({ store: store || cfg.store_folder || '', data: cfg.dataset_folder || '', split: cfg.split || '' });
  }

  /** The folders of the sensor state, with the form of the player. */
  async function changeFolder() {
    const [{ setupForm }, { injectSensorStateStyles }] = await Promise.all([import('./sensor_state_setup.js'), import('./sensor_state_style.js')]);
    const state = new SensorStateApi(base, o.fetchImpl);
    let status = null;
    try { status = await state.status(new AbortController().signal); } catch (err) { toast(/** @type {any} */ (err).message, 'error'); return; }
    if (dead) return;
    injectSensorStateStyles();
    const box = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'st-dialog sr-dialog', 'aria-label': 'Choose the results store' }));
    box.append(setupForm({ status, api: state, close: () => box.close(), buildFacts, saved: () => { box.close(); ctx.bus.emit('reload-data'); o.rescan(); void load(); } }));
    box.addEventListener('keydown', (x) => x.stopPropagation());
    box.addEventListener('close', () => { box.remove(); closeDialog = null; });
    document.body.append(box);
    closeDialog = () => box.close();
    box.showModal();
  }

  // ------------------------------------------------------------------ drawing
  const helpButton = () => h('button', { class: 'btn btn-icon rlm-help', type: 'button', title: 'What is stored, in one minute', 'aria-label': 'What is stored', 'aria-expanded': String(help), onclick: () => { help = !help; draw(); } }, '?');
  const card = (/** @type {any} */ title, /** @type {string} */ sub, /** @type {any[]} */ actions, /** @type {any[]} */ ...body) => h('section', { class: 'card sr' },
    h('header', { class: 'card-head' }, h('h3', { class: 'card-title' }, title), h('span', { class: 'card-sub' }, sub), h('div', { class: 'card-actions' }, ...actions)), h('div', { class: 'card-body' }, body));

  /** @param {ModelBlock} b */
  function openEditor(b) {
    editor.open(b.key, lookEditor(b.model, { base, fetchImpl: o.fetchImpl, close: () => { editor.close(); draw(); }, saved: () => { editor.close(); void load(); } }));
  }

  /** @param {ModelBlock} b */
  function modelBlock(b) {
    const m = b.model, details = open.has(b.key);
    return h('div', { class: 'sr-model', dataset: { model: b.key } },
      h('div', { class: 'sr-head' }, lineSwatch(color(m.slot), b.line), h('b', null, b.name), m.role ? h('span', { class: 'rlm-role' }, m.role) : null,
        m.synthetic ? h('span', { class: 'rlm-tag', title: 'Made from the labels with known noise, not a real model' }, 'synthetic') : null,
        h('button', { class: 'btn btn-icon', type: 'button', title: 'Name, role and a note about this model', 'aria-label': `Edit ${b.name}`, 'aria-expanded': String(editor.key === b.key), onclick: () => { if (editor.key === b.key) editor.close(); else openEditor(b); draw(); } }, '✎'),
        h('span', { class: 'sr-dim' }, b.known.join(' · ')), h('span', { class: 'grow' }),
        button(details ? 'Hide details' : 'Details', () => { if (details) open.delete(b.key); else open.add(b.key); draw(); }, { 'aria-expanded': String(details) })),
      m.about ? h('div', { class: 'sr-about' }, m.about) : null,
      editor.key === b.key ? h('div', { class: 'sr-more' }, editor.el) : null,
      b.imports.map((i) => [h('div', { class: 'sr-import' }, h('span', null, i.date ? `Import of ${i.date}` : 'Import', i.apart ? [', ', h('b', null, i.apart)] : null), h('span', null, i.text), h('span', { class: i.ready && !i.prepare ? '' : 'late' }, i.state), olderNote(i.model.matched_version), h('span', null, i.size),
        i.prepare ? button(i.prepare, () => prepare.ask(i.model.run_id, b.name)) : null, setLine(i.model.run_id), h('i', { class: 'grow' }),
        i.ready ? [button('Show sequences', () => showSequences([i.model.id]), { title: 'The sequences of this import, and the other models there' }),
          button('Scores', () => showScores(i.model.id), { title: 'Precision and recall of this import in Weak spots & queries' })] : null,
        cat && cat.store && cat.store.facts && !cat.store.facts_path && !cat.store.rehearsal ? button('Own folder …', () => ownFolder(b, i.model.run_id), { title: 'Copies this run into a results folder of its own, so that it can be deleted alone. No GPU; nothing starts yet' }) : null), details ? h('div', { class: 'sr-more' }, detailList(i.model)) : null]));
  }

  /** @param {string | null | undefined} matched */
  function olderNote(matched) {
    const text = olderText(versions, matched);
    return text ? h('span', { title: 'Prepare connects the saved boxes with the labels of the newest data. If sensor data changed too, the model has to run again.' }, text) : null;
  }

  /** The sentence of what a sensor set is not, on request. */
  function setHelp() {
    const help = helpButton(sets, '');
    return h('div', { class: 'sr-setinfo' }, h('span', { class: 'sr-dim' }, 'Each import is read with a sensor set. '), help.button, help.box);
  }

  /** The sensor set of one import with a dropdown, and where it came from. @param {string} runId */
  function setLine(runId) {
    const r = runSet(sets, runId);
    if (!sets || !r || sets.parts === false) return null;
    const pick = setSelect(sets, r.set, (v) => { void assign(runId, v); }, { own: false, label: 'Sensor set of this import' });
    pick.disabled = assigning === runId;
    return h('span', { class: 'sr-set', title: r.title }, h('span', null, 'Sensor set'), pick, r.problem ? h('span', { class: 'sr-note', role: 'status' }, `Cannot be used: ${r.problem}`) : h('span', { class: 'sr-dim' }, r.text), ...r.notes.map((n) => h('span', { class: 'sr-dim' }, n)));
  }

  function draw() {
    if (dead) return;
    editor.hold();
    clear(host);
    if (failure) {
      const p = problemOf(failure);
      host.append(card('Results store', '', [helpButton()], help ? explanation() : null, h('p', { class: 'sr-note', role: 'status' }, p.text),
        p.action === 'folder' ? [button('Choose folder …', () => { void changeFolder(); }, { class: 'btn btn-sm btn-primary' }), ' ', button('Build scene facts …', () => { void buildFactsHere(); }, { title: 'No store yet: build the scene facts of your original data (no model needed)' })] : p.action === 'plugin' ? button('Open Solution', () => ctx.navigate('solution')) : button('Try again', () => { void load(); })));
      return;
    }
    if (!cat || !cat.store) { host.append(card('Results store', '', [], h('p', { class: 'sr-note sr-dim' }, 'Reading the descriptions of the store …'))); return; }
    const v = storeView(cat, o.scan());
    const step = (/** @type {FlowStep} */ s) => h('div', { class: `sr-step${s.strong ? ' strong' : ''}` }, h('b', null, s.title), h('span', null, s.count, s.size ? ` · ${s.size}` : ''), h('small', null, s.keep));
    const arrow = (/** @type {string} */ t) => h('span', { class: 'sr-arrow', 'aria-hidden': 'true' }, t);
    host.append(card([`Results store: ${v.name}`, v.rehearsal ? h('span', { class: 'rlm-tag', style: 'margin-left:8px' }, 'rehearsal') : null], v.subtitle,
      [h('button', { class: 'btn btn-icon', type: 'button', title: v.path, 'aria-label': 'Show the folder', 'aria-expanded': String(path), onclick: () => { path = !path; draw(); } }, 'ⓘ'), helpButton()],
      path ? h('div', { class: 'sr-path' }, h('span', { class: 'mono' }, v.path), button('Copy', async () => { toast(await copyText(v.path) ? 'Folder copied' : 'Copy is not available here: select the text.', 'info'); })) : null,
      help ? explanation() : null,
      h('div', { class: 'sr-flow' }, step(v.flow[0]), arrow('→'), step(v.flow[1]), arrow('→'), step(v.flow[2]), arrow('←'), step(v.flow[3])),
      versionsPart(),
      prepare.el,
      h('h4', null, 'Models'),
      sets && sets.parts === false ? h('p', { class: 'sr-note' }, oldStoreNote(() => { void buildFactsHere(factsPath()); })) : sets && sets.sets.length ? setHelp() : null,
      v.models.length ? v.models.map((b) => modelBlock(b)) : h('p', { class: 'sr-note sr-dim' }, 'No model results yet. Add the output folder of an evaluation (from this computer, or downloaded from Azure).'),
      h('div', { class: 'sr-foot' }, h('span', { class: 'sr-dim' }, v.also.length ? `Also here: ${v.also.join(' · ')}. ` : '', 'Cleaning up is not possible from here yet.'), h('span', { class: 'grow' }),
        button('Build scene facts …', () => { void buildFactsHere(factsPath()); },
          { title: v.flow[1].count === 'none yet' ? 'This store has no scene facts yet: build them (no model needed)' : 'Build or complete the scene facts of this store (no model needed)' }),
        button('Add results …', () => { void addResults(); }), button('Change folder …', () => { void changeFolder(); }))));
    editor.restore();
  }

  draw();
  void load();
  void prepare.watch();
  void import('./result_layers_import.js').then(({ watchImport }) => { if (!dead) unwatch = watchImport({ base, fetchImpl: o.fetchImpl, onDone: () => { void load(); } }); });
  return {
    /** The size scan has new numbers. */
    update() { draw(); },
    destroy() { dead = true; if (closeDialog) closeDialog(); if (unwatch) unwatch(); prepare.destroy(); clear(host); },
  };
}
