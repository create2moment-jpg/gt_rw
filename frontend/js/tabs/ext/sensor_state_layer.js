// @ts-check
/**
 * Sensor state layer of the Sensor Player (hooks called from player.js, like player_fp.js): the stored facts of the boxes on screen.
 *
 *  - link: the run's sequence -> the recording of the store (split hash, label time); works on the original data and on run bundles
 *  - bar: "colour boxes by", the legend with counts (click = filter), ego path, quiet points, camera choice, table
 *  - look: colours, dashes and tags of the boxes, the ego path band, the sight line to the box that hides the selected one, and the
 *    points inside the selected box, for the BEV, the 3D view and the cameras (player.js draws them)
 *  - facts card of the selected object (sensor_state_card.js) and the object table (sensor_state_table.js)
 *  - the way to and from the metrics (Query & Cohorts): a row there opens here, a predicted box is drawn dashed; the filters here become a condition
 *
 * The facts of a whole recording are loaded once, so playing needs no request per frame. Pure logic: sensor_state_model.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { selectEl } from '../../components/ui.js';
import { SLOT_COLORS, withAlpha, palette, rampRGB } from '../../core/colors.js';
import { isTypingTarget } from '../../core/keyboard.js';
import { settings } from '../../core/settings.js';
import { developerMode } from '../../core/mode.js';
import { defaultFilters } from '../../core/filters.js';
import { visibleObjects } from '../../components/scene.js';
import { SensorStateApi } from './sensor_state_api.js';
import { isFc1View } from '../../components/cameraDock_logic.js';
import { errorText, formatCell, pointsInBox, rankCameras, ruleParams, COUNT_RULES } from './sensor_state_logic.js';
import { PATH_COLUMNS, boxesOf } from './label_path.js';
import {
  CORE_COLUMNS, INSIDE_COLOR, PALETTE, UNKNOWN_COLOR, UNKNOWN_ID, activeFilters, band, boxLook, indexFacts, inSet, legendOf, ofText, partialRadar, sceneView, modesFor, numericRange, pairRows, packRGB,
  passes, extensions, pathInFrame, countWords, quietColors, rampPos, loadColumns,
} from './sensor_state_model.js';
import { cssRGB } from '../queries_logic.js';
import { factName, fullName } from './sensor_state_facts.js';
import { FactsCard } from './sensor_state_card.js';
import { loadSets } from './sets_ui.js';
import { contentOf, sourceText, OLD_STORE, applyOutcome, setRefused, usableSet } from './sets_logic.js';
import { ObjectTable } from './sensor_state_table.js';
import { setupForm } from './sensor_state_setup.js';
import { applyToLauncher as openFactsForm, firstWithFacts, withFacts } from './scene_facts_logic.js';
import { injectSensorStateStyles } from './sensor_state_style.js';
import { patchRegion } from './sensor_state_patch.js';
import { laneSheet, chooseLanes, acrossNear, rowsAround, NEAR_S, ACROSS_S } from './sensor_state_lanes.js';
import { laneItems } from './sensor_state_lanes_draw.js';
import { filtersToSql } from './metrics_logic.js';
import { TAB_IDS } from '../registry.js';

/** @typedef {import('./sensor_state_model.js').Mode} Mode */
/** @typedef {import('./sensor_state_model.js').Row} Row */

/**
 * @typedef {Object} LayerEnv
 * @property {import('../registry.js').AppContext} ctx
 * @property {any} ts tab state of the player
 * @property {() => any} bundle current FrameBundle (or null)
 * @property {() => Map<string, import('./player_logic.js').Cloud>} clouds
 * @property {() => void} redraw colours of the boxes changed
 * @property {() => void} repoint colours of the points changed too
 * @property {() => void} relayout the layer was opened, closed or its table was
 */

/** A name that fits beside a box: runs often differ at the end only. @param {string} name */
const shortName = (name) => (name.length > 22 ? `${name.slice(0, 8)}…${name.slice(-13)}` : name);
const NO_RUN = 'No run here shows this recording. Set the original dataset folder (Sensor state, settings) to open every recording of the store.';
const HAD = 'gtwb.player.had_facts';
const recall = () => { try { return localStorage.getItem(HAD) === '1'; } catch { return false; } };
const remember = (/** @type {boolean} */ v) => { try { localStorage.setItem(HAD, v ? '1' : '0'); } catch { /* the next start opens plain first */ } };

/** @param {LayerEnv} env */
export function createSensorState(env) {
  injectSensorStateStyles();
  const { ctx, ts } = env;
  const st = (ts.sensorState = ts.sensorState ?? { open: true, mode: 'visibility', sensorSet: '', path: true, quiet: true, camera: 'auto', table: false,
    filters: { facets: {}, range: { column: 'distance_m', min: '', max: '' } }, tableState: {}, groups: {} });
  const api = new SensorStateApi(ctx.client.base || '');
  const life = new AbortController();
  /** @type {any} answer of the status route, null = the feature is not there */
  let status = null;
  /** @type {any} answer of the columns route */
  let cols = null;
  /** @type {Mode[]} */
  let modes = [];
  let note = '';                          // why there are no facts for the sequence on screen
  let key = '';                           // run and sequence of `link`
  /** @type {any} */
  let link = null;
  /** @type {ReturnType<typeof indexFacts> | null} */
  let facts = null;
  /** @type {any} the set the facts were made with (the field `sensor_set` of their answer), null = as built */
  let setInfo = null;
  /** @type {import('./sets_logic.js').Listing | null} the sensor sets of the store */
  let sets = null;
  let applying = '';                      // the set being prepared while the old view stays ('' = none)
  let applyTo = 0;                        // counts the requests of a set change: only the last one may swap the view
  let setNote = '';                       // a chosen set that is gone
  /** @type {Map<string, any>} recordings of the store by key */
  let recordings = new Map();
  /** @type {{bundle: any, facts: any, rows: Row[], rowOf: Map<number, Row>, gtOf: Map<string, number>, at: number} | null} the frame on screen */
  let cur = null;
  /** @type {{key: string, on: string, frame: number} | null} an object chosen in the table of all recordings, selected once its frame is shown */
  let pending = null;
  /** @type {{key: string, layers: any[], counts: Record<string, any>} | null} */
  let inside = null;
  /** @type {any} a row of the metrics view to open: recording, frame, object, predicted box */
  let asked = ts.sensorStateOpen || null;
  /** the player was opened from a list of the metrics view: the way back stays in sight */
  const fromMetrics = !!asked && asked.what !== undefined;
  ts.sensorStateOpen = null;
  /** @type {{recording_key: string, frame_index: number, center: number[], size: number[], yaw: number, tag: string, wrong: boolean, run: string, cls: string} | null} the predicted box it named */
  let shown = null;
  /** @type {{recording_key: string, frames: Map<number, any[]>} | null} a case without a label: what each model sees there, by stored frame */
  let suspects = null;
  /** @type {{link: any, ext: ReturnType<typeof extensions>} | null} the extension of the path, once per recording */
  let extMemo = null;
  /** @type {{link: any, sheet: ReturnType<typeof laneSheet>} | null} the borders of the lanes, once per recording */
  let laneMemo = null;
  /** @type {{facts: any, at: number, choice: ReturnType<typeof chooseLanes>} | null} how many lanes the frame on screen has */
  let chosenMemo = null;
  /** @type {HTMLInputElement | null} the switch of the lanes, which follows the one of the path */
  let lanesSwitch = null;

  const bar = h('div', { class: 'ss-bar', role: 'group', 'aria-label': 'Sensor state', hidden: true });
  // three parts with their own structure: the colour select stays when the legend entries change, and both stay when a note comes and goes
  const partSel = h('span', { class: 'ss-part' }), partLegend = h('span', { class: 'ss-part' }), partRest = h('span', { class: 'ss-part' });
  bar.append(partSel, partLegend, partRest);
  const setupHost = h('div', { class: 'ss-setup', hidden: true });
  const cardHost = h('div', { class: 'ss-card-host', hidden: true });
  const tableHost = h('div', { class: 'ss-table-host', hidden: true });
  const chip = h('button', { class: 'chip ss-chip', type: 'button', hidden: true, onclick: () => chipClick() }, 'Sensor state');

  const tableButton = h('button', { class: 'btn btn-ghost', type: 'button', title: 'Table of the objects (key o)', onclick: () => toggleTable() }, 'Objects');

  const theme = () => /** @type {'dark' | 'light'} */ (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
  /** Judging labels also draws the path of an object. */
  const core = () => (ts.labelReview ? [...CORE_COLUMNS, ...PATH_COLUMNS] : CORE_COLUMNS);
  const mode = () => modes.find((m) => m.id === st.mode) || modes[0];
  const ready = () => !!(facts && link && link.ok);
  const active = () => ready() && st.open && modes.length > 0;
  let settled = false;                    // whether this sequence has facts is known
  /** The sequence before had facts (kept for the next visit), or the page was opened to show them: the arrangement does not wait for the answer. */
  let had = !!asked || !!ts.labelReview || recall();
  const opening = () => st.open && !settled && had;

  const card = new FactsCard(cardHost, { ctx, api, st, theme, env: () => ({ status, cols, link, facts, cur, counts: inside ? inside.counts : {}, recordings, judged: judged(), setInfo, sensorSet: viewSet() }),
    selectKey: (k) => selectKey(k), seek: (stored) => seekStored(stored) });
  const table = new ObjectTable(tableHost, { ctx, api, st, theme, modes: () => modes, env: () => ({ status, cols, link, facts, cur, recordings, sensorSet: viewSet() }),
    selectKey: (k) => selectKey(k), seek: (stored, k) => seekStored(stored, k), open: (row) => openElsewhere(row), filtersChanged: () => filtersChanged(), close: () => toggleTable(false) });

  // ------------------------------------------------------------------ loading
  async function start() {
    try { await open(); } finally { if (!cols && !life.signal.aborted) { settled = true; had = false; remember(false); env.relayout(); renderAll(); } }
  }

  async function open() {
    try {
      status = await api.status(life.signal);
      chip.hidden = false;
      if (!status.enabled || !status.store || status.store.state !== 'ok') {
        note = setupReason();
        renderBar();
        if (settings.get('ui.single_tab', '') === 'player') toggleSetup(true);         // the player on its own: the first start begins here
        return;
      }
      const [c, r] = await Promise.all([api.columns('', life.signal), api.recordings('', life.signal)]);
      cols = c;
      settled = false;
      loadSets(api, life.signal).then((l) => gotSets(l)).catch(() => {});          // never waited for: the facts do not need the list
      modes = modesFor(c.columns);
      recordings = new Map(r.recordings.map((/** @type {any} */ x) => [x.recording_key, x]));
      if (env.bundle()) onFrame(env.bundle());
      if (asked) { const a = asked; asked = null; await openAsked(a); }
    } catch (err) {
      if (isAbortError(err)) return;
      if (/** @type {any} */ (err).status === 404 && !status) return;    // the plugin is switched off: the player looks as without it
      note = errorText(err);
      chip.hidden = false;
      renderBar();
    }
  }

  function setupReason() {
    if (!status.enabled) return 'Sensor state is switched off.';
    // a folder that is simply not set: one plain sentence; the backend's text with its terminal commands is for developer mode
    if (!developerMode() && !String((status.settings && status.settings.store_folder) || '').trim()) return 'The results store folder is not set.';
    return (status.store && status.store.message) || 'The sensor state store is not set.';
  }

  /** Called when a frame is about to be drawn; loads the recording's facts when the sequence changed. @param {any} b */
  function onFrame(b) {
    if (!cols) return;
    const k = `${b.run}|${b.seq}`;
    if (k !== key) { key = k; link = null; facts = null; cur = null; note = ''; settled = false; load(b, k); }
    place(b);
  }

  /** @param {any} b @param {string} k */
  async function load(b, k) {
    const my = applyTo;
    renderBar();
    try {
      const l = await linkOf(b.run, b.seq);
      if (k !== key) return;
      link = l;
      if (l.ok) {
        const have = new Set(cols.columns.map((/** @type {any} */ c) => c.name));
        // a number filter of another recording may read a column of the store that is neither core nor the colour mode's: load it too
        if (st.filters.range.column && !have.has(st.filters.range.column)) st.filters.range = { column: have.has('distance_m') ? 'distance_m' : '', min: '', max: '' };
        const want = loadColumns(core(), mode(), st.filters, modes, have);
        const got = await factsOf(l.recording_key, want, st.sensorSet);
        if (k !== key || my !== applyTo) return;
        const doc = got.doc;
        if (got.note) setNote = got.note;
        const v = sceneView(doc, got.set);
        facts = v.facts;
        setInfo = v.info;
        st.sensorSet = v.asked;
        if (doc.truncated) ctx.bus.emit('toast', { kind: 'warn', message: `This recording has more than ${doc.max_rows} stored objects: the later frames have no colours.` });
      } else note = l.reason || 'No stored facts for this sequence.';
    } catch (err) {
      if (isAbortError(err) || k !== key) return;
      note = errorText(err);
    }
    settled = true;
    had = ready();
    remember(had);
    const now = env.bundle();
    if (now) place(now);
    env.relayout();
    renderAll();
    env.repoint();
    ctx.bus.emit('facts-settled', { run: b.run, seq: b.seq });
  }

  /** The set the facts on screen were made with ('' = as built). */
  function viewSet() { return setInfo && setInfo.name ? st.sensorSet : ''; }

  /** One recording read ahead (the next case to judge): its link and its facts, used once. @type {Map<string, Promise<any>>} */
  let early = new Map();
  /** What was read ahead, else asked for now; a failed or refused read-ahead is asked again. @param {string} id @param {() => Promise<any>} ask */
  const taken = (id, ask) => { const p = early.get(id); early.delete(id); return p ? p.then((v) => (v.ok === false ? ask() : v), ask) : ask(); };
  const linkOf = (/** @type {string} */ run, /** @type {string} */ seq) => taken(`link ${run}|${seq}`, () => api.get('link', { run, seq }, life.signal));
  const factsOf = (/** @type {string} */ recording, /** @type {string[]} */ want, /** @type {string} */ set) => taken(`facts ${recording}|${want}|${set}`, () => bundleOf(recording, want, life.signal, set));

  /** Read a recording before it is on screen; the one read ahead before is forgotten. @param {any} row @returns {Promise<{run: string, seq: string, index: number} | null>} */
  async function readAhead(row) {
    const { at } = await locate(row);
    if (!at || !cols) return null;
    const have = new Set(cols.columns.map((/** @type {any} */ c) => c.name)), want = loadColumns(core(), mode(), st.filters, modes, have), set = st.sensorSet;
    early = new Map([[`link ${at.run}|${at.seq}`, api.get('link', { run: at.run, seq: at.seq }, life.signal)], [`facts ${row.recording_key}|${want}|${set}`, bundleOf(row.recording_key, want, life.signal, set)]]);
    for (const p of early.values()) p.catch(() => {});
    return at;
  }

  /** The facts of a recording under a set; a set that is gone gives the facts as built and a plain sentence. @param {string} recording @param {string[]} want @param {AbortSignal} signal @param {string} [set] */
  async function bundleOf(recording, want, signal, set) {
    try {
      return { doc: await api.get('bundle', { recording_key: recording, cols: want.join(','), sensor_set: set }, signal), set, note: '' };
    } catch (err) {
      if (!set || isAbortError(err) || !setRefused(err)) throw err;
      return { doc: await api.get('bundle', { recording_key: recording, cols: want.join(','), sensor_set: '' }, signal), set: '', note: 'A set was not found, so all sensors.' };
    }
  }

  /** The list of sets came (after the first facts, never before): a set chosen earlier that the store no longer has is dropped. @param {any} l */
  function gotSets(l) {
    sets = l;
    const ok = usableSet(l, st.sensorSet || '');
    if (ok !== (st.sensorSet || '')) { setNote = 'A set was not found, so all sensors.'; applySet(ok); } else renderBar();
  }

  /** The user chose another set: the old view stays, with "applying sensor set ...", until the answer for the new one is there; then everything changes at once. @param {string} v */
  async function applySet(v) {
    if (v === (st.sensorSet || '')) return;
    if (!link || !link.ok || !facts) { st.sensorSet = v; applyTo++; key = ''; const b = env.bundle(); if (b) onFrame(b); return; }
    const was = st.sensorSet, my = ++applyTo, forKey = key;
    applying = v || 'as built';
    setNote = '';
    renderBar();
    try {
      const have = new Set(cols.columns.map((/** @type {any} */ c) => c.name));
      const want = loadColumns(core(), mode(), st.filters, modes, have);        // as load() does: the columns of the colour and filters, not every column ever loaded
      const got = await bundleOf(link.recording_key, want, life.signal, v);
      if (my !== applyTo) return;
      const out = applyOutcome(forKey, key, v);
      if (!out.swap) { applying = ''; st.sensorSet = out.set; key = ''; const b = env.bundle(); if (b) onFrame(b); return; }      // another sequence is on screen: it is loaded with the choice
      if (got.note) setNote = got.note;
      const doc = got.doc;
      const view = sceneView(doc, got.set);
      facts = view.facts;
      setInfo = view.info;
      st.sensorSet = view.asked;
      cur = null;
      inside = null;
      rangeMemo = null;
      card.forget();
      const now = env.bundle();
      if (now) place(now);
    } catch (err) {
      if (my !== applyTo || isAbortError(err)) return;
      if (applyOutcome(forKey, key, v).swap) st.sensorSet = was;
      ctx.bus.emit('toast', { kind: 'error', message: errorText(err) });
    }
    applying = '';
    renderAll();
    env.redraw();
    env.repoint();
  }

  /** Pair the boxes of the frame with the stored rows. @param {any} b */
  function place(b) {
    if (cur && cur.bundle === b && cur.facts === facts) return;
    inside = null;
    if (!facts || !link || !link.ok) { cur = null; return; }
    const f = link.frames.find((/** @type {any} */ x) => x.index === b.index);
    const rows = f ? facts.byFrame.get(f.frame_index) || [] : [];
    cur = { bundle: b, facts, rows, ...pairRows(b.frame.gt || [], rows), at: f ? f.frame_index : -1 };
    takePending();
  }

  /** Select the object somebody asked for, once its frame is on screen. */
  function takePending() {
    if (!pending || !cur || pending.on !== key || pending.frame !== cur.bundle.index) return;      // the recording before can stand on the same frame number
    const p = pending;
    pending = null;
    selectKey(p.key);
  }

  /** Values of a numeric fact that is not loaded yet. @param {Mode} m */
  async function ensureColumn(m) {
    if (!facts || !link || m.columns.every((c) => facts && facts.columns.has(c))) return;
    const f = facts;
    const doc = await api.get('bundle', { recording_key: link.recording_key, cols: m.columns.join(','), sensor_set: viewSet() }, life.signal);
    const add = indexFacts(doc);
    for (const [k, r] of add.byKey) { const to = f.byKey.get(k); if (to) for (const c of m.columns) to[c] = r[c]; }
    m.columns.forEach((c) => f.columns.add(c));
    rangeMemo = null;                                 // a range taken while the values were missing is wrong now
  }

  /** The filters read columns that are not loaded (a filter chosen on a column after the recording was opened): load them. */
  async function ensureFilterColumns() {
    if (!facts || !cols) return;
    const f = facts, have = new Set(cols.columns.map((/** @type {any} */ c) => c.name));
    const miss = [...new Set(activeFilters(st.filters, modes).map((x) => x.column))].filter((c) => have.has(c) && !f.columns.has(c));
    if (!miss.length) return;
    try { await ensureColumn({ columns: miss }); } catch (err) { if (!isAbortError(err)) ctx.bus.emit('toast', { kind: 'error', message: errorText(err) }); }
  }

  // ------------------------------------------------------------------ look of the boxes
  const selectedGt = () => { const s = ctx.store.getState(); return cur && s.frame === cur.bundle.index ? s.selectedGt : null; };
  const selectedRow = () => { const id = selectedGt(); return cur && id !== null ? cur.rowOf.get(id) || null : null; };
  /** @type {{m: Mode, facts: any, range: [number, number]} | null} */
  let rangeMemo = null;
  /** Whether the numbers of the colour mode are still on their way. */
  const loadingMode = () => { const m = mode(); return !!(m && !m.cats && facts && !m.columns.every((c) => facts && facts.columns.has(c))); };
  const range = () => {
    const m = mode();
    if (loadingMode()) return /** @type {[number, number]} */ ([0, 1]);          // not kept: the real range comes with the values
    if (!rangeMemo || rangeMemo.m !== m || rangeMemo.facts !== facts) rangeMemo = { m, facts, range: m.cats || !facts ? [0, 1] : numericRange(m, facts.rows) };
    return rangeMemo.range;
  };

  /**
   * What the views draw for the labelled boxes: BEV items, 3D boxes with bands and lines, camera boxes; null while the layer is not active.
   * Boxes that do not pass the filters are left out, except the selected one and the one that hides it.
   * @param {any[]} gts visible boxes of the frame
   */
  function scene(gts) {
    if (!active() || !cur) return null;
    const m = mode(), th = theme(), rg = range(), flt = activeFilters(st.filters, modes);
    const sel = selectedGt(), row = selectedRow();
    const hiderId = row && row.hidden_by_object_key ? cur.gtOf.get(row.hidden_by_object_key) ?? null : null;
    const pal = palette();
    /** @type {any[]} */ const bev = [];
    /** @type {any[]} */ const boxes = [];
    /** @type {any[]} */ const cam = [];
    const deco = pathDecoration(th);
    const lane = laneDecoration(pal, gts, row);
    // the road (our path and the lanes) belongs to no box: the boxes of the models keep it (result_layers.js)
    const road = { bev: [...lane.bev, ...deco.bev], bands: [...lane.bands, ...deco.bands], lines: [...lane.lines, ...deco.lines], ground: [...lane.ground, ...deco.ground] };
    bev.push(...road.bev);
    const lines = [...road.lines];
    for (const g of gts) {
      const r = cur.rowOf.get(g.id) || null;
      const isSel = g.id === sel, isHider = g.id === hiderId;
      if (!isSel && !isHider && flt.length && !(r && flt.every((f) => passes(r, f)))) continue;
      const look = boxLook(m, r, th, rg);
      const covered = isSel && hiderId !== null && row && row.hidden_by_traffic_share > 0;
      const tag = isHider ? 'in front' : covered ? `covered ${Math.round(100 * /** @type {any} */ (row).hidden_by_traffic_share)} %` : (st.counts && countWords(r)) || undefined;
      const width = isHider ? 2.4 : look.unknown ? 1 : 1.5;
      // in the image a box behind another one is dashed whatever the colours mean
      const camDash = r && String(r.camera_visibility || '').startsWith('hidden_') ? [5, 3] : look.dash;
      const common = { center: g.center, size: g.size, yaw: g.yaw, selected: isSel, halo: true, tag, width, pick: { type: 'gt', id: g.id } };
      bev.push({ ...common, kind: 'box', stroke: look.color, fill: withAlpha(look.color, look.unknown ? 0.06 : 0.2), dash: look.dash || undefined, top: true, priority: isSel ? 1 : 0 });
      boxes.push({ ...common, color: look.color, fill: look.color, dash: look.dash || undefined });
      cam.push({ ...common, color: look.color, fill: isSel || isHider ? look.color : undefined, dash: camDash || undefined });
    }
    const box = shownHere();
    if (box) {
      const color = box.wrong ? pal.fp : pal.hover, one = { center: box.center, size: box.size, yaw: box.yaw, tag: box.tag, dash: [6, 4], width: 2.2, halo: true };
      bev.push({ ...one, kind: 'box', stroke: color, fill: withAlpha(color, 0.12), top: true, priority: 1 });
      boxes.push({ ...one, color, fill: color });
      cam.push({ ...one, color });
    }
    for (const b of (suspects && link && suspects.recording_key === link.recording_key && suspects.frames.get(cur.at)) || []) {
      const color = SLOT_COLORS[th][b.slot % SLOT_COLORS[th].length], one = { center: b.center, size: b.size, yaw: b.yaw, tag: b.tag, dash: [6, 4], width: 2.2, halo: true };
      bev.push({ ...one, kind: 'box', stroke: color, fill: withAlpha(color, 0.1), top: true, priority: 1 });
      boxes.push({ ...one, color });
      cam.push({ ...one, color });
    }
    // the sight line: from the camera that judged the view, through the box in front, to the selected one
    const hider = hiderId === null ? null : gts.find((g) => g.id === hiderId);
    const self = sel === null ? null : gts.find((g) => g.id === sel);
    if (hider && self) {
      const from = cameraPosition(row && row.best_camera);
      const ink = pal.hover;
      bev.push({ kind: 'line', points: [from, self.center], stroke: withAlpha(ink, 0.5), width: 1, dash: [2, 4], top: true });
      bev.push({ kind: 'line', points: [self.center, hider.center], stroke: ink, width: 1.6, arrow: true, top: true });
      lines.push({ points: [from, self.center], color: withAlpha(ink, 0.5), width: 1, dash: [2, 4] });
      lines.push({ points: [self.center, hider.center], color: ink, width: 1.8 });
    }
    return { bev, boxes, cam, bands: road.bands, lines, ground: road.ground, road };
  }

  /** The predicted box of the metrics view, when its frame is on screen. */
  function shownHere() {
    return shown && cur && link && link.recording_key === shown.recording_key && cur.at === shown.frame_index ? shown : null;
  }

  /** Draw what the models see at the place of a case without a label, in every frame of it, until another case or null. @param {any} c a case of the queue */
  function showModelBoxes(c) {
    if (!c && !suspects) return;
    suspects = c ? { recording_key: c.recording_key, frames: new Map() } : null;
    for (const b of c ? boxesOf(c) : []) {
      const at = [b.x_m, b.y_m, b.z_m, b.length_m, b.width_m, b.height_m, b.yaw_deg];
      if (!at.every(Number.isFinite)) continue;
      const l = suspects?.frames.get(b.frame_index) || [];
      l.push({ slot: b.slot, center: at.slice(0, 3), size: at.slice(3, 6), yaw: (b.yaw_deg * Math.PI) / 180, tag: `${shortName(b.model)} ${Number(b.score).toFixed(2)}` });
      suspects?.frames.set(b.frame_index, l);
    }
    env.redraw();
  }

  /** @param {string | null | undefined} id */
  function cameraPosition(id) {
    const list = (cur && cur.bundle.frame.cameras) || [];
    const c = list.find((/** @type {any} */ x) => x.id === id) || list.find((/** @type {any} */ x) => judged().includes(x.id)) || list[0];
    return c ? [c.t[0], c.t[1], c.t[2]] : [0, 0, 1.5];
  }

  /** Cameras the store judged the visibility for. @returns {string[]} */
  function judged() {
    if (setInfo) return Array.isArray(setInfo.cameras) ? setInfo.cameras.map(String) : [];
    const g = cols && cols.groups.find((/** @type {any} */ x) => Array.isArray(x.params && x.params.cameras));
    return g ? g.params.cameras : [];
  }

  /** The lanes beside our path are shown: the switch is on (it follows the one of the path until it is touched). */
  const lanesOn = () => st.path && st.lanes !== false;

  /** The extension of the path of the recording on screen, once per recording. */
  function extOf() {
    if (!extMemo || extMemo.link !== link) extMemo = { link, ext: extensions(link.ego, link.lane.extend) };
    return extMemo.ext;
  }

  /**
   * The estimated lanes beside our path for this frame (see sensor_state_lanes.js): none when it cannot be told how many there are.
   * @param {ReturnType<typeof palette>} pal @param {any[]} gts boxes on screen @param {Row | null} sel row of the selected box
   */
  function laneDecoration(pal, gts, sel) {
    const none = { bev: [], lines: [], ground: [], bands: [] };
    const w = link && link.lane && link.lane.width_m, max = link && link.lane && link.lane.max_lanes;
    if (!lanesOn() || !cur || !link || !link.ego || !(w > 0) || !(max >= 1) || !facts || !facts.columns.has('road_place') || !facts.columns.has('lane_rel')) return none;
    if (!laneMemo || laneMemo.link !== link) laneMemo = { link, sheet: laneSheet(link.ego, extOf(), w, max) };
    const sheet = laneMemo.sheet;
    const at = link.ego.findIndex((/** @type {any} */ e) => e.frame_index === cur?.at);
    if (!sheet || at < 0) return none;
    if (!chosenMemo || chosenMemo.facts !== facts || chosenMemo.at !== at) {
      chosenMemo = { facts, at, choice: acrossNear(rowsAround(facts.byFrame, link.ego, at, ACROSS_S)) ? null : chooseLanes(rowsAround(facts.byFrame, link.ego, at, NEAR_S), max, link.lane.count) };
    }
    if (!chosenMemo.choice) return none;
    const stress = sel && sel.road_place === 'lane' && Number.isInteger(sel.lane_rel) && sel.lane_rel !== 0 ? sel.lane_rel : null;
    return laneItems({ sheet, at, choice: chosenMemo.choice, emphasis: stress, ink: pal.textDim, strong: pal.text, boxes: gts.map((g) => g.center) });
  }

  /** The path ego drove and the lane band around it (estimates), in the axes of this frame. @param {'dark' | 'light'} th */
  function pathDecoration(th) {
    /** @type {any[]} */ const bev = [];
    /** @type {any[]} */ const bands = [];
    /** @type {any[]} */ const lines = [];
    /** @type {any[]} the borders ahead, for the cameras */ const ground = [];
    const w = link && link.lane && link.lane.width_m;
    if (!st.path || !cur || !link || !link.ego || !(w > 0)) return { bev, bands, lines, ground };
    const at = link.ego.findIndex((/** @type {any} */ e) => e.frame_index === cur?.at);
    const p = pathInFrame(link.ego, at, extOf());
    if (!p) return { bev, bands, lines, ground };
    const flat = (/** @type {any[]} */ pts) => pts.map((q) => [q[0], q[1], 0.03]);
    const ink = PALETTE[th][0];
    // the extension: no centre line, wide dashes, fading out
    for (const pts of [p.before, p.after]) {
      const b = band(pts, w / 2), n = b.mid.length - 1, parts = Math.min(6, n);
      for (let i = 0; i < parts; i++) {
        const from = Math.floor((i * n) / parts), to = Math.floor(((i + 1) * n) / parts) + 1, a = 1 - i / parts;
        const left = b.left.slice(from, to), right = b.right.slice(from, to), edge = withAlpha(ink, 0.7 * a);
        bev.push({ kind: 'area', points: [...left, ...right.slice().reverse()], fill: withAlpha(ink, 0.08 * a) });
        for (const e of [left, right]) bev.push({ kind: 'line', points: e, stroke: edge, width: 1, dash: [2, 5] });
        bands.push({ left, right, fill: withAlpha(ink, 0.08 * a), edge, dash: [2, 5] });
        if (pts === p.after) for (const e of [left, right]) ground.push({ points: flat(e), color: edge, width: 1.6, dash: [2, 5] });
      }
    }
    for (const [pts, a] of /** @type {[any, number][]} */ ([[p.points.slice(0, p.here + 1), 0.05], [p.points.slice(p.here), 0.16]])) {
      const b = band(pts, w / 2);
      if (!b.mid.length) continue;
      bev.push({ kind: 'area', points: [...b.left, ...b.right.slice().reverse()], fill: withAlpha(ink, a) });
      for (const e of [b.left, b.right]) bev.push({ kind: 'line', points: e, stroke: withAlpha(ink, a * 3.5), width: 1, dash: [6, 4] });
      bands.push({ left: b.left, right: b.right, fill: withAlpha(ink, a), edge: withAlpha(ink, a * 3.5), dash: [6, 4] });
      if (pts[0] !== p.points[0] || p.here === 0) {              // the part ahead: centre line and where it ends
        bev.push({ kind: 'line', points: b.mid, stroke: withAlpha(ink, 0.75), width: 1.4 });
        for (const e of [b.left, b.right]) ground.push({ points: flat(e), color: withAlpha(ink, 0.85), width: 2 });
        lines.push({ points: b.mid.map((/** @type {any} */ q) => [q[0], q[1], 0.03]), color: withAlpha(ink, 0.75), width: 1.4 });
        const l = b.left[b.left.length - 1], r = b.right[b.right.length - 1], end = b.mid[b.mid.length - 1];
        bev.push({ kind: 'line', points: [l, r], stroke: ink, width: 2, top: true });
        lines.push({ points: [[...l, 0.03], [...r, 0.03]], color: ink, width: 2 });
        bev.push({ kind: 'text', x: end[0] + 0.8, y: end[1] - w / 2 - 0.6, text: 'recording ends', color: withAlpha(ink, 0.95), top: true, reserve: true });
      }
    }
    return { bev, bands, lines, ground };
  }

  // ------------------------------------------------------------------ points
  /** Quiet colours of a cloud, or null when the player's own colours apply (no cloud: only whether they do). @param {import('./player_logic.js').Cloud | null} cl */
  function pointColors(cl) {
    const quiet = (active() || opening()) && st.quiet;
    if (!cl) return quiet ? new Uint32Array(0) : null;
    return quiet ? quietColors(cl.cols.z, cl.header.kind === 'radar' ? 'radar' : 'lidar', theme()) : null;
  }

  /** Layers with only the points inside the selected box (drawn over the others), and the counts for the facts card. */
  function insideLayers() {
    const row = selectedRow(), id = selectedGt();
    if (!active() || !cur || id === null) { inside = null; return []; }
    const clouds = env.clouds();
    const k = `${cur.bundle.run}|${cur.bundle.seq}|${cur.bundle.index}|${id}|${setInfo ? setInfo.name : ''}|${[...clouds.values()].map((c) => c.n).join()}|${theme()}`;
    if (inside && inside.key === k) return inside.layers;
    const box = (cur.bundle.frame.gt || []).find((/** @type {any} */ g) => g.id === id);
    /** @type {any[]} */ const layers = [];
    /** @type {Record<string, any>} */ const counts = {};
    if (box) {
      for (const [sid, cl] of clouds) {
        const kind = cl.header.kind === 'radar' ? 'radar' : 'lidar', rule = COUNT_RULES[kind];
        if (!inSet(setInfo, kind, sid)) { if (kind === 'lidar') counts[sid] = { kind, off: true }; continue; }    // a sensor the set does not use is not counted
        const params = ruleParams(cols.groups, rule.column);
        const got = pointsInBox({ x: cl.cols.x, y: cl.cols.y, z: cl.cols.z }, box, { margin: params.margin, clearance: rule.clearance ? params.clearance : 0, z: rule.z });
        counts[sid] = { kind, partial: partialRadar(setInfo, sid), stored: row ? row[rule.column] : null, count: got.count, ruleCount: params.margin === undefined ? null : got.ruleCount, params, thin: { shown: cl.n, total: cl.header.total } };
        /** @type {number[]} */ const at = [];
        const mask = got.ruleMask || got.inside;
        for (let i = 0; i < mask.length; i++) if (mask[i]) at.push(i);
        if (!at.length) continue;
        const take = (/** @type {Float32Array} */ v) => Float32Array.from(at, (i) => v[i]);
        layers.push({ sensor: `inside:${sid}`, from: sid, at, xs: take(cl.cols.x), ys: take(cl.cols.y), zs: take(cl.cols.z), n: at.length,
          colors: new Uint32Array(at.length).fill(packRGB(cssRGB(INSIDE_COLOR[theme()][kind]))), mask: new Uint8Array(at.length).fill(1), extra: kind === 'radar' ? 3 : 1 });
      }
    }
    inside = { key: k, layers, counts };
    return layers;
  }

  /** A click on a highlighted point means the point of the full cloud. @param {any} p */
  function resolvePick(p) {
    if (!p || p.type !== 'point' || !String(p.sensor).startsWith('inside:') || !inside) return p;
    const l = inside.layers.find((x) => x.sensor === p.sensor);
    return l ? { type: 'point', sensor: l.from, i: l.at[p.i] } : null;
  }

  // ------------------------------------------------------------------ camera choice
  /** Camera for the stage: the chosen one, else the one that sees the selected box best, else the primary. @param {any[]} cams @param {string | null} primary */
  function stageCamera(cams, primary) {
    const ids = cams.map((c) => c.id);
    if (st.camera !== 'auto' && ids.includes(st.camera)) return st.camera;
    const first = primary && ids.includes(primary) ? primary : ids[0] ?? null;
    const s = ctx.store.getState();
    const b = env.bundle();
    const g = b && s.selectedGt !== null && s.frame === b.index ? (b.frame.gt || []).find((/** @type {any} */ x) => x.id === s.selectedGt) : shownHere();
    if (!g) return first;
    const rank = rankCameras(g, cams.filter((c) => !isFc1View(c.id)));      // a crop of fc1 is a choice of the user
    const p = rank.find((r) => r.id === first);
    return p && p.score > 0.5 ? first : rank[0] && rank[0].sees ? rank[0].id : first;     // stay with the primary while it shows the box
  }

  // ------------------------------------------------------------------ selection and jumps
  /** Select an object of the frame on screen by its stored key. @param {string} k */
  function selectKey(k) {
    if (!cur) return;
    const id = cur.gtOf.get(k);
    if (id === undefined) { ctx.bus.emit('toast', { kind: 'warn', message: 'This object has no box in this frame of the run.' }); return; }
    const g = (cur.bundle.frame.gt || []).find((/** @type {any} */ x) => x.id === id);
    ts.lastPick = 'gt';
    ctx.store.set({ selectedGt: id, selectedDet: null, selectedQuery: null, selectedTrack: g && g.track_id >= 0 ? g.track_id : null });
  }

  /** Jump to a stored frame of this recording (and select an object there). @param {number} stored @param {string} [k] */
  function seekStored(stored, k) {
    const f = link && link.frames.find((/** @type {any} */ x) => x.frame_index === stored);
    if (!f) { ctx.bus.emit('toast', { kind: 'warn', message: 'This run does not have that frame.' }); return; }
    if (cur && f.index === cur.bundle.index) { if (k) selectKey(k); return; }
    if (k) pending = { key: k, on: key, frame: f.index };
    ctx.store.set({ frame: f.index, playing: false });
  }

  /** A row of the metrics view: its recording and frame, the object selected, its predicted box drawn. @param {any} a */
  async function openAsked(a) {
    st.open = true;
    if (a.prediction_key && a.run_id) {
      try {
        const b = await api.get('metrics/box', { run_id: a.run_id, recording_key: a.recording_key, prediction_key: a.prediction_key }, life.signal);
        const wrong = a.what === 'false';
        shown = { recording_key: a.recording_key, frame_index: a.frame_index, center: [b.x_m, b.y_m, b.z_m], size: [b.length_m, b.width_m, b.height_m], yaw: (b.yaw_deg * Math.PI) / 180, wrong, run: a.run_name || '', cls: b.class || '',
          tag: `${wrong ? 'false box' : 'box'} ${Number(b.score).toFixed(2)}` };
      } catch (err) { if (isAbortError(err)) return; ctx.bus.emit('toast', { kind: 'warn', message: `The box cannot be drawn: ${errorText(err)}` }); }
    }
    ctx.store.set({ selectedGt: null, selectedDet: null, selectedQuery: null, selectedTrack: null });
    await openElsewhere(a);
    renderAll();
    env.redraw();
  }

  /** The filters of this page as a condition of the metrics view. */
  function toMetrics() {
    const types = new Map(cols.columns.map((/** @type {any} */ c) => [c.name, c.type])), to = ctx.tabState('cohorts');
    Object.assign(to, { source: 'sensor_state', metrics: { ...to.metrics, text: filtersToSql(activeFilters(st.filters, modes), (c) => types.get(c)), name: '', list: '', why: '' } });
    ctx.navigate('cohorts', { playing: false });
  }

  /** Open a row of another recording: in this run when it has the recording, else in the original data. No frame: the first one. @param {any} row */
  async function openElsewhere(row) {
    if (link && link.ok && row.recording_key === link.recording_key && link.frames.some((/** @type {any} */ x) => x.frame_index === row.frame_index)) { seekStored(row.frame_index, row.object_key); return; }
    const to = await locate(row);
    if (life.signal.aborted) return;
    if (!to.at) { ctx.bus.emit('toast', { kind: 'warn', message: NO_RUN }); return; }
    pending = row.object_key ? { key: row.object_key, on: `${to.at.run}|${to.at.seq}`, frame: to.at.index } : null;
    ctx.store.set({ run: to.at.run, seq: to.at.seq, frame: to.at.index, playing: false });
    if (link && link.recording_key === row.recording_key) takePending();      // it was on screen already
  }

  /** Where a stored frame can be shown: in this run when it has the recording, else in the original data. `at` null: nowhere, `why` says the last reason. @param {any} row
   * @returns {Promise<{at: {run: string, seq: string, index: number} | null, why: string}>} */
  async function locate(row) {
    let why = NO_RUN;
    for (const run of new Set([ctx.store.getState().run, status && status.original_run])) {
      if (!run) continue;
      try {
        const m = await ctx.data.manifest(run);
        const q = (m.sequences || []).find((/** @type {any} */ x) => x.split_sha === row.recording_key);
        if (!q) continue;
        const l = await api.get('link', { run, seq: q.id }, life.signal);
        const timed = l.ok && row.time_ns ? l.ego.find((/** @type {any} */ x) => x.frame_time_ns === row.time_ns) : null, at = row.frame_index ?? (timed ? timed.frame_index : null);
        const f = l.ok && l.frames.find((/** @type {any} */ x) => at === null || x.frame_index === at);
        if (f) return { at: { run, seq: q.id, index: f.index }, why: '' };
        why = l.ok ? 'This run does not have that frame.' : l.reason || NO_RUN;
      } catch (err) { if (isAbortError(err)) break; why = errorText(err); }
    }
    return { at: null, why };
  }

  /** The sequence on screen has no facts: open the first one that has, in this run or in the original data. */
  async function toFacts() {
    const have = withFacts([...recordings.values()]), here = link ? link.recording_key : null;
    for (const run of [ctx.store.getState().run, status && status.original_run]) {
      if (!run) continue;
      try {
        const hit = firstWithFacts((await ctx.data.manifest(run)).sequences, have, here);
        if (hit) { await openElsewhere({ recording_key: hit.recording }); return; }
      } catch (err) { if (isAbortError(err)) return; }
    }
    ctx.bus.emit('toast', { kind: 'warn', message: 'No run here shows a sequence of this store. Set the original dataset folder (Sensor state, settings) to open the recordings of the store.' });
  }

  // ------------------------------------------------------------------ bar
  function chipClick() {
    if (!status || !status.enabled || !status.store || status.store.state !== 'ok') { toggleSetup(); return; }
    st.open = !st.open;
    env.relayout();
    renderAll();
    env.repoint();
  }

  /** @param {boolean} [on] */
  function toggleSetup(on) {
    const show = on ?? setupHost.hidden;
    setupHost.hidden = !show;
    setupHost.closest('.tab')?.classList.toggle('setting-up', show && !env.bundle());
    clear(setupHost);
    if (!show) return;
    setupHost.append(setupForm({ status, api, buildFacts: (known) => { openFactsForm(ctx.tabState('launcher'), known); ctx.navigate('launcher'); }, close: env.bundle() || settings.get('ui.single_tab', '') !== 'player' ? () => toggleSetup(false) : null, saved: async () => {
      toggleSetup(false);
      cols = null; key = ''; link = null; facts = null; cur = null; note = '';
      ctx.bus.emit('reload-data');                       // the run list and every cache of the browser: the folders may be different ones
    } }));
  }

  /** @param {boolean} [on] */
  function toggleTable(on) {
    st.table = on ?? !st.table;
    env.relayout();
    renderAll();
  }

  /** @param {string} id */
  async function setMode(id) {
    st.mode = id;
    try { await ensureColumn(mode()); } catch (err) { if (isAbortError(err)) return; ctx.bus.emit('toast', { kind: 'error', message: errorText(err) }); }
    renderAll();
    env.redraw();
  }

  async function filtersChanged() {
    await ensureFilterColumns();                      // a filter never reads a column that is not loaded
    renderBar();
    table.render();
    env.redraw();
  }

  /** @param {string} id */
  function toggleFacet(id) {
    const f = st.filters.facets;
    f[mode().id] = f[mode().id] === id ? '' : id;
    filtersChanged();
  }

  function renderBar() {
    const on = ready();
    chip.classList.toggle('on', on && st.open);
    chip.setAttribute('aria-pressed', on && st.open ? 'true' : 'false');
    chip.title = on ? 'Show or hide the stored facts of the objects' : note || 'Sensor state';
    bar.hidden = !(st.open && (on || opening() || (note && status && status.enabled)));
    if (bar.hidden) { for (const x of [partSel, partLegend, partRest]) { clear(x); delete x.dataset.sig; } return; }
    /** @type {Node[]} */ const kids = [];
    const only = (/** @type {Node[]} */ rest, /** @type {string} */ sig) => { for (const x of [partSel, partLegend]) { clear(x); delete x.dataset.sig; } patchRegion(partRest, rest, sig); };
    const gear = h('button', { class: 'btn btn-icon', type: 'button', title: 'Sensor state settings: store and dataset folders', 'aria-label': 'Sensor state settings', onclick: () => toggleSetup() }, '⚙');
    if (opening()) { only([h('span', { class: 'ss-note', role: 'status' }, 'Reading the stored facts of this sequence …')], 'pending'); return; }
    if (!on) {
      const others = settled && withFacts([...recordings.values()]).size > 0;       // this sequence has none, the store has some
      const go = others ? [h('button', { class: 'btn btn-sm', type: 'button', onclick: () => toFacts() }, 'Go to a sequence with facts')] : [];
      only([h('span', { class: 'ss-note' }, note), ...go, h('span', { class: 'spacer' }), gear], `note|${note}|${others}`);
      return;
    }
    const m = mode();
    if (!m) { only([h('span', { class: 'ss-note' }, 'This store has no fact that can colour a box.'), h('span', { class: 'spacer' }), gear], 'nomode'); return; }
    const cats = modes.filter((x) => x.cats), nums = modes.filter((x) => !x.cats);
    const groupOf = (/** @type {Mode} */ x) => (cols.columns.find((/** @type {any} */ c) => c.name === x.columns[0]) || {}).group || '';
    const sel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Colour boxes by', title: 'What the colours of the boxes mean (key v: next)',
      onchange: () => setMode(sel.value) },
    ...cats.map((x) => h('option', { value: x.id }, x.label)),
    nums.length ? h('optgroup', { label: 'Numbers' }, nums.map((x) => h('option', { value: x.id }, `${fullName(x.columns[0], groupOf(x))}${x.unit ? ` (${x.unit})` : ''}`))) : null));
    sel.value = m.id;
    const leg = legend(m);
    kids.push(h('span', { class: 'spacer' }));
    const away = workbenchHidden();
    if (away) kids.push(h('span', { class: 'ss-hidden-note', role: 'status', title: 'The class, status, range, search and show / hide switches of the workbench also apply here. The legend counts the boxes of the frame, shown or not.' },
      `${away} ${away === 1 ? 'box is' : 'boxes are'} hidden by the filters of the workbench`,
      h('button', { class: 'btn btn-sm', type: 'button', onclick: () => resetWorkbenchFilters() }, 'Show them')));
    const n = activeFilters(st.filters, modes).length;
    if (n) kids.push(h('button', { class: 'btn btn-sm', type: 'button', title: 'Show every object again', onclick: () => { st.filters.facets = {}; st.filters.range = { ...st.filters.range, min: '', max: '' }; filtersChanged(); } }, `Clear ${n === 1 ? 'filter' : 'filters'}`));
    const sw = (/** @type {'path' | 'quiet' | 'counts'} */ k, /** @type {string} */ label, /** @type {string} */ title, /** @type {() => void} */ fn) => h('label', { class: 'field ss-switch', title },
      h('input', { type: 'checkbox', checked: st[k], onchange: (/** @type {Event} */ e) => { st[k] = /** @type {HTMLInputElement} */ (e.target).checked; fn(); } }), h('span', null, label));
    const lane = link.lane && link.lane.width_m, box = shownHere();
    if (box) kids.push(h('span', { class: 'ss-hidden-note', role: 'status', title: `A box of ${box.run}, drawn dashed because the metrics view asked for it.` }, `${box.tag}, ${box.cls}, ${box.run}`,
      h('button', { class: 'btn btn-icon', type: 'button', title: 'Hide this box', 'aria-label': 'Hide this box', onclick: () => { shown = null; renderBar(); env.redraw(); } }, '✕')));
    if (fromMetrics) kids.push(backButton());
    const metrics = TAB_IDS.includes('cohorts') && !settings.get('ui.single_tab', '');
    if (metrics) kids.push(h('button', { class: 'btn btn-sm', type: 'button', title: 'Precision, recall and false boxes for the objects these filters choose, over all recordings (Weak spots & queries)', onclick: () => toMetrics() }, 'Metrics for this selection'));
    kids.push(
      lane ? sw('path', 'Our path', `The path we really drove in this recording and a band ${lane} m wide around it. Both are estimates: there is no map and no lane detector.${link.lane.extend ? ' The dotted part beyond the end of the recording is a short extension, a weaker estimate; boxes placed on it are dashed.' : ' The path ends where the recording ends.'}`, () => { if (lanesSwitch) lanesSwitch.disabled = !st.path; env.redraw(); }) : '',
      lane && link.lane.max_lanes >= 1 ? lanesControl(lane) : '',
      sw('quiet', 'Quiet points', 'Points in grey by height and none in the image, so that the boxes stand out. Off: the point colours of the player.', () => env.repoint()),
      sw('counts', 'Point counts', 'Lidar (L) and radar (R) points inside every labelled box', () => env.redraw()), gear);
    // what the elements and handlers depend on; counts, classes and texts are patched in place, so an open menu and the focus stay
    const setBox = setControl();
    patchRegion(partSel, [h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'Colour boxes by'), sel), ...setBox.nodes], [m.id, cats.map((x) => x.id), nums.map((x) => x.id), setBox.sig].join('|'));
    patchRegion(partLegend, [leg], /** @type {string} */ (leg.getAttribute('data-k')));
    patchRegion(partRest, kids.filter(Boolean), [!!away, !!n, !!lane, !!(lane && link.lane.extend), !!(lane && link.lane.max_lanes >= 1), box ? box.tag : '', metrics].join('|'));
  }

  const backButton = () => h('button', { class: 'btn btn-sm', type: 'button', onclick: () => ctx.navigate('cohorts') }, 'Back to the metrics');

  /** The switch "Lanes (estimate)" beside the one of the path. @param {number} width lane width (m) of the store */
  function lanesControl(width) {
    const input = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: st.lanes !== false, disabled: !st.path,
      onchange: () => { st.lanes = input.checked; env.redraw(); } }));
    lanesSwitch = input;
    return h('label', { class: 'field ss-switch', title: `The lanes beside our path, only as many as vehicles drive in next to us around this moment. They run parallel to the path we drove, each ${width} m wide: there are no lane markings and no map. Wrong when we change lanes, at ramps and at intersections, and where the real lanes are wider or narrower. Needs "Our path".` },
      input, h('span', null, 'Lanes (estimate)'));
  }

  /** The chip "seen with: X" and the switch of the sensor set: one choice for the whole screen (colours, legend, card, table, strip). */
  function setControl() {
    const l = sets;
    if (!l) return { nodes: [], sig: '' };
    if (l.parts === false || !l.sets.length) return { nodes: [h('span', { class: 'badge badge-neutral st-chip', title: OLD_STORE }, 'seen with: as built')], sig: 'old' };
    const shown = applying ? (applying === 'as built' ? '' : applying) : st.sensorSet;
    const info = setInfo;
    const title = info ? [contentOf(info), sourceText(info.source), ...(info.notes || [])].filter(Boolean).join('\n') : 'The totals as the build wrote them, whatever the model uses';
    const pick = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Sensor set', title: 'Which sensors the colours, counts and facts are seen with. A set is not what a model was trained or run with: it only chooses which sensor data count.', onchange: () => applySet(pick.value) },
      h('option', { value: '' }, 'as built'), l.sets.map((s) => h('option', { value: s.name, title: contentOf(s.values) }, s.name))));
    pick.value = l.sets.some((s) => s.name === shown) ? shown : '';
    const nodes = [h('span', { class: 'badge badge-neutral st-chip', title }, `seen with: ${info ? info.name : 'as built'}`), pick];
    if (applying) nodes.push(h('span', { class: 'dim ss-applying', role: 'status' }, 'applying sensor set …'));
    if (setNote) nodes.push(h('span', { class: 'dim', role: 'status' }, setNote));
    return { nodes, sig: `${l.sets.map((s) => s.name)}|${shown}|${info ? info.name : ''}|${applying}|${setNote}` };
  }

  /** How many labelled boxes of this frame the filters of the workbench (GT switch, classes, statuses, range, search) keep out of the views. */
  function workbenchHidden() {
    const b = env.bundle();
    if (!b || !cur || cur.bundle !== b) return 0;
    return Math.max(0, (b.frame.gt || []).length - visibleObjects(b, ctx.store.getState()).gts.length);
  }

  function resetWorkbenchFilters() {
    const d = defaultFilters();
    ctx.store.setFilters({ showGt: d.showGt, classes: d.classes, statuses: d.statuses, maxRange: d.maxRange, search: d.search });
  }

  /** @param {Mode} m */
  function legend(m) {
    const th = theme();
    const rows = cur ? [...(cur.bundle.frame.gt || [])].map((/** @type {any} */ g) => cur?.rowOf.get(g.id) || null) : [];
    if (!m.cats && loadingMode()) return h('span', { class: 'ss-legend dim', role: 'status', 'data-k': 'loading' }, 'loading the numbers …');
    if (!m.cats) {
      const [lo, hi] = range(), known = rows.filter((r) => r && typeof r[m.columns[0]] === 'number').length;
      const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => `rgb(${rampRGB(rampPos(lo + t * (hi - lo), [lo, hi], th)).join(',')}) ${t * 100}%`).join(',');
      const f = (/** @type {number} */ v) => formatCell(v, undefined);
      return h('span', { class: 'ss-legend', 'data-k': `ramp${rows.length > known ? '+u' : ''}`, title: `${factName(m.columns[0])}: range of this recording (2nd to 98th percentile)` }, h('span', { class: 'mono' }, f(lo)),
        h('span', { class: 'ss-ramp', style: `background:linear-gradient(90deg,${stops})` }), h('span', { class: 'mono' }, `${f(hi)}${m.unit ? ` ${m.unit}` : ''}`),
        rows.length > known ? h('span', { class: 'ss-key ss-key-static' }, swatch(UNKNOWN_COLOR[th], true), 'unknown', h('b', null, String(rows.length - known))) : null);
    }
    const chosen = st.filters.facets[m.id] || '';
    const cams = m.id === 'visibility' ? judged() : [], ofs = m.id === 'visibility' ? ofText(setInfo, cams) : '';
    const entries = legendOf(m, rows);
    return h('span', { class: 'ss-legend', role: 'group', 'data-k': `cats:${entries.map((e) => e.id)}:${ofs}`, 'aria-label': `Legend: ${m.label}. Click an entry to show only these objects.` }, entries.map((e) => {
      const color = e.cat ? PALETTE[th][e.cat.color] : UNKNOWN_COLOR[th];
      return h('button', { class: `ss-key${chosen && chosen !== e.id ? ' off' : ''}${chosen === e.id ? ' on' : ''}${e.count ? '' : ' none'}`, type: 'button', 'aria-pressed': String(chosen === e.id),
        title: `${e.count} in this frame. Click: show only these${e.id === UNKNOWN_ID ? ' (the store could not know the value)' : ''}`, onclick: () => toggleFacet(e.id) },
      swatch(color, !!(e.cat ? e.cat.dash : true)), e.label, h('b', null, String(e.count)));
    }), ofs ? h('span', { class: 'dim ss-judged', title: setInfo ? `Seen with the sensor set ${setInfo.name}: ${contentOf(setInfo)}.` : `The stored visibility was judged for ${cams.join(', ')} only, whichever camera is on the stage.` }, ofs) : null);
  }

  /** @param {string} color @param {boolean} dashed */
  function swatch(color, dashed) {
    return h('span', { class: `ss-swatch${dashed ? ' dashed' : ''}`, style: `--c:${color}`, 'aria-hidden': 'true' });
  }

  // ------------------------------------------------------------------ rendering
  function renderAll() {
    renderBar();
    const on = active();
    tableButton.classList.toggle('active', !!st.table);
    tableButton.setAttribute('aria-pressed', String(!!st.table));
    cardHost.hidden = !on;
    tableHost.hidden = !(on && st.table);
    if (on) card.render(selectedGt(), selectedRow());
    if (on && st.table) table.render();
  }

  /** The points were counted again: the claim check of the card follows. */
  function countsChanged() { if (active()) card.renderClaims(); }

  /** @param {KeyboardEvent} e */
  const onKey = (e) => {
    if (!active() || e.ctrlKey || e.metaKey || e.altKey || isTypingTarget(e.target) || e.defaultPrevented) return;
    if (e.key === 'o') toggleTable();
    else if (e.key === 'v') { const l = modes.filter((m) => m.cats); if (!l.length) return; setMode(l[(l.findIndex((m) => m.id === st.mode) + 1) % l.length].id); }
    else if (e.key === ',' || e.key === '.') stepObject(e.key === '.' ? 1 : -1);
    else if (e.key === 'i') { const r = selectedRow(); if (r && r.hidden_by_object_key) selectKey(r.hidden_by_object_key); else return; }
    else return;
    e.preventDefault();
  };
  window.addEventListener('keydown', onKey);

  /** Next / previous object of the frame by distance (only those the filters show). @param {number} d */
  function stepObject(d) {
    if (!cur) return;
    const flt = activeFilters(st.filters, modes);
    const c = cur;
    const list = c.rows.filter((r) => c.gtOf.has(r.object_key) && flt.every((f) => passes(r, f))).sort((a, b) => (a.distance_m ?? 1e9) - (b.distance_m ?? 1e9));
    if (!list.length) return;
    const row = selectedRow();
    const i = row ? list.findIndex((r) => r.object_key === row.object_key) : -1;
    selectKey(list[(i < 0 ? (d > 0 ? 0 : list.length - 1) : i + d + list.length) % list.length].object_key);
  }

  const started = start();
  return {
    bar, chip, tableButton, setupHost, cardHost, tableHost,
    /** The button back to the metrics view when the player was opened from there, else null; the bar of the models shows it too (it hides this one). */
    back: () => (fromMetrics ? backButton() : null),
    active, onFrame,
    /** The switch of our path and the lanes, for the bar of the models (it hides this one): null when this recording has no path. */
    road: () => (active() && link.ego && link.lane && link.lane.width_m > 0 ? { on: !!st.path, toggle: () => { st.path = !st.path; renderBar(); env.redraw(); } } : null),
    /** The switch "point counts" and the stored counts of one object of the frame on screen ('' = not known). */
    counts: () => ({ on: !!st.counts, toggle: () => { st.counts = !st.counts; renderBar(); env.redraw(); } }),
    /** @param {string} key object key */
    pointsOf: (key) => { const id = cur ? cur.gtOf.get(key) : undefined; return cur && id !== undefined ? countWords(cur.rowOf.get(id) || null) : ''; },
    /** Whether the player shows the arrangement of the sensor state: 'on', 'opening' while the facts are on their way, '' = the plain player. */
    stage: () => /** @type {'on' | 'opening' | ''} */ (active() ? 'on' : opening() ? 'opening' : ''),
    /** Which recording and stored frame is on screen, for the result layers (null while it is not known). */
    place: () => (ready() && cur ? { recording: link.recording_key, at: cur.at, frameKey: (link.frames.find((/** @type {any} */ f) => f.index === cur?.bundle.index) || {}).frame_key || null, keyOf: (/** @type {number} */ id) => cur?.rowOf.get(id)?.object_key ?? null } : null),
    /** Go to a stored frame by its key and select an object there. @param {string} frameKey @param {string} [objectKey] */
    seekFrame(frameKey, objectKey) { const f = link && link.frames.find((/** @type {any} */ x) => x.frame_key === frameKey); if (f) seekStored(f.frame_index, objectKey); return f ? f.index : null; },
    /** Select an object of the frame on screen by its stored key. */
    selectObject: selectKey,
    /** `locate`, once the store is known. @param {any} row */
    async locate(row) {
      await started;
      if (!cols) return { at: null, why: note || 'The stored facts cannot be read.' };
      const to = await locate(row), b = env.bundle();
      if (to.at && b && settled && !ready() && key === `${to.at.run}|${to.at.seq}`) { key = ''; onFrame(b); }      // its facts failed before: a second try reads them again
      return to;
    },
    readAhead,
    /** Every stored label of the sequence on screen and our position per frame, null without facts. */
    stored: () => (ready() ? { rows: facts.rows, ego: link.ego || [] } : null),
    /** Are the stored rows of this frame paired with its boxes? 'none': the sequence has none. @param {{run: string, seq: string, index: number}} at */
    placed: (at) => (key !== `${at.run}|${at.seq}` || !settled ? 'waiting' : !ready() ? 'none' : cur && cur.bundle.index === at.index ? 'yes' : 'waiting'),
    /** The box of a stored object in the frame on screen: null = it has none; `shown`: the filters of the workbench let it through. @param {string} key */
    boxOf(key) {
      const id = cur ? cur.gtOf.get(key) : undefined, g = cur && id !== undefined ? (cur.bundle.frame.gt || []).find((/** @type {any} */ x) => x.id === id) : null;
      return g ? { box: g, shown: visibleObjects(cur?.bundle, ctx.store.getState()).gts.includes(g) } : null;
    },
    showEveryBox: resetWorkbenchFilters, showModelBoxes,
    settings: () => toggleSetup(true),
    /** Show the stored facts (never hides them). */
    open() { if (st.open) return; st.open = true; env.relayout(); renderAll(); env.repoint(); },
    /** Why the sequence on screen has no stored facts, '' while it has or while that is not known. */
    missing: () => (settled && !ready() ? note || 'No stored facts for this sequence.' : ''),
    /** Open the first frame of a stored recording. @param {string} recording */
    openRecording: (recording) => openElsewhere({ recording_key: recording }),
    /** The layer decides how the views move on a selection: while it is active, and while it is not yet known whether it will be. */
    ownsViews: () => active() || (st.open && !settled), scene, pointColors, insideLayers, countsChanged, resolvePick, stageCamera,
    /** The camera of the stage was chosen in the player. @param {string} id */
    setCamera(id) { st.camera = id; },
    camera: () => st.camera,
    judged,
    tableOpen: () => active() && st.table,
    sync: renderAll,
    /** The filters of the workbench changed: the note about hidden boxes follows. */
    refreshBar: renderBar,
    destroy() {
      life.abort();
      window.removeEventListener('keydown', onKey);
      card.destroy();
      table.destroy();
    },
  };
}
