// @ts-check
/**
 * Result layers of the Sensor Player: the boxes of several models on the recording on screen, merged (docs/architecture/RESULT_LAYERS.md).
 * Hooks called from player.js, like sensor_state_layer.js, which it needs (recording, frame keys, the stage arrangement).
 *
 *  - data: GET layers when the recording changes, GET recording once per recording and match distance; playing needs no request per frame
 *  - statuses, counts, disagreements: result_layers_logic.js. Drawing: result_layers_draw.js. List, table and card: result_layers_panel.js
 *  - this file keeps the state (which models, their limits, difference mode, selection) and connects the parts
 *
 * Off (the button "Models" in the toolbar) only the list of the models is asked for, nothing is drawn and the player is as before.
 */
import { h, isAbortError, rafCoalesce } from '../../core/util.js';
import { keepDrawn } from '../../core/redraw.js';
import { palette, withAlpha } from '../../core/colors.js';
import { settings } from '../../core/settings.js';
import { isTypingTarget } from '../../core/keyboard.js';
import { SensorStateApi } from './sensor_state_api.js';
import { TAB_IDS } from '../registry.js';
import { isFc1View } from '../../components/cameraDock_logic.js';
import { errorText, rankCameras } from './sensor_state_logic.js';
import { LABEL, Latest, bitsOf, chooseLayers, clusterFacts, defaultLimits, disagreements, evaluate, frameSummary, keepEvent, makeLayerSet, maskOf, nameLayers, notJudgedWords, onlyWhy, pairFacts, popcount, rangeOutline, rangeWords, replaceBoxes, stepDisagreement, whyCounts } from './result_layers_logic.js';
import { DASHES, SLOT_COLORS, bevOutline, boxOutline, buildScene, drawMarks, gtInk } from './result_layers_draw.js';
import { createFound, eventOf, objectsOf, onlyOf, pickObjects, shortNames, analysedOf, totalOf, wantWords } from './result_layers_filter.js';
import { createSubclassFix, isSubclass } from './subclass_fix.js';
import { CLUSTER_WORDS, LayersPanel } from './result_layers_panel.js';
import { patchRegion } from './sensor_state_patch.js';
import { attachStripEvents, drawStrip, stripInfo } from './result_layers_strip.js';
import { injectResultLayersStyles } from './result_layers_style.js';

const MAX_LAYERS = 8, FIRST = 4;        // models loaded at once; shown when the button is used for the first time

/** The client of the routes, with the errors of the backend in plain words. */
class LayersApi extends SensorStateApi {
  /** @param {string} path @param {any} [params] */
  url(path, params) { return super.url(path, params).replace('/api/x/sensor_state', '/api/x/result_layers'); }
}

/**
 * @param {{ctx: import('../registry.js').AppContext, ts: any, ss: any, bev: any, bundle: () => any, redraw: () => void, repoint: () => void}} env
 */
export function createResultLayers({ ctx, ts, ss, bev, bundle, redraw, repoint }) {
  injectResultLayersStyles();
  /** kept while the page lives; results by their run family, which stays when a run grows or the recording changes (the model key is only for the look)
   * @type {{on: boolean, shown: Record<string, boolean>, limits: Record<string, number>, diff: boolean, solo: string, distance: number, scope: 'common' | 'own', gt?: boolean, pred?: boolean, why?: import('./result_layers_logic.js').Why | '', want?: Record<string, 'has' | 'not'>, wantGt?: 'has' | 'not', group?: import('./result_layers_filter.js').Group}}  gt, pred: false = not drawn; want (by family), wantGt, group: only these objects (result_layers_filter.js) */
  const st = (ts.resultLayers = ts.resultLayers ?? { on: false, shown: {}, limits: {}, diff: false, solo: '', distance: 2, scope: 'common' });
  const api = new LayersApi(ctx.client.base || '');
  const life = new AbortController();
  /** @type {any[]} every model result of this recording, as the route gives them, oldest first */
  let all = [];
  /** @type {any[]} those that are loaded and listed (at most 8), with the name and line to show */
  let infos = [];
  let stale = true;                       // the list has to be asked for again
  let absent = 0;                         // chosen models that are not here
  const latest = new Latest();
  /** @type {any} answer of the recording route */
  let rec = null;
  /** @type {import('./result_layers_logic.js').LayerSet | null} */
  let set = null;
  /** @type {import('./result_layers_logic.js').Evaluation | null} */
  let ev = null;
  /** @type {import('./result_layers_logic.js').Disagreements | null} */
  let dis = null;                                                // the differences of the chosen kind (st.why)
  /** @type {import('./result_layers_logic.js').Disagreements | null} */
  let everything = null;
  /** who has which object, under the limits and for the models of `of` @type {{of: number, ev: any, objects: import('./result_layers_filter.js').Objects, by: string, picked: import('./result_layers_filter.js').Picked | null} | null} */
  let found = null;
  /** @type {any} */
  let strip = null;
  let key = '', state = 'idle', message = '';
  /** @type {Map<string, number>} */ let frameAt = new Map();
  /** @type {Map<string, number>} */ let labelAt = new Map();
  /** a chosen box without a label @type {{frame: number, cluster: number} | null} */
  let cluster = null;
  /** the models chosen for a recording that is not on screen yet @type {string[] | null} */
  let wanted = null;
  /** models chosen on another page (the card "Results store") for a recording that this player opens now @type {{recording: string, ids: string[]} | null} */
  let handed = ts.resultLayersOpen || null;
  ts.resultLayersOpen = null;
  /** the event the step keys stand on */
  let event = -1;
  let looks = 0;                          // counts the changes of names, colours and lines
  /** @type {ReturnType<typeof buildScene> | null} */
  let drawn = null;

  const famOf = (/** @type {any} */ i) => i.family || i.id;
  const theme = () => /** @type {'dark' | 'light'} */ (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
  const color = (/** @type {number} */ i) => SLOT_COLORS[theme()][(set ? set.layers[i].info.slot : 0) || 0];
  const lineOf = (/** @type {number} */ i) => /** @type {any} */ (set ? set.layers[i].info : {}).draw || 'solid';
  const active = () => st.on && ss.active();
  const ready = () => active() && !!(set && ev && set.layers.length);
  /** The stored index of the frame on screen, null without one. */
  const frameNow = () => { const p = ss.place(); return p && p.at >= 0 ? p.at : null; };
  const at = () => { const p = ss.place(); return p && p.frameKey !== null ? frameAt.get(p.frameKey) ?? -1 : -1; };
  const mask = () => (set ? maskOf(set.layers.filter((l) => st.shown[famOf(l.info)]).map((l) => l.index)) : 0);
  const solo = () => (set ? set.layers.findIndex((l) => famOf(l.info) === st.solo) : -1);
  /** The wishes that count now: those of the shown models; the label has none in a recording without labels. @returns {import('./result_layers_filter.js').Want} */
  const wishes = () => ({ gt: set && !set.labelFree ? st.wantGt : undefined, layers: set ? bitsOf(mask()).map((i) => (st.want || {})[famOf(/** @type {any} */ (set).layers[i].info)]) : [] });
  const group = () => (set && !set.labelFree && st.group) || '';
  const filtering = () => { const w = wishes(); return !!(w.gt || group() || w.layers.some(Boolean)); };
  const clearFilter = () => { st.want = {}; st.wantGt = undefined; st.group = ''; };
  /** A filter takes the place of the differences and of Solo; wishes and groups replace each other. @param {() => void} set2 */
  const filterBy = (set2) => { set2(); st.diff = false; st.solo = ''; st.why = ''; changed(); };
  /** @param {string | null} k family, null = the label @param {'has' | 'not'} w the same again takes it back */
  const wish = (k, w) => filterBy(() => { st.group = ''; if (k === null) st.wantGt = st.wantGt === w ? undefined : w; else { const all2 = { ...st.want }; if (all2[k] === w) delete all2[k]; else all2[k] = w; st.want = all2; } });
  const mode = () => (solo() >= 0 ? 'solo' : st.diff ? 'diff' : 'normal');

  // ------------------------------------------------------------------ elements
  const chip = h('button', { class: 'chip rl-chip', type: 'button', hidden: true, title: 'Boxes of the models that were computed for this recording, merged', onclick: () => toggle() }, 'Models');
  const bar = h('div', { class: 'rl-bar', role: 'group', 'aria-label': 'Models', hidden: true });
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'rl-strip', role: 'img', 'aria-label': 'Found, missed and false boxes of every model per frame, and where the models differ. Click to go there.' }));
  const info = h('div', { class: 'rl-strip-info' });
  const stripHost = h('div', { class: 'rl-strip-host', hidden: true }, canvas, info);
  let hover = -1;
  let calm = false;                       // whether the points on screen were drawn quieter for the models

  const panel = new LayersPanel({
    st, color, line: lineOf, base: ctx.client.base || '',
    env: () => ({ infos, all, absent, set, ev, mask: mask(), frame: at(), solo: solo(), state, message, sel: selection(), rec, labelBox }),
    show: (k, on) => { st.shown[k] = on; if (!on && st.solo === k) st.solo = ''; changed(); },
    solo: (k) => { st.solo = st.solo === k ? '' : k; if (st.solo) clearFilter(); changed(); },
    limit: (k, v) => { st.limits[k] = v; judge(); },
    look: (models) => keepLook(models),
    gtShown: () => st.gt !== false,
    showGt: (on) => { st.gt = on; changed(); },
    gtLook: (name) => settings.put({ 'appearance.gt_color': name }).then(changed, (/** @type {any} */ err) => ctx.bus.emit('toast', { kind: 'error', message: errorText(err) })),
    scope: (v) => { st.scope = v; panel.renderTable(); },
    recording: () => key,
    analysed: () => (TAB_IDS.includes('cohorts') && !settings.get('ui.single_tab', '') && set && !set.labelFree ? analysedOf(bitsOf(mask()).length, wishes().layers).map((n) => bitsOf(mask())[n]) : []),
    analyse: async () => {
      const [a, b, ...more] = panel.o.analysed().map((i) => /** @type {any} */ (set).layers[i].id);
      if (a) (await import('../scorecard_go.js')).openCohorts(ctx, { a, b: b || null, more, mode: more.length ? 'query' : 'weak', weakTab: b && !more.length ? 'changed' : '', distance: st.distance });
    },
    compare: (k, ids) => { wanted = ids; stale = true; if (k === key) load(true); else ss.openRecording(k); },
    reload: () => { stale = true; load(true); },
    jump: (l) => { if (set) goToLabel(l); },
    together: () => ctx.tabState('scorecard').nights || [],
    addRuns: async (o) => { (await import('./compare_nights.js')).addRunsToPlayer(ctx, key, { frame: frameNow(), ...o }); },
  });

  const list = createFound({ clear: () => { clearFilter(); changed(); }, group: (g) => filterBy(() => { const on = st.group === g; clearFilter(); st.group = on ? '' : g; }),
    go: (n) => { const f = tally(); if (f && f.picked) goTo(eventOf(f.picked, f.picked.objects[n], at())); } });
  panel.root.insertBefore(list.el, panel.card);
  const fix = createSubclassFix({ api: new SensorStateApi(ctx.client.base || ''), signal: life.signal, done: () => { stale = true; load(true); } });
  panel.note.after(fix.el);

  // ------------------------------------------------------------------ loading
  function toggle() {
    st.on = !active();                                      // what the button shows: the models need the stage of the sensor state
    if (st.on) { ss.open(); load(state === 'error'); } else cluster = null;
    renderAll();
    redraw();
  }

  /** Load what the recording on screen needs. @param {boolean} [again] also when nothing changed */
  async function load(again = false) {
    const p = ss.place();
    if (!p) return;
    if (p.recording !== key) { key = p.recording; all = []; infos = []; stale = true; clearData(); } else if (!again && !(st.on && state === 'idle')) return;
    if (handed && handed.recording === key) { wanted = handed.ids; handed = null; stale = true; st.on = true; ss.open(); }
    const k = key, newest = latest.start(), distance = st.distance;
    try {
      if (st.on) { if (rec && rec.distance !== distance) clearData(); if (!set) state = 'loading'; renderAll(); redraw(); }
      if (stale) {
        const known = all.length > 0;
        const got = await api.get('layers', { recording_key: k }, life.signal);
        if (!newest()) return;
        stale = false;
        all = got.layers;
        chip.hidden = false;
        panel.watch();
        for (const i of all) st.shown[famOf(i)] ??= known;                         // just added: show it
        if (!all.some((i) => st.shown[famOf(i)])) all.slice(-FIRST).forEach((i) => { st.shown[famOf(i)] = true; });
      }
      if (wanted) { for (const i of all) st.shown[famOf(i)] = wanted.includes(i.id); st.solo = ''; }
      const pick = chooseLayers(all, { wanted, shown: st.shown, max: MAX_LAYERS });
      absent = pick.missing;
      wanted = null;
      infos = pick.list;
      for (const i of all) if (!infos.includes(i)) st.shown[famOf(i)] = false;
      if (!infos.some((i) => famOf(i) === st.solo)) st.solo = '';
      nameAll();
      chip.textContent = all.length ? `Models (${all.length})` : 'Models';
      if (!st.on) return;
      saveLooks();
      const usable = infos.filter((i) => i.distances.includes(distance));
      if (!usable.length) { clearData(); state = 'empty'; message = infos.length ? `No model was matched with ${distance} m. Choose another distance above the views.` : ''; renderAll(); redraw(); return; }
      renderAll();
      const got = await api.get('recording', { recording_key: k, layers: usable.map((i) => i.id).join(','), distance }, life.signal);
      if (!newest() || got.distance !== st.distance) return;
      cluster = null;
      rec = got;
      set = makeLayerSet(got, usable.map((i) => ({ ...i, name: i.title })));
      ev = null;
      frameAt = new Map(got.frames.map((/** @type {any} */ f, /** @type {number} */ i) => [f.frame_key, i]));
      labelAt = new Map(got.labels.object_key.map((/** @type {string} */ o, /** @type {number} */ i) => [o, i]));
      state = 'ready';
      fix.show(set.layers.filter((l) => l.box.cls.some(isSubclass)).map((l) => ({ id: l.id, name: l.name })));
      message = got.truncated ? 'This recording has more boxes than the player can load: its later frames show no model.' : '';
      changed();
    } catch (err) {
      if (isAbortError(err) || !newest()) return;
      if (/** @type {any} */ (err).status === 404 && !all.length) { chip.hidden = true; return; }        // the plugin is off: the player looks as without it
      clearData();
      state = 'error';
      message = errorText(err);
      renderAll();
      redraw();
    }
  }

  function clearData() {
    rec = null; set = null; ev = null; dis = null; everything = null; found = null; strip = null; cluster = null; drawn = null; event = -1; state = 'idle'; message = ''; fix.show([]);
  }

  /** The look of the models that was only proposed is kept from the first time they are shown. */
  function saveLooks() {                  // no field is sent: the server keeps what it proposed, or what another page stored since
    const fresh = infos.filter((i) => !i.saved);
    if (fresh.length) api.post('display', { models: Object.fromEntries(fresh.map((i) => [i.model_key, {}])) }, life.signal).then(() => fresh.forEach((i) => { i.saved = true; })).catch(() => {});
  }

  /** Names and lines as shown: two results of one model must be told apart. */
  function nameAll() {
    nameLayers(infos).forEach((n, k) => { infos[k].title = n.name; infos[k].draw = n.line; });
    for (const l of set ? set.layers : []) { const i = infos.find((x) => x.id === l.id); if (i) { l.name = i.title; Object.assign(l.info, i, { name: i.title }); } }
    looks++;
  }

  /** @param {Record<string, any>} models only the fields that were changed: the server fills the rest, so that an old page overwrites nothing */
  async function keepLook(models) {
    try {
      const got = await api.post('display', { models }, life.signal);
      for (const i of all) if (got.models[i.model_key]) { Object.assign(i, got.models[i.model_key], { saved: true }); }
      nameAll();
      changed();
    } catch (err) { if (!isAbortError(err)) ctx.bus.emit('toast', { kind: 'error', message: errorText(err) }); }
  }

  // ------------------------------------------------------------------ what follows from the state
  /** Statuses under the limits; the lists that need every frame follow on the next animation frame (the slider stays smooth). */
  function judge() {
    if (!set) return;
    const first = defaultLimits(set);
    ev = evaluate(set, set.layers.map((l, i) => st.limits[famOf(l.info)] ?? first[i]), ev);
    tellFinder();
    redraw();
    recount();
  }
  /** The first ticked model with its limits, for "Find" of the top bar (seq_finder.js). A limit nobody moved is left out: the one of the model counts. */
  function tellFinder() {
    const l = set && set.layers.find((x) => st.shown[famOf(x.info)]), v = l && st.limits[famOf(l.info)];
    st.judged = l ? { family: famOf(l.info), name: l.name, distance: st.distance, score: typeof v === 'number' ? v : null } : null;
  }
  /** Who has which object under the limits of now, counted once per limit and choice of models. */
  function tally() {
    if (!set || !ev) return null;
    const of = mask(), want = wishes(), by = JSON.stringify([want.gt || '', want.layers.map((w) => w || ''), group()]);
    if (found && found.ev === ev && found.of === of && found.by === by) return found;
    const objects = found && found.ev === ev && found.of === of ? found.objects : objectsOf(set, ev, of);
    return (found = { of, ev, objects, by, picked: filtering() ? pickObjects(objects, want, group()) : null });
  }
  const renderFound = () => { const f = tally(); list.render({ free: !!set && set.labelFree, objects: f && f.objects, group: group(), picked: f && f.picked, event }); };
  /** What the steps go through: the differences under the limits of now, or the ticked objects. */
  function compare() {
    const f = tally();
    everything = disagreements(/** @type {any} */ (set), /** @type {any} */ (ev), mask());
    if (f && f.picked) return (dis = f.picked);
    if (st.why && !everything.events.some((e) => e.why === st.why)) st.why = '';       // none of this kind here: the choice would hide everything
    return (dis = onlyWhy(everything, st.why || ''));
  }
  const recount = rafCoalesce(() => {
    if (!set || !ev || life.signal.aborted) return;
    const before = dis;
    dis = compare();
    event = keepEvent(before, event, dis);                        // the limit moved: the same difference, or none
    const sum = frameSummary(set, ev, mask(), dis);
    const layers = set.layers, names = shortNames(sum.rows.map((r) => layers[r.layer].name), 24);
    strip = { nFrames: set.nFrames, disagree: sum.disagree, ...(filtering() ? { disagreeLabel: 'match' } : {}), rows: sum.rows.map((r, n) => ({ ...r, name: names[n], no: String(infos.findIndex((i) => i.id === layers[r.layer].id) + 1), color: color(r.layer), line: lineOf(r.layer) })) };
    renderBar();
    renderStrip();
    renderFound();
    panel.renderTable();
    panel.renderCard();
  });

  function changed() {
    event = -1;
    dis = null;
    judge();
    renderAll();
    redraw();
  }

  /** Selected object: a label (the selection of the workbench) or a chosen cluster of boxes. @returns {import('./result_layers_draw.js').Selection | null} */
  function selection() {
    const f = at();
    if (!set || f < 0) return null;
    const p = ss.place(), id = ctx.store.getState().selectedGt;
    const k = p && id !== null ? p.keyOf(id) : null, l = k ? labelAt.get(k) : undefined;
    if (l !== undefined) { cluster = null; return set.labels.frame[l] === f ? { kind: 'label', ref: l } : null; }
    return cluster && cluster.frame === f ? { kind: 'cluster', ref: cluster.cluster } : null;
  }

  /** @param {number} l */
  function labelBox(l) {
    const b = rec.labels;
    return { center: [b.x[l], b.y[l], b.z[l]], size: [b.l[l], b.w[l], b.h[l]], yaw: b.yaw[l] };
  }

  // ------------------------------------------------------------------ hooks of the views
  /** The boxes of the models in the place of the stored facts. @param {any} base what the sensor state draws @returns {any} */
  function scene(base) {
    drawn = null;
    if (!base || !ready() || !set || !ev) return base;
    const f = at();
    if (f < 0) return base;                                       // a frame the store does not have: nothing is known here, the labels stay as they were
    const f2 = tally();
    drawn = buildScene({ set, only: f2 && f2.picked && mode() === 'normal' ? onlyOf(f2.picked, f) : null, ev, mask: mask(), frame: f, mode: mode(), solo: solo(), sel: selection(), labelBox, color, theme: theme(), why: st.why || '', gt: st.gt !== false || set.labelFree, pred: st.pred !== false, outside: st.outside !== false,
      counts: (l) => (ss.counts().on ? ss.pointsOf(/** @type {any} */ (set).labels.objectKey[l]) : ''),
      dash: (i) => DASHES[lineOf(i)] });
    renderFrame();
    const out = replaceBoxes(base, drawn), rings = st.range === false ? [] : ranges();
    return { ...out, bev: [...rings.map((r) => ({ kind: 'line', points: r.points, stroke: withAlpha(r.color, 0.75), width: 1.5, dash: r.dash })), ...out.bev],
      lines: [...rings.map((r) => ({ points: r.points.map(([x, y]) => [x, y, 0.03]), color: withAlpha(r.color, 0.75), width: 1.5, dash: r.dash })), ...out.lines] };
  }

  /** The area each shown model is judged in, in its colour. */
  function ranges() {
    return !set ? [] : bitsOf(solo() >= 0 ? 1 << solo() : mask()).flatMap((i, n) => {
      const points = rangeOutline(/** @type {any} */ (set).layers[i].info.judged, 0.6 * n);
      return points ? [{ points, color: color(i), dash: DASHES[lineOf(i)] || [10, 6] }] : [];
    });
  }

  /** The points step back behind the boxes: half way to the background. @param {Uint32Array | null} colors packed RGBA of the quiet points */
  function pointColors(colors) {
    if (!colors || !active()) return colors;
    const to = theme() === 'light' ? 251 : 14, out = new Uint32Array(colors.length), keep = theme() === 'light' ? 0.6 : 0.52;
    const f = new Uint8Array(256).map((_, v) => Math.round(to + (v - to) * keep));
    for (let i = 0; i < out.length; i++) { const v = colors[i]; out[i] = ((v & 0xff000000) | (f[(v >>> 16) & 255] << 16) | (f[(v >>> 8) & 255] << 8) | f[v & 255]) >>> 0; }
    return out;
  }

  /** @param {CanvasRenderingContext2D} c @param {any} bv */
  function drawBev(c, bv) { if (drawn) drawMarks(c, drawn.marks, bevOutline(bv), bv.width, bv.height, { bg: palette().bg, theme: theme() }); }
  /** @param {CanvasRenderingContext2D} c @param {any} view @param {(p: number[]) => [number, number] | null} project */
  function drawView(c, view, project) {
    if (!drawn) return;
    const k = Math.min(1, Math.max(0.6, view.width / 320));               // a small picture gets small marks: they would cover the objects
    c.scale(k, k);
    drawMarks(c, drawn.marks, boxOutline((p) => { const q = project(p); return q && [q[0] / k, q[1] / k]; }), view.width / k, view.height / k, { bg: palette().bg, theme: theme() });
    c.scale(1 / k, 1 / k);
  }

  /** A click in a view. @param {any} p @returns {boolean} whether it was one of these boxes */
  function pick(p) {
    if (!p) { cluster = null; event = -1; return false; }
    if (p.type !== 'layer' || !set) return false;
    event = -1;
    if (p.label !== undefined) { cluster = null; ss.selectObject(set.labels.objectKey[p.label]); } else choose(at(), p.cluster);
    return true;
  }

  /** Is this box the selected one? @param {any} p */
  function holds(p) {
    const s = selection();
    return !!s && (p.label !== undefined ? s.kind === 'label' && s.ref === p.label : s.kind === 'cluster' && s.ref === p.cluster);
  }

  /** Go to the frame of a label and select its object there. @param {number} l */
  function goToLabel(l) {
    const s = /** @type {import('./result_layers_logic.js').LayerSet} */ (set);
    cluster = null;
    if (s.labels.frame[l] !== at()) ctx.store.set({ selectedGt: null, selectedTrack: null });
    ss.seekFrame(s.frames[s.labels.frame[l]].frame_key, s.labels.objectKey[l]);
  }

  /** @param {number} frame @param {number} c */
  function choose(frame, c) {
    cluster = { frame, cluster: c };
    ctx.store.set({ selectedGt: null, selectedDet: null, selectedQuery: null, selectedTrack: null });
    redraw();
    panel.renderCard();
  }

  /** @param {any} p */
  function tooltip(p) {
    if (!set || !ev) return null;
    const layers = bitsOf(mask()).map((i) => /** @type {any} */ (set).layers[i]);
    if (p.label === undefined) {
      const c = clusterFacts(set, ev, at(), p.cluster, bitsOf(mask())), free = set.labelFree;
      return [free ? 'Box without a label' : c.falses ? 'False box' : c.cls, ...c.rows.filter((r) => r.score !== null).map((r) => `${set?.layers[r.layer].name}: ${CLUSTER_WORDS[free && r.state === 'false' ? 'box' : r.state]} ${Number(r.score).toFixed(2)}`)].join('\n');
    }
    const e = ev;
    return [[set.labels.cls[p.label], ss.pointsOf(set.labels.objectKey[p.label])].filter(Boolean).join(' · '), ...layers.map((l) => {
      const s = e.layers[l.index].label[p.label], b = l.pairBox[p.label];
      return `${l.name}: ${e.layers[l.index].other[p.label] >= 0 ? `wrong class, ${l.box.cls[e.layers[l.index].other[p.label]]} ${l.box.score[e.layers[l.index].other[p.label]].toFixed(2)}` : s === LABEL.HIT ? `found ${l.box.score[b].toFixed(2)}` : s === LABEL.MISS_LOW ? `score too low ${l.box.score[b].toFixed(2)}` : s === LABEL.MISS_NONE ? 'not detected' : s === LABEL.UNSUPPORTED ? notJudgedWords(l, p.label, set ? set.labels.cls[p.label] : '') : 'not judged'}`;
    })].join('\n');
  }

  /** The camera that sees a chosen box without a label best, null = the sensor state decides. @param {any[]} cams @returns {string | null} */
  function stageCamera(cams) {
    const s = drawn && ready() ? selection() : null;
    if (!s || s.kind !== 'cluster' || !drawn || ss.camera() !== 'auto') return null;
    const m = drawn.bev.find((b) => b.pick && b.pick.cluster === s.ref);
    const best = m && rankCameras(/** @type {any} */ (m), cams.filter((c) => !isFc1View(c.id)))[0];
    return best && best.sees ? best.id : null;
  }

  // ------------------------------------------------------------------ steps through the disagreements
  /** @param {1 | -1} dir */
  function step(dir) {
    if (set && ev && !dis) compare();                              // something was switched a moment ago and is not counted yet
    const ticked = filtering(), one = ticked ? 'match' : 'difference';
    if (ticked && dis && !dis.events.length) { ctx.bus.emit('toast', { kind: 'info', message: 'No object of this recording fits the filter.' }); return; }
    if (!set || !dis || !dis.events.length) { ctx.bus.emit('toast', { kind: 'info', message: popcount(mask()) === 1 ? 'The model agrees with the labels everywhere in this recording.' : 'The shown models agree everywhere in this recording.' }); return; }
    const f = at(), here = event >= 0 && dis.events[event]?.frame === f;
    const next = here ? stepDisagreement(dis, f, dir, event) : stepDisagreement(dis, dir > 0 ? f - 1 : f + 1, dir);
    if (next < 0) { ctx.bus.emit('toast', { kind: 'info', message: dir > 0 ? `This was the last ${one} of the recording.` : `This was the first ${one} of the recording.` }); return; }
    goTo(next);
  }

  /** Show one event of the list: its frame, and the object selected. @param {number} n */
  function goTo(n) {
    if (set && ev && !dis) compare();                              // clicked before the next frame counted them
    if (!set || !dis || !dis.events[n]) return;
    event = n;
    const e = dis.events[n];
    if (e.kind === 'label') goToLabel(e.ref); else {
      choose(e.frame, e.ref);
      ss.seekFrame(set.frames[e.frame].frame_key);
      const m = pairFacts(set, /** @type {any} */ (ev), e.frame, { cluster: e.ref }).members[0], v = bev.bounds();
      if (m && !(m.x > v.xmin && m.x < v.xmax && m.y > v.ymin && m.y < v.ymax)) bev.centerOn(m.x, m.y);
    }
    renderBar();
    renderFound();
  }

  /** @param {KeyboardEvent} e */
  const onKey = (e) => {
    if (e.key === 'Escape' && cluster && ready() && !isTypingTarget(e.target)) { cluster = null; event = -1; redraw(); renderBar(); return; }       // the workbench clears its own selection
    if (!ready() || e.ctrlKey || e.metaKey || isTypingTarget(e.target) || e.defaultPrevented) return;
    const digit = e.altKey && /^Digit([1-8])$/.exec(e.code);
    if (digit) { const i = infos[Number(digit[1]) - 1]; if (!i) return; st.shown[famOf(i)] = !st.shown[famOf(i)]; changed(); } else if (e.altKey) return;
    else if (e.key === 'd') { st.diff = !st.diff; clearFilter(); st.solo = ''; changed(); } else if (e.key === 'n' || e.key === 'N') step(e.shiftKey ? -1 : 1);
    else return;
    e.preventDefault();
  };
  window.addEventListener('keydown', onKey);

  // ------------------------------------------------------------------ rendering
  /** Filtered and nothing in this frame: the views are empty then, and this says why and leads to the next match. */
  const emptyHere = () => h('button', { class: 'rl-empty', type: 'button', hidden: !nothingHere(), title: 'No object of this frame fits the filter. Click to go to the next one that does (key n)', onclick: () => step(dis && dis.events.length && dis.events[dis.events.length - 1].frame < at() ? -1 : 1) }, 'none in this frame, go to one');
  function nothingHere() { const f = at(); return filtering() && mode() === 'normal' && f >= 0 && !!dis && dis.events.length > 0 && !dis.perFrame[f]; }
  function tellEmpty() { const b = /** @type {HTMLElement | null} */ (bar.querySelector('.rl-empty')); if (b) b.hidden = !nothingHere(); }
  /** The bar over the views. Its elements stay (an open menu, the focus, a click on its way); only what differs is written. */
  function renderBar() {
    const have = [...new Set(infos.flatMap((i) => i.distances))].sort((a, b) => a - b);
    bar.hidden = !(active() && (set || have.length));
    if (bar.hidden) return;
    const free = !!set && set.labelFree, n = dis ? dis.events.length : 0, m = mode();
    const item = (/** @type {string} */ cls, /** @type {string} */ text) => h('span', { class: 'rl-key' }, h('i', { class: `rl-pip ${cls}`, 'aria-hidden': 'true' }), text);
    const known = have.includes(st.distance);
    const within = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Match distance', onchange: () => { st.distance = Number(within.value); load(true); } },
      known ? null : h('option', { value: String(st.distance), disabled: true }, `${st.distance} m (not matched)`), have.map((d) => h('option', { value: String(d) }, `${d} m`))));
    within.value = String(st.distance);
    const ticked = m === 'normal' && filtering(), noun = ticked ? (n === 1 ? 'match' : 'matches') : 'difference';
    const count = !set ? '' : n ? `${event >= 0 ? `${event + 1} of ` : ''}${n} ${ticked || n === 1 ? noun : 'differences'}` : ticked ? dis ? 'no match here' : '…' : 'no difference';
    const have2 = whyCounts(everything), KINDS = /** @type {[import('./result_layers_logic.js').Why, string][]} */ ([['missed', 'not detected'], ['class', 'wrong class'], ['false', 'false box']]);
    // a box for GT and each shown model: ticked = has the object, "not" = does not have it, neither = does not matter. From 4 models on only their numbers
    const ids = set && ev ? bitsOf(mask()) : [], fams = ids.map((i) => famOf(/** @type {any} */ (set).layers[i].info)), want = wishes(), many = ids.length > 3;
    const full = ids.map((i) => /** @type {any} */ (set).layers[i].name), short = shortNames(full, 20), nums = fams.map((k) => String(infos.findIndex((i) => famOf(i) === k) + 1));
    const who = (/** @type {string | null} */ k, /** @type {import('./result_layers_filter.js').Wish} */ w, /** @type {string} */ num, /** @type {string} */ text, /** @type {string} */ name, /** @type {string} */ c) => h('span', { class: `rl-who ${w || ''}`, style: `--rl:${c}` },
      h('button', { class: 'rl-who-has', type: 'button', 'aria-pressed': String(w === 'has'), 'aria-label': `Has the object: ${name}`, title: `${name}\nTick: only objects it has. Click again: it does not matter`, onclick: () => wish(k, 'has') }, h('i', { class: 'rl-tick', 'aria-hidden': 'true' }), num ? h('b', null, num) : null, text ? h('span', null, text) : null),
      h('button', { class: 'rl-who-not', type: 'button', 'aria-pressed': String(w === 'not'), 'aria-label': `Does not have the object: ${name}`, title: `${name}\nOnly objects it does not have: no box, a score under the limit, or the wrong class. Click again: it does not matter`, onclick: () => wish(k, 'not') }, 'not'));
    const f = ticked ? tally() : null, hits = f && f.picked ? f.picked.objects.length : 0, total = f ? totalOf(f.objects, want, group()) : 0, big = (/** @type {number} */ x) => x.toLocaleString('en-US');
    const only = !ids.length ? null : h('span', { class: 'rl-only', role: 'group', 'aria-label': 'Only objects of' }, h('span', { class: 'rl-hint' }, 'Only objects of'), free ? null : who(null, want.gt, '', 'GT', 'GT', gtInk(theme())), ids.map((i, n) => who(fams[n], want.layers[n], nums[n], many ? '' : short[n], full[n], color(i))));
    const kinds = free || ticked || !everything || !everything.events.length ? null : /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Kind of difference', title: 'Step through and show only this kind of difference',
      onchange: (/** @type {Event} */ x) => { st.why = /** @type {any} */ (/** @type {HTMLSelectElement} */ (x.target).value); event = -1; if (st.why) { st.diff = true; st.solo = ''; } changed(); } },
      h('option', { value: '' }, `all kinds (${everything.events.length})`), KINDS.map(([v, t]) => h('option', { value: v, disabled: !have2[v] }, `${t} (${have2[v]})`)),));
    if (kinds) kinds.value = st.why || '';
    const layer = (/** @type {'gt' | 'pred'} */ k, /** @type {string} */ text, /** @type {string} */ title) => { const on = st[k] !== false;
      return h('button', { class: `chip${on ? ' on' : ''}`, type: 'button', 'aria-pressed': String(on), title: `${title}. Click to ${on ? 'hide' : 'show'} them`, onclick: () => { st[k] = st[k] === false; changed(); } }, text); };
    const road = ss.road(), counts = ss.counts(), near = set ? bitsOf(mask()).map((i) => /** @type {any} */ (set).layers[i]) : [];
    const said = near.map((l) => `${l.name}: ${rangeWords(l.info) || 'not recorded (match it again)'}`).join('\n'), anyRange = near.some((l) => l.info.judged), ringOn = st.range !== false && anyRange;
    patchRegion(bar, [
      // which objects: everything, the differences, or those of the ticked ones; and the way through them
      h('div', { class: 'rl-which' },
      h('span', { class: 'seg', role: 'radiogroup', 'aria-label': 'What is shown' }, [['normal', 'All objects'], ['diff', 'Differences']].map(([v, t]) => h('button', {
        class: `seg-btn${(ticked ? 'ticked' : m) === v ? ' on' : ''}`, type: 'button', role: 'radio', 'aria-checked': String((ticked ? 'ticked' : m) === v), title: v === 'diff' ? 'Hide everything the shown models agree on (key d)' : 'Every object; where several models agree only the label is drawn (key d)',
        onclick: () => { st.diff = v === 'diff'; clearFilter(); st.solo = ''; changed(); } }, t))),
      only,
      f ? h('span', { class: 'rl-words', role: 'status', title: `${wantWords(want, group(), full)}\n${big(hits)} of ${big(total)} ${group() || want.gt === 'has' ? 'labelled objects' : want.gt === 'not' ? 'false boxes' : 'objects'} in this recording. An object counts once, in however many frames it is` }, h('b', null, big(hits)), ` / ${big(total)} objects`) : null,
      h('span', { class: 'spacer' }),
      h('span', { class: 'rl-steps' }, h('button', { class: 'btn btn-icon', type: 'button', title: `Previous ${ticked ? 'match' : 'difference'} (Shift n)`, 'aria-label': `Previous ${ticked ? 'match' : 'difference'}`, onclick: () => step(-1) }, '‹'),
        h('span', { role: 'status' }, count),
        ticked ? emptyHere() : null,
        kinds,
        h('button', { class: 'btn btn-icon', type: 'button', title: `Next ${ticked ? 'match' : 'difference'} (key n)`, 'aria-label': `Next ${ticked ? 'match' : 'difference'}`, onclick: () => step(1) }, '›'))),
      // how they are drawn
      h('div', { class: 'rl-how' },
      h('span', { class: 'rl-layers', role: 'group', 'aria-label': 'Boxes' }, free ? null : layer('gt', 'GT boxes', 'The labelled boxes. Their colour: button Models, the row GT'), layer('pred', 'Model boxes', 'The boxes of the ticked models, in their colours'),
        road ? h('button', { class: `chip${road.on ? ' on' : ''}`, type: 'button', 'aria-pressed': String(road.on), title: `The path we really drove with a band one lane wide, and the lanes beside it. Estimates: no map, no lane detector. Click to ${road.on ? 'hide' : 'show'} them`, onclick: () => { const r = ss.road(); if (r) r.toggle(); renderBar(); } }, 'Ego lane') : null),
      h('span', { class: 'rl-layers', role: 'group', 'aria-label': 'Help lines' },
        h('button', { class: `chip${ringOn ? ' on' : ''}`, type: 'button', 'aria-pressed': String(ringOn), disabled: !anyRange, title: `The area each ticked model is judged in, in its colour. What lies outside is neither found nor missed\n${said}`, onclick: () => { st.range = st.range === false; changed(); } }, 'Range'),
        free ? null : h('button', { class: `chip${st.outside !== false ? ' on' : ''}`, type: 'button', 'aria-pressed': String(st.outside !== false), title: `The tag "out of range" under a labelled object, with a dot in the colour of each model that is not judged there. Click to ${st.outside !== false ? 'hide' : 'show'} it`, onclick: () => { st.outside = st.outside === false; changed(); } }, 'Out of range'),
        h('button', { class: `chip${counts.on ? ' on' : ''}`, type: 'button', 'aria-pressed': String(counts.on), title: 'Lidar (L) and radar (R) points inside every labelled box. Without it: point at a box, or click it', onclick: () => { ss.counts().toggle(); changed(); } }, 'Point counts')),
      h('label', { class: 'field', title: 'A box finds a label when its centre is nearer than this (on the ground, same class)' }, h('span', { class: 'rl-hint' }, 'match within'), within),
      h('span', { class: 'spacer' }),
      ss.back(),
      h('span', { class: 'rl-legend', 'aria-label': 'Marks' }, item('full', free ? 'has a box' : 'found'), item('half', 'score too low'), item('empty', free ? 'has none' : 'not detected'), free ? null : item('other', 'wrong class'), free ? null : item('cross', 'false box'), item('none', 'not evaluated')))].filter((x) => !!x), `${free}|${ticked}|${!!road}|${said}|${have}|${known || st.distance}|${st.why || ''}|${Object.values(have2)}|${fams}|${nums}|${!!kinds}`);
  }

  /** What is drawn in the strip now, so that a second call for the same frame costs nothing. @type {any[]} */
  let stripNow = [];
  function renderStrip() {
    stripHost.hidden = !(ready() && strip);
    if (stripHost.hidden) { stripNow = []; return; }
    const now = [strip, at(), hover, stripHost.clientWidth, theme(), looks];
    if (now.every((v, i) => v === stripNow[i])) return;
    stripNow = now;
    drawStrip(canvas, strip, { width: now[3] - 24, now: now[1], hover });
    info.textContent = stripInfo(strip, hover >= 0 ? hover : now[1]);
  }

  /** What follows the frame: the play head, "not evaluated here" and the card. The bar, the list and the scores do not. */
  function renderFrame() {
    tellEmpty();
    renderStrip();
    panel.renderFrame();
  }
  const detach = attachStripEvents(canvas, () => strip, { seek: (f) => { if (set) ss.seekFrame(set.frames[f].frame_key); }, hover: (f) => { hover = f; renderStrip(); } });
  const undraw = keepDrawn(canvas, () => { stripNow = []; renderStrip(); });
  const ro = new ResizeObserver(rafCoalesce(() => renderStrip()));
  ro.observe(stripHost);

  function renderAll() {
    const on = active(), why = ss.missing();
    if (on !== calm) { calm = on; repoint(); }
    chip.classList.toggle('on', on);
    chip.setAttribute('aria-pressed', String(on));
    /** @type {HTMLButtonElement} */ (chip).disabled = !!why;
    chip.title = why ? `No models here: ${why}` : 'Boxes of the models that were computed for this recording, merged';
    panel.root.hidden = !on;
    panel.root.closest('.tab')?.classList.toggle('layers-on', on);
    renderBar();
    renderStrip();
    if (on) { renderFound(); panel.render(); }
  }

  let synced = '';
  return {
    chip, bar, stripHost, panel: panel.root, scene, drawBev, drawView, pointColors, pick, holds, tooltip, stageCamera,
    /** A new frame, another recording, or the sensor state was switched. A frame alone changes no control: `scene` follows it. */
    sync() {
      load();
      const now = `${active()}|${key}|${ss.missing()}`;
      if (now !== synced) { synced = now; renderAll(); }
    },
    destroy() {
      life.abort();
      window.removeEventListener('keydown', onKey);
      detach();
      undraw();
      ro.disconnect();
      panel.destroy();
    },
  };
}
