// @ts-check
/**
 * Sensor Player (extension tab, backend /api/x/player/...): radar / lidar points of schema-1.2 bundles with all their
 * fields, next to GT boxes (and detections), in BEV, a 3D orbit view and the cameras. Colour-by any field (legend),
 * size-by, per-sensor toggles, value-range filters. Click a point or a box for raw fields, derived quantities and
 * interpretation hints (knowledge/sensor_hints.json; always hypotheses). Statistics: histogram of any field and 2D
 * scatter of any two fields (Doppler vs azimuth with the static-world curve, RCS vs range by class, ...).
 * Works without GT (boxes table falls back to detections). Frame scrubbing uses the global frame store.
 *
 * Real data (380k lidar points): clouds come through the client frame buffer (core/frameBuffer.js) with only the
 * columns in use (x, y, z, colour / size / filter fields; other columns on demand), the frames around the current
 * one (and their camera images) are read ahead, and points are drawn on the GPU (components/ext/glPoints.js) with
 * a Canvas 2D fallback. A frame is drawn synchronously when its data is complete (stale loads are dropped) and
 * announced on the bus as 'frame-rendered' once its camera images are ready (play mode waits for it).
 */
import { h, clear, isAbortError, rafCoalesce } from '../../core/util.js';
import { frameBuffer } from '../../core/frameBuffer.js';
import { palette, slotColor } from '../../core/colors.js';
import { frameList } from '../../core/frameIndex.js';
import { BevCanvas } from '../../components/BevCanvas.js';
import { createChart } from '../../components/charts.js';
import { card, kv, selectEl, segmented, empty, errorBox, badge, loading } from '../../components/ui.js';
import { frameBevItems, frameCameraBoxes, pickTooltip, visibleObjects } from '../../components/scene.js';
import { OVERLAY_MODES, buildSlotRows, cssRGB, overlaySlots, selectedGroups, slotPositions } from '../queries_logic.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick } from '../_shared.js';
import { OrbitView } from '../../components/ext/OrbitView.js';
import { SensorCamera, preloadImage, imageReady } from '../../components/ext/SensorCamera.js';
import { isSurround, layoutSwitch, onLayoutChange } from '../../components/cameraLayout.js';
import { injectStyles } from './player_style.js';
import { GLPoints } from '../../components/ext/glPoints.js';
import { ScatterPlot } from '../../components/ext/ScatterPlot.js';
import { PointSplatter } from '../../components/ext/pointSplat.js';
import {
  colorScale, packColorsFast, pointSizes, filterMask, whereParam, countMask, defaultColorField, legendTicks,
  categoryLabel, categoryRGB, nearestScreenPoint, STATS_PRESETS, presetQuery, fmtField, isCategorical,
} from './player_logic.js';
import { settings } from '../../core/settings.js';
import { brighten } from './sensor_state_model.js';
import { decimate, applyFilters as applySettingsFilters } from '../../core/decimate.js';
import { adjuster } from '../../components/AdvisoryTray.js';
import { netEvents } from '../../api/client.js';
import { labelText } from '../../core/labels.js';
import { toggleMaximize, releaseMaximize } from '../../core/maximize.js';
import { stageHistory } from '../../core/stages.js';
import { HealthWidget } from './player_health.js';
import { createFp } from './player_fp.js';
import { selectedKind } from './player_fp_logic.js';
import { BoxesTable } from './player_fp_table.js';
import { hideUnusedWhere, isHidingUnused, scanToggleState, scanSummaryRows, SCAN_LABEL } from './player_scans_logic.js';
import { scanTable } from './player_scans.js';
import { createSplit } from '../../components/SplitPane.js';
import { createCaseOpener } from './player_case.js';
import { createLabelReview } from './label_review.js';
import { createSensorState } from './sensor_state_layer.js';
import { createResultLayers } from './result_layers.js';
import { createStage } from './player_stage.js';
import { createSwap } from './player_panes.js';
import { layoutCams } from './player_camlayout.js';
import { aheadOf, createPlayBuffer, isOriginal } from './player_buffer.js';
import { createRefLidar, REF_LIDAR } from './player_ref_lidar.js';

/** @typedef {import('../registry.js').AppContext} AppContext */
/** @typedef {import('./player_logic.js').Cloud} Cloud */

const API = '/api/x/player';
const enc = encodeURIComponent;

/** @param {AppContext} ctx @param {string} path @param {Record<string, any>} [params] @param {{signal?: AbortSignal, binary?: boolean, cache?: boolean}} [o] */
function apiGet(ctx, path, params, o = {}) {
  return ctx.client.get(`${API}${path}`, params, { signal: o.signal, as: o.binary ? 'binary' : 'json', cache: o.cache ?? !o.binary });
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  injectStyles();
  const ts = ctx.tabState('player');
  ts.enabled = ts.enabled ?? {};          // sensor id -> bool
  ts.colorBy = ts.colorBy ?? {};          // sensor id -> field
  ts.colorRange = ts.colorRange ?? {};    // sensor id -> {lo, hi} manual range
  ts.sizeBy = ts.sizeBy ?? 'none';
  ts.pointSize = ts.pointSize ?? Number(settings.get('player.point_size', 2));
  ts.view = ts.view ?? 'both';            // both | bev | 3d
  ts.filters = ts.filters ?? [];          // [{field, min, max}]
  ts.cams = ts.cams ?? true;
  ts.queries = ts.queries ?? 'off';       // query overlay: off | decoded | filter (the Queries tab's) | all
  ts.camSize = ts.camSize ?? 'M';         // S | M | L: minimum width of a camera in the grid
  ts.camFocus = ts.camFocus ?? null;      // camera id shown alone at full width, or null
  ts.camHero = ts.camHero ?? true;        // the primary camera (fc1) as large as 2 x 2 grid cells
  ts.camWidths = ts.camWidths ?? null;    // camera id -> width (px) after a drag of its corner grip; null = automatic
  ts.mainH = ts.mainH ?? 0;               // BEV / 3D area height (px) after a drag of its bottom edge; 0 = default
  ts.stats = ts.stats ?? { sensor: null, histField: null, x: 'azimuth_deg', y: 'radial_velocity', group: 'box_class', scope: 'frame', curve: true, bins: 40 };
  /** @type {{sensor: string, i: number} | null} */
  let selPoint = null;
  /** @type {any} tensors of the current frame (query overlay only; loaded when the overlay is on) */
  let qTensors = null;
  let qKey = '';
  /** @type {{slots: number[], xs: Float32Array, ys: Float32Array, zs: Float32Array, colors: Uint32Array, mask: Uint8Array, qb: any, position: string, only: Set<number>} | null} */
  let qOverlay = null;
  /** @type {any} */
  let bundle = null;
  /** @type {any} */
  let meta = null;
  /** @type {string | null} */
  let metaRun = null;
  /** @type {Map<string, Cloud>} */
  let clouds = new Map();
  /** @type {{sensor: string, i: number, frame: number} | null} */
  let pendingSelect = null;
  let fittedOnce = false;
  const disposers = /** @type {Array<() => void>} */ ([]);

  // ------------------------------------------------------------------ DOM
  const toolbar = h('div', { class: 'player-toolbar' });
  const filterHost = h('div', { class: 'player-filters' });
  const legendHost = h('div', { class: 'player-legends' });
  const bevHost = h('div', { class: 'player-view panel' });
  const orbitHost = h('div', { class: 'player-view panel' });
  const sideHost = h('div');
  const camHost = h('div', { class: 'player-cams' });
  const camBar = h('div', { class: 'player-cambar' });
  const camRest = h('div', { class: 'player-cams player-cams-rest', hidden: true });   // cameras beyond the 2 x 2 block
  const statsHost = h('div', { class: 'player-stats' });
  const boxesHost = h('div', { class: 'player-boxes' });
  const healthHost = h('div', { class: 'player-health' });
  const notice = h('div', { class: 'player-notice' });
  // with the sensor state on: camera, 3D, BEV and facts fill the tab, the rest is one section below (player_stage.js)
  const stage = createStage({ ctx, ts, inspector: sideHost, below: [legendHost, healthHost, camBar, camHost, camRest, statsHost, boxesHost] });
  // Layouts add-on: with layouts on, the views and the inspector sit in a split whose divider is saved in the layout (ctx.layout); off: the old grid
  const lay = ctx.layout ? ctx.layout('player') : null;
  const main = h('div', { class: 'player-main' });
  bevHost.classList.add('stage-bev');
  orbitHost.classList.add('stage-orbit');
  let viewsHost = main;
  if (lay && lay.enabled) {
    const views = (viewsHost = h('div', { class: 'player-views' }, bevHost, orbitHost));
    const split = createSplit({ first: views, second: stage.side, direction: 'row', fraction: lay.split('main', 0.72), defaultFraction: 0.72, min: 0.3, max: 0.9,
      label: 'Views and inspector: resize', onCommit: (f) => lay.setSplit('main', f) });
    main.classList.add('player-split');
    main.append(split.el);
  } else main.append(bevHost, orbitHost, stage.side);
  viewsHost.prepend(stage.cam);
  const body = h('div', { class: 'player-body' }, notice, main, stage.more);
  // BEV and 3D: fullscreen buttons; the area's height follows a drag of its bottom edge (kept for this tab)
  for (const [host, what] of /** @type {[HTMLElement, string][]} */ ([[bevHost, 'BEV'], [orbitHost, '3D view']])) {
    const b = h('button', { class: 'view-fs-btn', type: 'button', title: `${what}: maximise to the window (Esc restores; F11 for the whole screen)`, 'aria-label': `${what} maximise`,
      onclick: () => toggleMaximize(host, (on) => { b.textContent = on ? '✕' : '⛶'; }) }, '⛶');
    host.append(b);
  }
  if (ts.mainH) main.style.height = `${ts.mainH}px`;
  const mainRo = new ResizeObserver(() => {
    if (stage.on) return;
    const hgt = Math.round(main.getBoundingClientRect().height);
    if (main.style.height && hgt > 0) ts.mainH = hgt;     // only after the user dragged (style.height set by the browser)
  });
  mainRo.observe(main);
  disposers.push(() => mainRo.disconnect(), () => { releaseMaximize(bevHost); releaseMaximize(orbitHost); });
  const tab = h('div', { class: 'tab player' }, h('div', { class: 'tab-head' }, toolbar), h('div', { class: 'tab-toolbar' }, filterHost), body);
  root.append(tab);
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'playback'));
  const decBadge = h('span', { class: 'badge badge-warn dec-badge', hidden: true }, 'decimated');

  // ------------------------------------------------------------------ views
  const splat = new PointSplatter();
  /** @type {Map<string, {sx: Float32Array, sy: Float32Array, vis: Uint8Array}>} */
  let bevScreen = new Map();
  /** @type {Map<string, {mask: Uint8Array, colors: Uint32Array, sizes: Uint8Array | null, scale: any, field: string}>} */
  let layers = new Map();

  /** @type {{userMoved: () => void} | null} */
  let fpHook = null;     // set once createFp ran (the BEV may report a view change before)
  const bev = new BevCanvas(bevHost, {
    onPick: (pick, ev) => (ss.active() && pick && (pick.type === 'gt' || pick.type === 'layer') ? onViewPick(pick) : onBevPick(pick, ev)),
    decorate: (c, bv) => rl.drawBev(c, bv),
    tooltip: (p) => (p.type === 'layer' ? rl.tooltip(p) : bundle ? pickTooltip(bundle, p) : null),
    overlay: (c, bv) => drawBevPoints(c, bv),
    onViewChange: (v) => { ts.bevView = v; if (fpHook) fpHook.userMoved(); },
    ariaLabel: 'Sensor points, bird’s-eye view',
  });
  if (ts.bevView) bev.setView(ts.bevView, { silent: true });
  const orbit = new OrbitView(orbitHost, { onPick: (p) => onViewPick(p), boxesFirst: () => ss.active(), decorate: (c, v, project) => rl.drawView(c, v, project) });

  /** @type {SensorCamera[]} */
  let cams = [];

  // ------------------------------------------------------------------ sensor + display health (player_health.js)
  /** sensors whose cloud the backend does not have for the frame on screen (404 = data) */
  let missingSensors = new Set();
  let staleDropped = 0;
  let viewState = 'idle';
  let bevGl = /** @type {boolean | null} */ (null);
  const health = new HealthWidget({ ctx, ts, chipHost: h('span'), host: healthHost, displayState: () => displayState() });
  const refreshHealth = rafCoalesce(() => health.refreshDisplay());
  // FP analysis (player_fp.js, player_fp_table.js): focus on the selected box, FP navigation, why-FP, track history, boxes table
  const fp = createFp({ ctx, ts, bev, orbit, bundle: () => bundle, bevExtent, refreshViews, autoFocus: () => !ss.ownsViews() });
  // Sensor state (sensor_state_layer.js): stored facts as box colours, facts card, object table; brings its own arrangement, the stage
  const ss = createSensorState({ ctx, ts, bundle: () => bundle, clouds: () => clouds, redraw: () => { if (bundle) { refreshViews(); bev.requestDraw(); } },
    repoint: () => { invalidateLayers(); if (bundle) { refreshViews(); renderLegends(); bev.requestDraw(); } }, relayout: () => stage.apply() });
  // Result layers (result_layers.js): the boxes of several models on this recording, while its button is on; needs the sensor state
  const rl = createResultLayers({ ctx, ts, ss, bev, bundle: () => bundle, redraw: () => { if (bundle) { refreshViews(); bev.requestDraw(); } },
    repoint: () => { invalidateLayers(); if (bundle) { refreshViews(); bev.requestDraw(); } } });
  const boxTable = new BoxesTable({ ctx, ts, host: boxesHost, bundle: () => bundle, sensors: () => pointSensors(), onPick: (kind) => { selPoint = null; ts.lastPick = kind; } });
  fpHook = fp;
  body.insertBefore(fp.fpBar, main);
  stage.wire({ ss, rl, bev, orbit, tab, body, main, views: viewsHost, bundle: () => bundle, bevExtent, loadSide: () => loadSide(), showBelow: () => showBelow(), renderAll, refreshViews, primaryCam: primaryCamId, syncFocus: () => fp.sync() });
  disposers.push(() => rl.destroy(), () => ss.destroy(), () => stage.destroy());
  createSwap({ main, hosts: [bevHost, orbitHost], changed: (on) => stage.swapped(on) });
  stage.apply();                                             // with stored facts on their way the arrangement is there from the first frame

  function showBelow() {
    if (!bundle || stage.belowOff()) return;
    health.setFrame(bundle);
    if (stage.on) renderCams(visibleObjects(bundle, ctx.store.getState()));
    loadStats();
    loadBoxes();
  }
  function loadSide() {
    if (!bundle || stage.sideOff()) return;
    const s = ctx.store.getState();
    if (selPoint) loadPointInspector();
    else if (s.selectedGt !== null || s.selectedDet !== null || s.selectedTrack !== null) loadBoxInspector();
    else renderSideDefault();
  }
  disposers.push(ctx.store.subscribe(() => { if (stage.on && !ctx.store.getState().playing) { showBelow(); loadSide(); } }, (s) => [s.playing]));

  // ------------------------------------------------------------------ loading
  const watcher = watchFrame(ctx, (b, signal) => { onFrame(b, signal); }, { tensors: false, reportsRender: true, onState: (st, err) => { viewState = st; overlay.set(st, err); if (st === 'error') frameFailed(err); } });
  const frameFailed = (/** @type {any} */ err) => ctx.bus.emit('frame-failed', { message: String((err && err.message) || err) });

  const refLidar = createRefLidar({ ctx, reload: () => watcher.reload() });

  /** @param {any} b @param {AbortSignal} signal */
  async function onFrame(b, signal) {
    timing = { key: `${b.run}/${b.seq}/${b.index}`, start: performance.now(), clouds: 0, drawn: 0, rendered: 0 };
    const frameChanged = !bundle || bundle.run !== b.run || bundle.seq !== b.seq || bundle.index !== b.index;
    bundle = b;
    if (frameChanged) { selPoint = null; serverDecimated = ''; }
    if (ctx.client.mode === 'mock') {
      showNotice(empty('The sensor player needs the real backend', 'Mock mode (?mock=1) has no /api/x/player routes. Start backend/run_backend.py and open a schema-1.2 run (e.g. synthetic_sensors).'));
      return;
    }
    if (!stage.belowOff()) health.setFrame(b);
    ss.onFrame(b);
    rl.sync();
    try {
      if (metaRun !== b.run) {
        meta = await apiGet(ctx, `/runs/${enc(b.run)}/sensors`, undefined, { signal });
        metaRun = b.run;
        const off = settings.get('player.sensors.disabled', []) || [];
        for (const s of pointSensors()) if (ts.enabled[s.id] === undefined) ts.enabled[s.id] = !off.includes(s.id);
      }
      await refLidar.sync(b, meta, signal);
      if (signal.aborted || bundle !== b) { staleDropped++; return; }
      const ps = pointSensors();
      await loadQueryTensors(b, signal);
      if (signal.aborted || bundle !== b) { staleDropped++; return; }
      if (!ps.length) {
        clouds = new Map();
        if (!((b.frame && b.frame.cameras) || []).length && !qTensors) {
          showNotice(empty('This run has no sensor points', 'Sensor points come with schema 1.2 bundles: `run_capture --no-model` on the model machine, a model capture with --sensor-points (Evaluate a checkpoint: "Keep point clouds"), or tools/synth/make_synthetic_run.py --sensors.'));
          renderAll();
          return;
        }
        // a model capture without point clouds: cameras, boxes and queries still show
        showNotice(null);
        layers = new Map();
        renderAll();
        drawNow(b);
        renderSideDefault();
        fp.refreshFp();
        fp.sync();
        return;
      }
      showNotice(null);
      const loaded = await Promise.all(ps.map((s) => (s.id === REF_LIDAR ? loadCloud(b.run, b.seq, b.index, s.id, signal).catch((e) => { if (isAbortError(e)) throw e; return null; }) : loadCloud(b.run, b.seq, b.index, s.id, signal))));
      if (signal.aborted || bundle !== b) { staleDropped++; return; }
      timing.clouds = performance.now();
      clouds = new Map();
      missingSensors = new Set();
      ps.forEach((s, k) => { if (loaded[k]) clouds.set(s.id, /** @type {Cloud} */ (loaded[k])); else missingSensors.add(s.id); });
      if (!ts.stats.sensor || !clouds.has(ts.stats.sensor)) ts.stats.sensor = clouds.has('radar') ? 'radar' : (clouds.keys().next().value ?? null);
      layers = new Map();
      renderAll();
      drawNow(b);
      timing.drawn = performance.now();
      if (!fittedOnce) {
        fittedOnce = true;
        // fit after layout (the BEV may have been sized while hidden); keep a view the user set in this tab before
        requestAnimationFrame(() => { if (ts.bevView && ts.bevView.scale > 1) bev.setView(ts.bevView); else bev.fit(bevExtent()); });
      }
      if (pendingSelect && pendingSelect.frame === b.index) {
        selectPoint(pendingSelect.sensor, pendingSelect.i);
        pendingSelect = null;
      } else loadSide();
      ss.sync();
      if (!stage.belowOff()) { loadStats(); loadBoxes(); }
      fp.refreshFp();
      fp.sync();
      prefetch(b);
    } catch (err) {
      if (isAbortError(err)) return;
      showNotice(errorBox(err, () => watcher.reload()));
      frameFailed(err);
    }
  }

  /** Tensors for the query overlay (only while it is on; shared tensor cache). @param {any} b @param {AbortSignal} [signal] */
  async function loadQueryTensors(b, signal) {
    const key = `${b.run}/${b.seq}/${b.index}`;
    if (ts.queries === 'off') { qOverlay = null; return; }
    if (qKey === key && qTensors) return;
    qKey = key;
    qTensors = null;
    try { qTensors = await ctx.data.tensors(b.run, b.seq, b.index, signal); } catch (err) { if (isAbortError(err)) throw err; qTensors = null; }
  }

  /** Slots of the query overlay with positions and colours (by slot group), or null. */
  function computeQueryOverlay() {
    qOverlay = null;
    if (ts.queries === 'off' || !bundle || !qTensors || !bundle.model || !bundle.fi) return null;
    const s = ctx.store.getState();
    const qb = { ...bundle, tensors: qTensors };
    const qts = ctx.tabState('queries');
    const position = ts.queries === 'filter' && qts.position === 'center' ? 'center' : 'ref';
    const layer = Math.min(s.layer, bundle.model.numLayers - 1);
    const rows = buildSlotRows(qb, layer, /** @type {any} */ (position));
    const known = bundle.model.slotGroups.map((/** @type {any} */ g) => g.id);
    const slots = overlaySlots(rows, ts.queries, { groups: selectedGroups(qts, known), state: qts.state || 'any', minScore: qts.minScore || 0 });
    const pos = slotPositions(qTensors, bundle.model.numSlots, slots, /** @type {any} */ (position), layer);
    if (!pos) return null;
    const pal = palette();
    const colors = new Uint32Array(slots.length);
    slots.forEach((i, k) => {
      const [r, g, bl] = cssRGB(slotColor(bundle.model.kindOf(i), pal));
      colors[k] = ((255 << 24) | (bl << 16) | (g << 8) | r) >>> 0;
    });
    qOverlay = { slots, ...pos, colors, mask: new Uint8Array(slots.length).fill(1), qb, position, only: new Set(slots) };
    return qOverlay;
  }

  /** Selected query as an overlay point (highlight ring in the cameras / 3D). */
  function querySel() {
    const q = ctx.store.getState().selectedQuery;
    if (!qOverlay || q === null) return null;
    const k = qOverlay.slots.indexOf(q);
    return k >= 0 ? { sensor: 'queries', i: k } : null;
  }

  function pointSensors() {
    return [...((meta && meta.sensors) || []).filter((/** @type {any} */ s) => s.kind !== 'camera'), ...refLidar.specs()];
  }

  /** @type {import('../../core/frameBuffer.js').Fetcher} */
  const fetchCloud = async (run, seq, index, sensor, fields) => {
    const at = refLidar.address(run, seq, index, sensor);
    if (!at) throw Object.assign(new Error('no points of this sensor in this frame'), { status: 404 });
    return apiGet(ctx, `${framePath(at)}/points`, { sensor: at.sensor, format: 'bin', fields: fields ? fields.join(',') : undefined }, { binary: true });
  };
  const framePath = (/** @type {{run: string, seq: string, index: number}} */ at) => `/runs/${enc(at.run)}/frames/${enc(at.seq)}/${at.index}`;

  /** Columns this tab needs for a sensor (null = everything, for sensors without a field list). @param {string} sid */
  function fieldsFor(sid) {
    const spec = pointSensors().find((/** @type {any} */ s) => s.id === sid);
    const kind = (spec && spec.kind) || 'lidar';
    const raw = ((spec && spec.fields) || []).map((/** @type {any} */ f) => (typeof f === 'string' ? f : f && f.name)).filter(Boolean);
    if (!raw.length) return null;
    const derived = ((meta && meta.derived) || []).filter((/** @type {any} */ d) => (d.kinds || []).includes(kind)).map((/** @type {any} */ d) => d.name);
    const dbg = (spec && Array.isArray(spec.debug_fields) ? spec.debug_fields : []).map((/** @type {any} */ f) => (typeof f === 'string' ? f : f && f.name)).filter(Boolean);   // capture-only radar fields (W40)
    const known = new Set([...raw, ...dbg, ...derived, 'synthetic_tag']);
    /** @type {Set<string>} */
    const want = new Set(['x', 'y', 'z']);
    if (kind === 'radar') [...raw, ...dbg].forEach((/** @type {string} */ n) => want.add(n));   // radar: all raw + debug fields (the radar cloud is not subsampled, up to ~100k points; ~16 columns, so this is the full table)
    if (meta && meta.synthetic_point_tags) want.add('synthetic_tag');
    const color = ts.colorBy[sid] && known.has(ts.colorBy[sid]) ? ts.colorBy[sid] : defaultColorField(kind, [...raw, ...derived]);
    for (const f of [color, ts.sizeBy, ...ts.filters.map((/** @type {any} */ x) => x.field)]) if (f && known.has(f)) want.add(f);
    return Array.from(want);
  }

  /** @param {string} run @param {string} seq @param {number} index @param {string} sensor @param {AbortSignal} [signal] */
  function loadCloud(run, seq, index, sensor, signal) {
    return frameBuffer.get(fetchCloud, run, seq, index, sensor, fieldsFor(sensor), { signal });
  }

  /** Read-ahead of the frames around b (clouds through the frame buffer, frame JSON and camera images). @param {any} b */
  function prefetch(b) {
    const frames = frameList(b.manifest, b.seq);
    const ahead = ts.labelReview ? 1 : aheadOf(b);               // while judging the next case matters more than the frames after this one
    frameBuffer.setWindow(ahead, Number(settings.get('player.prefetch.frames_behind', 1)), isOriginal(b) || refLidar.specs().length ? 4 : 2);      // two frames (lidar and radar) at a time
    frameBuffer.prefetch(fetchCloud, b.run, b.seq, frames, b.index,
      pointSensors().filter((/** @type {any} */ s) => ts.enabled[s.id] !== false).map((/** @type {any} */ s) => ({ sensor: s.id, fields: fieldsFor(s.id) || ['x', 'y', 'z'] })));
    const pos = frames.indexOf(b.index);
    for (const d of [1, -1, ...Array.from({ length: Math.max(0, ahead - 1) }, (_, i) => i + 2)]) {
      const f = frames[pos + d];
      if (f === undefined || !ts.cams) continue;
      ctx.data.frame(b.run, b.seq, f).then((fr) => {
        for (const cam of (fr && fr.cameras) || []) if (cam.image && stage.camShown(cam.id)) preloadImage(ctx.client.artifactUrl(b.run, cam.image));
      }).catch(() => {});
    }
  }

  /** Play mode asks for the next frame before showing it (main.js, core/playback.js). @param {any} e */
  function onPlayPreload(e) {
    if (!bundle || e.run !== bundle.run || e.seq !== bundle.seq || !meta) return;
    const wait = playBuffer.start(bundle, e.index);
    if (wait) e.promises.push(wait);
    e.promises.push(...loadEarly(e));
  }

  /** The points and the shown cameras of a frame, before it is asked for. @param {{run: string, seq: string, index: number}} e @returns {Promise<any>[]} */
  function loadEarly(e) {
    const list = pointSensors().filter((/** @type {any} */ s) => ts.enabled[s.id] !== false).map((/** @type {any} */ s) => loadCloud(e.run, e.seq, e.index, s.id).catch(() => null));
    if (ts.cams) {
      list.push(ctx.data.frame(e.run, e.seq, e.index).then((fr) => Promise.all(((fr && fr.cameras) || [])
        .filter((/** @type {any} */ c) => c.image && stage.camShown(c.id)).map((/** @type {any} */ c) => imageReady(preloadImage(ctx.client.artifactUrl(e.run, c.image)))))).catch(() => null));
    }
    return list;
  }
  disposers.push(ctx.bus.on('play-preload', onPlayPreload));
  const playBuffer = createPlayBuffer({ ctx, bundle: () => bundle, host: viewsHost,
    known: (b, i) => pointSensors().every((/** @type {any} */ s) => ts.enabled[s.id] === false || frameBuffer.has(b.run, b.seq, i, s.id, fieldsFor(s.id) || [])),
    load: (b, i) => { const e = { run: b.run, seq: b.seq, index: i, promises: /** @type {Promise<any>[]} */ ([]) }; onPlayPreload(e); return Promise.all(e.promises); } });
  disposers.push(() => playBuffer.destroy());

  /** Draw every view now (not on the next animation frame) and announce the frame once its images are ready. @param {any} b */
  function drawNow(b) {
    bev.requestDraw.now();
    if (ts.view !== 'bev') orbit.requestDraw.now();
    for (const c of cams) c.requestDraw.now();
    renderedKey = `${b.run}/${b.seq}/${b.index}`;
    const key = renderedKey;
    Promise.all(cams.map((c) => c.ready())).then(() => {
      if (key !== renderedKey || bundle !== b) return;            // a newer frame is on screen
      for (const c of cams) c.requestDraw.now();
      tab.dataset.renderedFrame = String(b.index);
      tab.dataset.renderedKey = key;
      tab.dataset.renderedAt = String(Math.round(performance.now()));   // page clock: probes measure from here
      if (timing.key === key) {
        timing.rendered = performance.now();
        // phases of the last frame (ms from the frame bundle): data, draw, images ready (perf probes read this)
        tab.dataset.renderTiming = [timing.start - frameSetAt, timing.clouds - timing.start, timing.drawn - timing.clouds, timing.rendered - timing.drawn].map(Math.round).join(',');
      }
      ctx.bus.emit('frame-rendered', { tab: 'player', run: b.run, seq: b.seq, index: b.index });
      refreshHealth();
    });
  }
  let renderedKey = '';
  let timing = { key: '', start: 0, clouds: 0, drawn: 0, rendered: 0 };
  let frameSetAt = performance.now();
  disposers.push(ctx.store.subscribe(() => { frameSetAt = performance.now(); }, (s) => [s.run, s.seq, s.frame]));

  /** Columns were added to the wanted set (colour / size / filter change): load them, then redraw. */
  function ensureColumns() {
    if (!bundle) return;
    const b = bundle;
    Promise.all(Array.from(clouds.keys()).map((sid) => loadCloud(b.run, b.seq, b.index, sid))).then(() => {
      if (bundle !== b) return;
      invalidateLayers();
      renderAll();
      drawNow(b);
      prefetch(b);
    }).catch((err) => { if (!isAbortError(err)) showNotice(errorBox(err, () => watcher.reload())); });
  }

  // ------------------------------------------------------------------ layers (mask, colours, sizes)
  /** @param {string} sid */
  function layerOf(sid) {
    const cl = clouds.get(sid);
    if (!cl) return null;
    let L = layers.get(sid);
    const pref = String(settings.get(`player.color_field.${cl.header.kind}`, '') || '');
    const field = ts.colorBy[sid] && cl.cols[ts.colorBy[sid]] ? ts.colorBy[sid]
      : pref && cl.cols[pref] ? pref : defaultColorField(cl.header.kind, cl.header.columns.filter((n) => n in cl.cols));
    if (!L || L.field !== field) {
      const tabMask = filterMask(cl, ts.filters);
      const afterTab = countMask(tabMask);
      const full = applySettingsFilters(tabMask, cl.cols, settingsFilters());
      const afterSettings = countMask(full);
      const kind = cl.header.kind === 'radar' ? 'radar' : 'lidar';
      const max = adjuster.value(`player.${kind}.max_points`, Number(settings.get(`player.${kind}.max_points`, kind === 'radar' ? 50000 : 400000)));
      const dec = decimate(full, cl.cols.x, cl.cols.y, cl.cols.z || null, max, String(settings.get('player.decimation', 'range-stratified')), decimationBoxes());
      const mask = dec.mask;
      decInfo.set(sid, dec);
      const rng = ts.colorRange[sid] || {};
      const scale = colorScale(field, cl.cols[field], { lo: rng.lo, hi: rng.hi, mask });
      const quiet = rl.pointColors(ss.pointColors(cl));
      const colors = quiet ? brighten(quiet, brightness(), document.documentElement.dataset.theme === 'light' ? 'light' : 'dark') : packColorsFast(cl.cols[field], scale);
      const sizes = ts.sizeBy !== 'none' && cl.cols[ts.sizeBy] ? pointSizes(cl.cols[ts.sizeBy], ts.pointSize, 3) : null;
      L = { mask, colors, sizes, scale, field, full, counts: { afterTab, afterSettings, drawn: dec.kept, cap: max,
        strategy: String(settings.get('player.decimation', 'range-stratified')), decimated: dec.decimated } };
      layers.set(sid, L);
    }
    return L;
  }

  function invalidateLayers() {
    layers = new Map();
  }

  /** @type {Map<string, {visible: number, kept: number, decimated: boolean}>} */
  const decInfo = new Map();
  /** backend X-Decimated answers for the current frame's point requests */
  let serverDecimated = '';
  disposers.push(netEvents.on('done', (/** @type {any} */ e) => {
    if (e.decimated && bundle && String(e.path).includes(`/frames/${enc(bundle.seq)}/${bundle.index}/points`)) serverDecimated = String(e.decimated);
  }));

  function settingsFilters() {
    return { maxRange: settings.get('player.filter.max_range_m', null), minZ: settings.get('player.filter.min_height_m', null),
      maxZ: settings.get('player.filter.max_height_m', null), minIntensity: settings.get('player.filter.min_intensity', null),
      roi: settings.get('player.filter.roi', []) };
  }

  function decimationBoxes() {
    if (!bundle || settings.get('player.decimation') !== 'keep-in-boxes') return [];
    return [...(bundle.frame.gt || []), ...(bundle.frame.detections || []).filter((/** @type {any} */ d) => d.score >= ctx.store.getState().filters.scoreThr)];
  }

  function bevExtent() {
    if (stage.on) return stage.extent();
    const r = Number(settings.get('player.bev_range_m', 110));
    return { x: [-0.36 * r, r], y: [-0.32 * r, 0.32 * r] };
  }

  function camView() {
    return { mode: /** @type {'native' | 'rectified'} */ (String(settings.get('camera.view', 'native'))), fovDeg: Number(settings.get('camera.virtual_fov_deg', 100)),
      width: Number(settings.get('camera.virtual_width_px', 960)), points: settings.get('camera.overlay.points', true) !== false,
      boxes: settings.get('camera.overlay.boxes', true) !== false };
  }

  /** Lidar / radar points on the camera images (settings camera.overlay.lidar / .radar, toggled in the camera bar). @param {string} sid */
  function onImage(sid) {
    const kind = clouds.get(sid)?.header.kind === 'radar' ? 'radar' : 'lidar';
    return settings.get(`camera.overlay.${kind}`, true) !== false;
  }

  /** Camera bar: size, focus, what is drawn on the images (overlays persist as settings). */
  function renderCamBar() {
    clear(camBar);
    const frameCams = (bundle && bundle.frame.cameras) || [];
    camBar.hidden = !ts.cams || !frameCams.length;
    if (camBar.hidden) return;
    const put = (/** @type {string} */ key, /** @type {boolean} */ v) => settings.put({ [key]: v }).catch((err) => ctx.bus.emit('toast', { kind: 'error', message: `${key}: ${err.message}` }));
    const toggle = (/** @type {string} */ key, /** @type {string} */ label, /** @type {string} */ title) => h('label', { class: 'field cam-toggle', title },
      h('input', { type: 'checkbox', checked: settings.get(key, true) !== false, onchange: (/** @type {Event} */ e) => put(key, /** @type {HTMLInputElement} */ (e.target).checked) }),
      h('span', null, label));
    const kinds = new Set(Array.from(clouds.values()).map((c) => (c.header.kind === 'radar' ? 'radar' : 'lidar')));
    const layout = layoutSwitch(frameCams, 'The usual camera grid: sizes S / M / L, the primary camera large');
    const surround = !ts.camFocus && isSurround(frameCams);   // sizes and "large" belong to the normal arrangement
    camBar.append(...[
      layout,
      surround ? null : h('span', { class: 'fb-label' }, layout ? 'size' : 'cameras'),
      surround ? null : segmented([{ value: 'S', label: 'S' }, { value: 'M', label: 'M' }, { value: 'L', label: 'L' }], ts.camSize, (v) => { ts.camSize = v; ts.camWidths = null; applyCamLayout(); renderCamBar(); }, 'Camera size in the grid (drag a camera\'s corner for any size)'),
      ts.camWidths && !surround ? h('button', { class: 'btn btn-sm', title: 'Back to the automatic layout (fc1 large, others in the grid)', onclick: () => { ts.camWidths = null; applyCamLayout(); renderCamBar(); } }, 'Reset sizes') : null,
      ts.camFocus ? h('button', { class: 'btn btn-sm', title: 'Show every camera again', onclick: () => { ts.camFocus = null; applyCamLayout(); renderCamBar(); } }, `◀ all cameras (showing ${ts.camFocus})`) : null,
      primaryCamId() && !surround ? h('label', { class: 'field cam-toggle', title: `${primaryCamId()} as large as four other cameras (2 x 2 cells; primary camera: setting player.camera.primary)` },
        h('input', { type: 'checkbox', checked: ts.camHero, onchange: (/** @type {Event} */ e) => { ts.camHero = /** @type {HTMLInputElement} */ (e.target).checked; applyCamLayout(); } }),
        h('span', null, `${primaryCamId()} large`)) : null,
      h('span', { class: 'cam-sep' }),
      h('span', { class: 'fb-label' }, 'on the images'),
      kinds.has('lidar') ? toggle('camera.overlay.lidar', 'lidar', 'Project the lidar points into the camera images') : null,
      kinds.has('radar') ? toggle('camera.overlay.radar', 'radar', 'Project the radar points into the camera images') : null,
      toggle('camera.overlay.boxes', 'boxes', 'Project the 3D boxes (GT / detections) into the camera images'),
      ts.queries !== 'off' ? toggle('camera.overlay.queries', 'queries', 'Project the query overlay (toolbar "queries") into the camera images') : null,
      h('span', { class: 'dim cam-hint' }, 'zoom: Ctrl+wheel or click then wheel · drag to pan · double-click resets' + (surround ? '' : ' · drag a camera corner to resize it')),
    ].filter((x) => x !== null));
  }

  /** Id of the primary camera (setting player.camera.primary, default fc1): exact id, else the first id starting with it. */
  function primaryCamId() {
    const frameCams = (bundle && bundle.frame.cameras) || [];
    const want = String(settings.get('player.camera.primary', 'fc1') || '').trim();
    if (!want) return null;
    const ids = frameCams.map((/** @type {any} */ c) => String(c.id));
    return ids.includes(want) ? want : (ids.find((id) => id.startsWith(want)) ?? null);
  }

  function applyCamLayout() {
    if (stage.on) { camRest.hidden = true; stage.placeCams(cams, camHost); return; }
    if (!cams.length) return;                      // the frame is known, its cameras are not drawn yet
    if (stage.cam.querySelector('.cam')) camHost.append(...cams.map((c) => c.root));                    // back from the stage: in the order of the frame
    layoutCams({ ts, cams, frameCams: (bundle && bundle.frame.cameras) || [], camHost, camRest, primaryCamId });
  }
  const camRo = new ResizeObserver(rafCoalesce(() => applyCamLayout()));
  camRo.observe(camHost);
  disposers.push(() => camRo.disconnect());
  disposers.push(onLayoutChange(() => {
    if (!bundle || !cams.length) return;
    if (isSurround(bundle.frame.cameras)) ts.camFocus = null;   // choosing surround / strip leaves the single-camera focus
    applyCamLayout();
    renderCamBar();
  }));

  frameBuffer.setWindow(Number(settings.get('player.prefetch.frames_ahead', 1)), Number(settings.get('player.prefetch.frames_behind', 1)));
  const onSettings = () => {
    frameBuffer.setWindow(Number(settings.get('player.prefetch.frames_ahead', 1)), Number(settings.get('player.prefetch.frames_behind', 1)));
    invalidateLayers();
    if (!bundle) return;
    renderAll();
    bev.requestDraw();
  };
  disposers.push(settings.on('player.', (k) => { if (k === 'player.point_brightness') ts.brightness = undefined; if (k === 'player.point_size') ts.pointSize = Number(settings.get('player.point_size', 2)); onSettings(); }));
  disposers.push(settings.on('camera.', onSettings));
  disposers.push(ctx.bus.on('adjustments-changed', onSettings));

  const brightness = () => ts.brightness ?? Number(settings.get('player.point_brightness', 1.5));
  const brighter = rafCoalesce(() => { invalidateLayers(); refreshViews(); bev.requestDraw(); });

  /** @param {string} sid */
  function sensorSize(sid) {
    const cl = clouds.get(sid);
    if (stage.on && ss.pointColors(null)) return brightness() >= 2.5 ? 2 : 1;       // quiet points
    return cl && cl.header.kind === 'radar' ? ts.pointSize + 2 : ts.pointSize;
  }

  function activeSensors() {
    // lidar first so radar draws on top
    return Array.from(clouds.keys()).filter((s) => ts.enabled[s] !== false)
      .sort((a, b) => (clouds.get(a)?.header.kind === 'radar' ? 1 : 0) - (clouds.get(b)?.header.kind === 'radar' ? 1 : 0));
  }

  // ------------------------------------------------------------------ rendering
  function renderAll() {
    refreshHealth();
    renderToolbar();
    renderFilters();
    main.classList.toggle('one-view', ts.view !== 'both');
    bevHost.hidden = ts.view === '3d';
    orbitHost.hidden = ts.view === 'bev';
    stage.size();
    refreshViews();
    renderLegends();
  }

  /** what the sensor state adds to the views: boxes with their look, and the points inside the selected box */
  let ssScene = /** @type {ReturnType<typeof ss.scene>} */ (null);
  let ssInside = /** @type {any[]} */ ([]);

  function refreshViews() {
    if (!bundle) return;
    const s = ctx.store.getState();
    const vis = visibleObjects(bundle, s);
    const qo = computeQueryOverlay();
    ssScene = rl.scene(ss.scene(vis.gts));
    ssInside = ss.insideLayers();
    ss.countsChanged();
    const plain = ssScene ? { ...vis, gts: [] } : vis;            // the sensor state draws the labelled boxes itself
    bev.setItems([...frameBevItems(bundle, s, { ...plain, dupLinks: false }), ...(ssScene ? ssScene.bev : [])]);
    const counts = activeSensors().map((sid) => {
      const L = layerOf(sid);
      const d = decInfo.get(sid);
      return `${sid} ${L ? countMask(L.mask) : 0}/${clouds.get(sid)?.header.total ?? 0}${d && d.decimated ? ` (drawn of ${d.visible} visible)` : ''}`;
    }).join(' · ');
    const anyDec = [...decInfo.values()].some((d) => d.decimated) || !!serverDecimated;
    decBadge.hidden = !anyDec;
    decBadge.title = [serverDecimated ? `backend sent decimated points (${serverDecimated})` : '',
      ...[...decInfo.entries()].filter(([, d]) => d.decimated).map(([sid, d]) => `${sid}: ${d.kept} of ${d.visible} visible points drawn (${settings.get('player.decimation')}, max ${settings.get(`player.${clouds.get(sid)?.header.kind === 'radar' ? 'radar' : 'lidar'}.max_points`)})`)].filter(Boolean).join('\n');
    bev.setHud(`${s.seq} · frame ${s.frame} · ${counts || 'no points'} · GT ${(bundle.frame.gt || []).length}${(bundle.frame.gt || []).length ? '' : ' (no GT)'}`
      + (ts.queries !== 'off' ? ` · queries ${qo ? `${qo.slots.length} (${qo.position === 'center' ? `centres L${Math.min(s.layer, bundle.model.numLayers - 1)}` : 'reference points'})` : 'not captured'}` : ''));
    // 3D
    const pal = palette();
    const olayers = activeSensors().map((sid) => {
      const cl = /** @type {Cloud} */ (clouds.get(sid));
      const L = /** @type {any} */ (layerOf(sid));
      return { sensor: sid, xs: cl.cols.x, ys: cl.cols.y, zs: cl.cols.z, colors: L.colors, sizes: L.sizes, size: sensorSize(sid), visible: L.mask };
    });
    const boxes = [];
    for (const g of plain.gts) boxes.push({ center: g.center, size: g.size, yaw: g.yaw, color: g.ignore ? pal.ignored : pal.gt, dash: [5, 3], selected: s.selectedGt === g.id, pick: { type: 'gt', id: g.id } });
    for (const d of vis.dets) {
      const a = bundle.fi.detAna.get(d.id);
      const st = a ? a.status : 'BELOW';
      if (st === 'BELOW') continue;
      boxes.push({ center: d.center, size: d.size, yaw: d.yaw, color: st === 'TP' ? pal.tp : pal.fp, selected: s.selectedDet === d.id, pick: { type: 'det', id: d.id } });
    }
    if (qo && qo.slots.length) olayers.push({ sensor: 'queries', xs: qo.xs, ys: qo.ys, zs: qo.zs, colors: qo.colors, sizes: null, size: 6, visible: qo.mask });
    for (const L of ssInside) olayers.push({ sensor: L.sensor, xs: L.xs, ys: L.ys, zs: L.zs, colors: L.colors, sizes: null, size: sensorSize(L.from) + L.extra, visible: L.mask });
    if (ssScene) boxes.push(...ssScene.boxes);
    if (ts.view !== 'bev') orbit.setScene({ layers: olayers, boxes, selected: selPoint || querySel(), bands: ssScene ? ssScene.bands : [], lines: ssScene ? ssScene.lines : [] });
    renderCams(vis);
  }

  /** Screen positions (device px) of the active layers for the current BEV view (picking; CPU fallback draw). */
  function bevScreenNow() {
    if (bevScreen.size) return bevScreen;
    const W = bev.width, H = bev.height, dpr = bev.dpr, v = bev.view;
    for (const sid of activeSensors()) {
      const cl = /** @type {Cloud} */ (clouds.get(sid));
      const L = layerOf(sid);
      if (!L) continue;
      const n = cl.n;
      const sx = new Float32Array(n), sy = new Float32Array(n);
      const xs = cl.cols.x, ys = cl.cols.y;
      for (let i = 0; i < n; i++) {
        sx[i] = (W / 2 - (ys[i] - v.cy) * v.scale) * dpr;
        sy[i] = (H / 2 - (xs[i] - v.cx) * v.scale) * dpr;
      }
      bevScreen.set(sid, { sx, sy, vis: L.mask });
    }
    return bevScreen;
  }

  /** @param {CanvasRenderingContext2D} c @param {BevCanvas} bv */
  function drawBevPoints(c, bv) {
    const W = bv.width, H = bv.height, dpr = bv.dpr, v = bv.view;
    bevScreen = new Map();
    const gl = GLPoints.get();
    const glLayers = [];
    for (const sid of activeSensors()) {
      const cl = /** @type {Cloud} */ (clouds.get(sid));
      const L = layerOf(sid);
      if (!L) continue;
      glLayers.push({ xs: cl.cols.x, ys: cl.cols.y, zs: cl.cols.z, colors: L.colors, visible: L.mask, sizes: L.sizes, dpr,
        size: Math.max(1, Math.round(sensorSize(sid) * dpr)) });
    }
    for (const L of ssInside) glLayers.push({ xs: L.xs, ys: L.ys, zs: L.zs, colors: L.colors, visible: L.mask, sizes: null, dpr, size: Math.round((sensorSize(L.from) + L.extra) * dpr) });
    const glOk = !!gl && gl.render(c, W * dpr, H * dpr, glLayers, { mode: 'bev', cx: v.cx, cy: v.cy, scale: v.scale * dpr });
    if (glLayers.length) bevGl = glOk;
    if (!glOk) {
      splat.begin(W * dpr, H * dpr);
      for (const [sid, sc] of bevScreenNow()) {
        const L = /** @type {any} */ (layerOf(sid));
        splat.draw(sc.sx, sc.sy, L.colors, L.sizes, Math.max(1, Math.round(sensorSize(sid) * dpr)), L.mask, null);
      }
      for (const L of ssInside) {
        const at = (/** @type {number} */ i) => bv.w2s(L.xs[i], L.ys[i]);
        splat.draw(Float32Array.from(L.at, (_, i) => at(i)[0] * dpr), Float32Array.from(L.at, (_, i) => at(i)[1] * dpr), L.colors, null, Math.round((sensorSize(L.from) + L.extra) * dpr), L.mask, null);
      }
      splat.end(c);
    }
    drawBevQueries(c, bv);
    if (selPoint) {
      const cl = clouds.get(selPoint.sensor);
      if (cl && selPoint.i < cl.n) {
        const x = (W / 2 - (cl.cols.y[selPoint.i] - v.cy) * v.scale), y = (H / 2 - (cl.cols.x[selPoint.i] - v.cx) * v.scale);
        c.strokeStyle = palette().select;
        c.lineWidth = 2;
        c.beginPath();
        c.arc(x, y, 7, 0, Math.PI * 2);
        c.stroke();
      }
    }
  }

  /** Query markers above the points: filled by slot group, dark outline; the selected query gets a ring.
   * @param {CanvasRenderingContext2D} c @param {BevCanvas} bv */
  function drawBevQueries(c, bv) {
    if (!qOverlay || !qOverlay.slots.length) return;
    const W = bv.width, H = bv.height, v = bv.view;
    const pal = palette();
    const sel = ctx.store.getState().selectedQuery;
    c.lineWidth = 1.5;
    qOverlay.slots.forEach((slot, k) => {
      const x = W / 2 - (qOverlay.ys[k] - v.cy) * v.scale, y = H / 2 - (qOverlay.xs[k] - v.cx) * v.scale;
      if (x < -8 || y < -8 || x > W + 8 || y > H + 8) return;
      const col = qOverlay.colors[k];
      c.fillStyle = `rgb(${col & 255},${(col >>> 8) & 255},${(col >>> 16) & 255})`;
      c.strokeStyle = 'rgba(0,0,0,0.85)';
      c.beginPath();
      c.arc(x, y, 4, 0, Math.PI * 2);
      c.fill();
      c.stroke();
      if (slot === sel) {
        c.strokeStyle = pal.select;
        c.lineWidth = 2.5;
        c.beginPath();
        c.arc(x, y, 9, 0, Math.PI * 2);
        c.stroke();
        c.lineWidth = 1.5;
      }
    });
  }

  /** Query marker under the mouse (CSS px), or -1. @param {number} x @param {number} y */
  function queryAt(x, y) {
    if (!qOverlay) return -1;
    const W = bev.width, H = bev.height, v = bev.view;
    let best = -1, bd = 7;
    qOverlay.slots.forEach((_, k) => {
      const d = Math.hypot(W / 2 - (qOverlay.ys[k] - v.cy) * v.scale - x, H / 2 - (qOverlay.xs[k] - v.cx) * v.scale - y);
      if (d <= bd) { bd = d; best = k; }
    });
    return best;
  }

  /** Is this a box that is not selected yet? @param {any} pick */
  function boxFirst(pick) {
    const p = pick && ss.resolvePick(pick), s = ctx.store.getState();
    return !!p && (p.type === 'layer' ? !rl.holds(p) : p.type === 'gt' ? s.selectedGt !== p.id : p.type === 'det' && s.selectedDet !== p.id);
  }

  /** @param {any} pick @param {MouseEvent} ev */
  function onBevPick(pick, ev) {
    const r = bev.canvas.getBoundingClientRect();
    const qk = queryAt(ev.clientX - r.left, ev.clientY - r.top);
    if (qk >= 0) { onViewPick({ type: 'point', sensor: 'queries', i: qk }); return; }
    const x = (ev.clientX - r.left) * bev.dpr, y = (ev.clientY - r.top) * bev.dpr;
    /** @type {{sensor: string, i: number} | null} */
    let best = null;
    let bd = 6 * bev.dpr;
    for (const [sid, s] of bevScreenNow()) {
      const i = nearestScreenPoint(s.sx, s.sy, s.vis, x, y, bd);
      if (i >= 0) {
        const d = Math.hypot(s.sx[i] - x, s.sy[i] - y);
        if (d <= bd) { bd = d; best = { sensor: sid, i }; }
      }
    }
    // a dense cloud has a point under every click: the box the mouse is on comes first, a second click on it takes the point
    if (best && !boxFirst(pick)) selectPoint(best.sensor, best.i);
    else onViewPick(pick);
  }

  /** @param {any} p */
  function onViewPick(p) {
    p = ss.resolvePick(p);
    if (rl.pick(p)) return;
    if (p && p.type === 'point' && p.sensor === 'queries') {
      if (qOverlay && qOverlay.slots[p.i] !== undefined) { selPoint = null; applyPick(ctx, qOverlay.qb, { type: 'query', id: qOverlay.slots[p.i] }); refreshViews(); }
      return;
    }
    if (p && p.type === 'point') { selectPoint(p.sensor, p.i); return; }
    selPoint = null;
    if (p && p.type === 'query') { applyPick(ctx, qOverlay ? qOverlay.qb : bundle, p); refreshViews(); bev.requestDraw(); return; }
    if (p && (p.type === 'gt' || p.type === 'det')) ts.lastPick = p.type;
    applyPick(ctx, bundle, p && (p.type === 'gt' || p.type === 'det') ? p : null);
    if (!p) { renderSideDefault(); refreshViews(); bev.requestDraw(); }
  }

  /** @param {{dets: any[], gts: any[]}} vis */
  function renderCams(vis) {
    const frameCams = (bundle && bundle.frame.cameras) || [];
    renderCamBar();
    if (!ts.cams || !frameCams.length) {
      cams.forEach((c) => c.destroy());
      cams = [];
      clear(camHost);
      clear(camRest);
      camHost.hidden = true;
      camRest.hidden = true;
      return;
    }
    camHost.hidden = false;
    if (cams.length !== frameCams.length) {
      cams.forEach((c) => c.destroy());
      cams = [];
      clear(camHost);
      for (let k = 0; k < frameCams.length; k++) {
        cams.push(new SensorCamera(camHost, { onPick: (p) => onViewPick(p), boxesFirst: () => ss.active(), decorate: (c, v, project) => rl.drawView(c, v, project), onFocus: (cv) => {
          const id = cv.native && cv.native.id;
          if (stage.on) { if (id) stage.focus(id); return; }
          ts.camFocus = ts.camFocus === id ? null : id;
          applyCamLayout();
          renderCamBar();
        },
        // custom sizes: the first drag keeps every camera's current width (nothing jumps), then the dragged one changes
        onResizeStart: () => {
          if (ts.camWidths) return;
          /** @type {Record<string, number>} */ const w = {};
          const fc = (bundle && bundle.frame.cameras) || [];
          cams.forEach((c, k) => { if (fc[k] && !c.root.hidden) w[fc[k].id] = Math.round(c.root.getBoundingClientRect().width); });
          ts.camWidths = w;
          applyCamLayout();
          renderCamBar();
        },
        onResizeEnd: (cv, width) => {
          const id = cv.native && cv.native.id;
          if (!id) return;
          ts.camWidths = ts.camWidths || {};
          if (width > 0) ts.camWidths[id] = width; else delete ts.camWidths[id];   // double-click on the grip: default
          applyCamLayout();
        } }));
      }
    }
    const s = ctx.store.getState();
    const boxes = ssScene ? [...frameCameraBoxes(bundle, s, { ...vis, gts: [] }), ...ssScene.cam] : frameCameraBoxes(bundle, s, vis);
    if (stage.on) stage.camId = rl.stageCamera(frameCams) ?? ss.stageCamera(frameCams, primaryCamId());
    cams.forEach((cv, k) => {
      const cam = frameCams[k];
      if (!stage.camShown(cam.id)) return;
      cv.setView(camView());
      cv.setCamera(cam, ctx.client.artifactUrl(bundle.run, cam.image));
      const quiet = stage.on && ss.pointColors(null);              // the image stays clear: only the points inside the selected box
      const lay = activeSensors().filter((sid) => onImage(sid) && !quiet).map((sid) => {
        const cl = /** @type {Cloud} */ (clouds.get(sid));
        const L = /** @type {any} */ (layerOf(sid));
        return { sensor: sid, xs: cl.cols.x, ys: cl.cols.y, zs: cl.cols.z, mask: L.mask, colors: L.colors, size: Math.max(1, sensorSize(sid) - 1) };
      });
      if (qOverlay && qOverlay.slots.length && settings.get('camera.overlay.queries', true) !== false) {
        lay.push({ sensor: 'queries', xs: qOverlay.xs, ys: qOverlay.ys, zs: qOverlay.zs, mask: qOverlay.mask, colors: qOverlay.colors, size: 5 });
      }
      for (const L of ssInside) if (onImage(L.from)) lay.push({ sensor: L.sensor, xs: L.xs, ys: L.ys, zs: L.zs, mask: L.mask, colors: L.colors, size: L.extra });
      cv.setGround(ssScene && ssScene.ground ? ssScene.ground : []);
      cv.setContent(/** @type {any} */ (lay), boxes, selPoint || querySel());
    });
    if (ts.camFocus && !frameCams.some((/** @type {any} */ c) => c.id === ts.camFocus)) ts.camFocus = null;
    applyCamLayout();
  }

  /** Snapshot of what is drawn vs available (Display health, player_health_logic.displayAccounting). */
  function displayState() {
    const sensors = pointSensors().map((/** @type {any} */ s) => {
      const cl = clouds.get(s.id);
      const L = cl ? /** @type {any} */ (layerOf(s.id)) : null;
      const kind = s.kind === 'radar' ? 'radar' : 'lidar';
      const cap = adjuster.value(`player.${kind}.max_points`, Number(settings.get(`player.${kind}.max_points`, kind === 'radar' ? 50000 : 400000)));
      const c = L ? L.counts : null;
      return { id: s.id, kind: s.kind, enabled: ts.enabled[s.id] !== false, loaded: !!cl, missing: missingSensors.has(s.id),
        total: cl ? cl.header.total : 0, received: cl ? cl.n : 0, afterTab: c ? c.afterTab : 0, afterSettings: c ? c.afterSettings : 0,
        drawn: c ? c.drawn : 0, decimation: { strategy: c ? c.strategy : String(settings.get('player.decimation', 'range-stratified')), cap, decimated: !!(c && c.decimated) } };
    });
    const frameCams = (bundle && bundle.frame.cameras) || [];
    const cv = camView();
    const ids = (meta && meta.cameras && meta.cameras.length) ? meta.cameras : frameCams.map((/** @type {any} */ c) => c.id);
    const list = ids.map((/** @type {string} */ id) => {
      const k = frameCams.findIndex((/** @type {any} */ c) => c.id === id);
      const fc = k >= 0 ? frameCams[k] : null;
      const sc = k >= 0 && cams[k] && ts.cams ? cams[k].status() : null;
      return { id, inFrame: !!fc, image: fc ? fc.image || null : null, state: sc ? sc.state : (fc && fc.image ? 'not shown' : 'none'),
        mode: sc ? sc.mode : cv.mode, drawnImage: sc ? sc.image : false, boxes: sc ? sc.boxes : null, gl: sc ? sc.gl : null };
    });
    let boxes = null;
    if (bundle) {
      const vis = visibleObjects(bundle, ctx.store.getState());
      const detDrawn = vis.dets.filter((/** @type {any} */ d) => { const a = bundle.fi.detAna.get(d.id); return a && a.status !== 'BELOW'; }).length;
      boxes = { gtAvailable: (bundle.frame.gt || []).length, gtDrawn: vis.gts.length, detAvailable: (bundle.frame.detections || []).length, detDrawn };
    }
    const hist = stageHistory.items.filter((i) => !bundle || i.run === bundle.run);
    return {
      sensors, boxes,
      cameras: { enabled: !!ts.cams, mode: cv.mode, overlayPoints: cv.points, overlayBoxes: cv.boxes, list },
      renderer: { webgl: !!GLPoints.get(), bevGl },
      timing: timing.rendered ? { total: timing.rendered - frameSetAt, data: timing.clouds - timing.start, draw: timing.drawn - timing.clouds, images: timing.rendered - timing.drawn } : {},
      stale: { dropped: staleDropped, state: viewState },
      frameBuffer: frameBuffer.stats(),
      stages: hist.length ? hist[hist.length - 1] : null,
      serverDecimated,
    };
  }

  // ------------------------------------------------------------------ toolbar, filters, legend
  /** Every column any loaded sensor offers (loaded or not). */
  function allColumns() {
    /** @type {Set<string>} */
    const set = new Set();
    for (const c of clouds.values()) (c.header.available || c.header.columns).forEach((n) => set.add(n));
    return Array.from(set);
  }

  /** Shown in the stage only with "More controls". @param {HTMLElement} el */
  const adv = (el) => { el.classList.add('adv'); return el; };

  function renderToolbar() {
    clear(toolbar);
    toolbar.append(h('span', { class: 'player-title' }, labelText('player', 'Sensor Player')), stage.tag, ss.chip, rl.chip, decBadge, health.chip);
    adv(health.chip);
    if (!meta) return;
    const pal = palette();
    const ref = refLidar.chip(clouds.get(REF_LIDAR)?.header.total ?? null, pal.accent);
    if (ref) toolbar.append(ref);
    for (const s of pointSensors()) {
      if (s.id === REF_LIDAR) continue;                      // its switch also loads and drops it
      const cl = clouds.get(s.id);
      const on = ts.enabled[s.id] !== false, none = !cl && missingSensors.has(s.id);
      toolbar.append(h('button', {
        class: `chip ${on ? 'on' : ''}`, 'aria-pressed': on ? 'true' : 'false', title: `${none ? `This frame has no ${s.id} points. Another frame can have some: step on. ` : `Click to ${on ? 'hide' : 'show'} the ${s.id} points. `}${s.kind} · ${(s.fields || []).length} fields${s.notes ? ' · ' + s.notes : ''}`,
        style: `--chip-color:${s.kind === 'radar' ? pal.radar : pal.accent}`,
        onclick: () => { ts.enabled[s.id] = !on; renderAll(); bev.requestDraw(); loadStats(); },
      }, `${s.id} ${cl ? `(${cl.header.total})` : none ? '(none in this frame)' : '(…)'}`));
    }
    if (stage.on && ss.pointColors(null)) toolbar.append(h('label', { class: 'field', title: 'How bright the lidar and radar points are. In the upper half they are also larger' }, h('span', { class: 'fb-label' }, 'Brightness'),
      h('input', { type: 'range', min: '1', max: '5', step: '0.25', value: String(brightness()), 'aria-label': 'Brightness of the points', style: 'width:84px',
        oninput: (/** @type {Event} */ e) => { ts.brightness = Number(/** @type {HTMLInputElement} */ (e.target).value); brighter(); },
        onchange: (/** @type {Event} */ e) => { settings.put({ 'player.point_brightness': Number(/** @type {HTMLInputElement} */ (e.target).value) }).catch((err) => ctx.bus.emit('toast', { kind: 'error', message: `player.point_brightness: ${err.message}` })); } })));
    for (const sid of clouds.keys()) {
      if (ts.enabled[sid] === false) continue;
      const cl = /** @type {Cloud} */ (clouds.get(sid));
      const cur = layerOf(sid)?.field || '';
      toolbar.append(h('label', { class: 'field adv', title: `Colour ${sid} points by any raw or derived field` }, h('span', { class: 'fb-label' }, `${sid} colour`),
        selectEl((cl.header.available || cl.header.columns).filter((n) => n !== 'x' && n !== 'y').map((n) => ({ value: n, label: n })), cur, (v) => {
          ts.colorBy[sid] = v; delete ts.colorRange[sid]; invalidateLayers();
          if (v in cl.cols) { renderAll(); bev.requestDraw(); } else ensureColumns();
        })));
    }
    const cols = allColumns();
    toolbar.append(
      h('label', { class: 'field adv', title: 'Point size by field (larger = higher value)' }, h('span', { class: 'fb-label' }, 'size by'),
        selectEl([{ value: 'none', label: 'none' }, ...cols.filter((n) => !isCategorical(n)).map((n) => ({ value: n, label: n }))], ts.sizeBy, (v) => { ts.sizeBy = v; invalidateLayers(); ensureColumns(); })),
      h('label', { class: 'field adv' }, h('span', { class: 'fb-label' }, 'px'),
        selectEl(['1', '2', '3', '4'].map((v) => ({ value: v, label: v })), String(ts.pointSize), (v) => { ts.pointSize = Number(v); invalidateLayers(); renderAll(); bev.requestDraw(); })),
      segmented([{ value: 'both', label: 'BEV + 3D' }, { value: 'bev', label: 'BEV' }, { value: '3d', label: '3D' }], ts.view, (v) => { ts.view = v; renderAll(); }, 'Views'),
      h('span', { class: 'fb-label adv', title: 'Query slots on the sensor data: reference points (or, with the Queries tab position "centre @ layer" and mode "Queries filter", the predicted centres) in BEV, 3D and the camera images, coloured by slot group. Click one to select it in every tab.' }, 'queries'),
      adv(segmented(OVERLAY_MODES.map((m) => ({ value: m.value, label: m.label, title: m.title })), ts.queries, (v) => { ts.queries = v; setQueryMode(); }, 'Query overlay')),
      h('label', { class: 'field adv', title: 'Show the camera images (what is drawn on them: the camera bar below the views)' }, h('input', { type: 'checkbox', checked: ts.cams, onchange: (/** @type {Event} */ e) => { ts.cams = /** @type {HTMLInputElement} */ (e.target).checked; refreshViews(); } }), h('span', null, labelText('cameras', 'cameras'))),
      adv(segmented([{ value: 'native', label: 'native' }, { value: 'rectified', label: 'rectified' }], String(settings.get('camera.view', 'native')),
        (v) => { settings.put({ 'camera.view': v }).catch((err) => ctx.bus.emit('toast', { kind: 'error', message: `camera.view: ${err.message}` })); }, 'Camera view: native cylinder image or rectified virtual pinhole')),
      h('span', { class: 'spacer' }),
      stage.on ? ss.tableButton : '',
      stage.on ? h('button', { class: `btn btn-ghost${ts.showControls ? ' active' : ''}`, 'aria-pressed': String(!!ts.showControls), title: 'Point colours, sizes, filters, queries, camera view', onclick: () => { ts.showControls = !ts.showControls; tab.classList.toggle('show-controls', ts.showControls); renderToolbar(); } }, 'More controls') : '',
      h('button', { class: 'btn btn-ghost', title: 'Fit BEV (range: setting player.bev_range_m); also leaves a focused box', onclick: () => fp.fit() }, labelText('fit', 'Fit')),
      h('button', { class: 'btn btn-ghost', title: 'Reset the 3D camera', onclick: () => orbit.reset() }, 'Reset 3D'),
      fp.focusBar,
    );
  }

  async function setQueryMode() {
    renderToolbar();
    renderCamBar();
    if (!bundle) return;
    const b = bundle;
    try { await loadQueryTensors(b); } catch { /* aborted */ }
    if (bundle !== b) return;
    refreshViews();
    bev.requestDraw();
  }

  function renderFilters() {
    clear(filterHost);
    const cols = allColumns().filter((n) => n !== 'x' && n !== 'y');
    filterHost.append(h('span', { class: 'fb-label', title: 'Value-range filters apply to every sensor that has the field (and to the statistics)' }, 'Filters'));
    ts.filters.forEach((/** @type {any} */ f, k) => {
      const num = (/** @type {'min' | 'max'} */ key) => {
        const inp = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', step: 'any', value: f[key] ?? '', placeholder: key, style: 'width:72px', 'aria-label': `${f.field} ${key}` }));
        inp.addEventListener('change', () => { f[key] = inp.value === '' ? null : Number(inp.value); applyFilters(); });
        return inp;
      };
      filterHost.append(h('span', { class: 'player-filter' },
        selectEl(cols.map((n) => ({ value: n, label: n })), f.field, (v) => { f.field = v; applyFilters(); }),
        num('min'), h('span', null, '…'), num('max'),
        h('button', { class: 'btn btn-ghost', title: 'Remove filter', onclick: () => { ts.filters.splice(k, 1); applyFilters(); } }, '×')));
    });
    filterHost.append(h('button', { class: 'btn btn-ghost', onclick: () => { ts.filters.push({ field: cols.includes('rcs') ? 'rcs' : cols[0] || 'z', min: null, max: null }); renderFilters(); } }, '+ filter'));
    const presets = [
      { label: 'moving radar (|v_r_og| > 1)', f: [{ field: 'abs_vr_og', min: 1, max: null }] },
      { label: 'static radar', f: [{ field: 'abs_vr_og', min: null, max: 0.5 }] },
      { label: 'above ground (> 0.3 m)', f: [{ field: 'height_above_ground_m', min: 0.3, max: null }] },
      { label: 'in GT boxes', f: [{ field: 'gt_id', min: 0, max: null }] },
    ];
    filterHost.append(selectEl([{ value: '', label: 'presets…' }, ...presets.map((p, k) => ({ value: String(k), label: p.label }))], '', (v) => {
      if (v === '') return;
      ts.filters = presets[Number(v)].f.map((x) => ({ ...x }));
      applyFilters();
    }));
    const tog = scanToggleState(Array.from(clouds.values()).map((c) => c.header));
    if (tog.show) {
      filterHost.append(h('label', { class: 'field', title: tog.disabled ? `Unavailable: the model scan filter could not be evaluated (${tog.reason})` : `Hide radar points that fail the model's scan filter (filter model_used 1..1). A point kept here ${SCAN_LABEL}.` },
        h('input', { type: 'checkbox', disabled: tog.disabled, checked: isHidingUnused(ts.filters), onchange: (/** @type {Event} */ e) => { ts.filters = hideUnusedWhere(ts.filters, /** @type {HTMLInputElement} */ (e.target).checked); applyFilters(); } }),
        h('span', null, 'hide points the model does not use')));
    }
  }

  function applyFilters() {
    invalidateLayers();
    renderFilters();
    const missing = ts.filters.some((/** @type {any} */ f) => Array.from(clouds.values()).some((c) => (c.header.available || []).includes(f.field) && !(f.field in c.cols)));
    if (missing) ensureColumns();
    else {
      refreshViews();
      renderLegends();
      bev.requestDraw();
    }
    loadStats();
  }

  function renderLegends() {
    clear(legendHost);
    for (const sid of activeSensors()) {
      const L = layerOf(sid);
      if (!L) continue;
      const cl = /** @type {Cloud} */ (clouds.get(sid));
      const unit = cl.header.units[cl.header.columns.indexOf(L.field)] || '';
      const sc = L.scale;
      const head = h('span', { class: 'player-legend-title' }, `${sid}: ${L.field}${unit ? ' [' + unit + ']' : ''}`);
      if (sc.type === 'cat') {
        const devices = (pointSensors().find((/** @type {any} */ s) => s.id === sid) || {}).devices || [];
        legendHost.append(h('div', { class: 'player-legend' }, head, sc.categories.slice(0, 24).map((/** @type {number} */ v) => {
          const [r, g, b] = sc.rgb(v);
          return h('span', { class: 'legend-item' }, h('span', { class: 'legend-swatch', style: `background:rgb(${r},${g},${b})` }), categoryLabel(L.field, v, { classes: meta?.classes, tags: meta?.synthetic_point_tags, devices }));
        })));
      } else {
        const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => { const [r, g, b] = sc.rgb(sc.lo + t * (sc.hi - sc.lo)); return `rgb(${r},${g},${b}) ${t * 100}%`; }).join(',');
        const ticks = legendTicks(sc.lo, sc.hi, 5);
        const lo = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', step: 'any', value: +sc.lo.toPrecision(4), style: 'width:64px', title: 'colour range min' }));
        const hi = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', step: 'any', value: +sc.hi.toPrecision(4), style: 'width:64px', title: 'colour range max' }));
        const setRange = () => { ts.colorRange[sid] = { lo: Number(lo.value), hi: Number(hi.value) }; invalidateLayers(); refreshViews(); renderLegends(); bev.requestDraw(); };
        lo.addEventListener('change', setRange);
        hi.addEventListener('change', setRange);
        legendHost.append(h('div', { class: 'player-legend' }, head, lo,
          h('span', { class: 'player-ramp', style: `background:linear-gradient(90deg,${stops})`, title: ticks.join(' · ') }), hi,
          h('button', { class: 'btn btn-ghost', title: 'automatic range (2nd-98th percentile)', onclick: () => { delete ts.colorRange[sid]; invalidateLayers(); refreshViews(); renderLegends(); bev.requestDraw(); } }, 'auto')));
      }
    }
  }

  /** @param {Node | null} node */
  function showNotice(node) {
    clear(notice);
    notice.hidden = !node;
    if (node) notice.append(node);
    main.hidden = !!node && !clouds.size;
  }

  // ------------------------------------------------------------------ inspector
  /** @param {string} sensor @param {number} i */
  function selectPoint(sensor, i) {
    selPoint = { sensor, i };
    bev.requestDraw();
    refreshViews();
    loadPointInspector();
  }

  let inspectorCtl = /** @type {AbortController | null} */ (null);
  function newInspectorSignal() {
    if (inspectorCtl) inspectorCtl.abort();
    inspectorCtl = new AbortController();
    return inspectorCtl.signal;
  }

  async function loadPointInspector() {
    if (!selPoint || !bundle) return;
    const signal = newInspectorSignal();
    clear(sideHost);
    sideHost.append(loading('Loading point…'));
    try {
      const at = refLidar.address(bundle.run, bundle.seq, bundle.index, selPoint.sensor);
      if (!at) return;
      const r = await apiGet(ctx, `${framePath(at)}/point`, { sensor: at.sensor, i: selPoint.i }, { signal });
      clear(sideHost);
      sideHost.append(pointCard(r));
    } catch (err) {
      if (isAbortError(err)) return;
      clear(sideHost);
      sideHost.append(errorBox(err, () => loadPointInspector()));
    }
  }

  async function loadBoxInspector() {
    if (!bundle) return;
    const s = ctx.store.getState();
    const kind = selectedKind(s, ts.lastPick);   // a click on a TP sets the det and its GT: the kind the user picked decides
    const id = kind === 'gt' ? s.selectedGt : s.selectedDet;
    if (!kind || id === null) {
      const tr = s.selectedTrack !== null ? fp.absentTrackCard(s.selectedTrack) : null;
      if (tr) { if (inspectorCtl) inspectorCtl.abort(); clear(sideHost); sideHost.append(tr); return; }
      renderSideDefault();
      return;
    }
    const signal = newInspectorSignal();
    clear(sideHost);
    sideHost.append(loading('Loading box statistics…'));
    try {
      const r = await apiGet(ctx, `/runs/${enc(bundle.run)}/frames/${enc(bundle.seq)}/${bundle.index}/box`, { kind, id }, { signal });
      clear(sideHost);
      sideHost.append(boxCard(r));
    } catch (err) {
      if (isAbortError(err)) return;
      clear(sideHost);
      sideHost.append(errorBox(err, () => loadBoxInspector()));
    }
  }

  function renderSideDefault() {
    if (inspectorCtl) inspectorCtl.abort();
    clear(sideHost);
    const em = bundle && bundle.frame.ego_motion;
    sideHost.append(card('Inspector', [
      h('p', { class: 'dim' }, 'Click a point (BEV, 3D or camera) for its raw fields, derived quantities and interpretation hints. Click a box for its point statistics and Doppler consistency.'),
      meta ? kv([
        ['run', meta.run], ['schema', meta.schema_version], ['GT', meta.has_gt ? 'yes' : 'no GT in this run'],
        ['sensors', pointSensors().map((/** @type {any} */ s) => `${s.id} (${s.kind})`).join(', ')],
        ['ego motion', em && em.velocity ? `${fmtField(em.velocity[0], 'm/s')}, yaw rate ${fmtField(em.yaw_rate, 'rad/s')} (${em.source || 'frame'})` : 'from ego poses / radar fit (backend)'],
      ]) : null,
      meta && meta.problems && meta.problems.length ? h('div', { class: 'player-warn' }, 'manifest problems: ' + meta.problems.join('; ')) : null,
    ], { kind: 'observation' }));
  }

  /** @param {any[]} hints */
  function hintsBlock(hints) {
    if (!hints || !hints.length) return h('div', { class: 'dim' }, 'No hint rule matches.');
    return h('div', null, hints.map((x) => h('details', { class: 'player-hint' },
      h('summary', null, badge('hint', 'hyp', x.label), ' ', h('b', null, x.title), h('span', { class: 'dim' }, ` · ${x.confidence}`)),
      h('div', null, x.hint),
      h('div', { class: 'player-hint-sub' }, h('b', null, 'Physics: '), x.physics),
      h('div', { class: 'player-hint-sub' }, h('b', null, 'How to distinguish: '), x.distinguish),
      h('div', { class: 'player-hint-sub mono' }, 'evidence: ', Object.entries(x.evidence || {}).map(([k, v]) => `${k}=${fmtField(v)}`).join(', ')),
      h('div', { class: 'player-hint-sub mono' }, 'source: ', x.source, x.section ? ` (${x.section})` : ''))));
  }

  /** @param {any} r */
  function pointCard(r) {
    const rows = (/** @type {any[]} */ list) => kv(list.map((f) => [f.name, h('span', { title: f.description || '' }, fmtField(f.value, f.unit))]));
    const ctxRows = Object.entries(r.context || {}).map(([k, v]) => [k, fmtField(v)]);
    const box = r.gt_box;
    return h('div', null,
      card(`${r.sensor} point #${r.i}`, [
        r.synthetic_tag ? h('div', { class: 'player-warn', title: 'Only in synthetic runs: the simulated ground truth of what produced this point. Use it to check the hints.' }, `synthetic truth: ${r.synthetic_tag.name ?? r.synthetic_tag.code}`) : null,
        h('div', { class: 'section-title' }, 'Raw fields (as loaded)'), rows(r.raw),
        r.debug && r.debug.length ? h('div', null, h('div', { class: 'section-title' }, r.debug_label), rows(r.debug)) : null,   // capture-only radar fields (W40)
      ], { kind: 'observation', subtitle: `LoS from ${r.los_origin}` }),
      card('Derived', [rows(r.derived.filter((/** @type {any} */ f) => f.value !== null)), h('div', { class: 'section-title' }, 'Context'), kv(/** @type {any} */ (ctxRows)),
        h('div', { class: 'dim' }, `ground: ${r.ground}; ego: ${r.ego_motion ? `${fmtField(r.ego_motion.vx, 'm/s')} (${r.ego_motion.source})` : 'unknown'}`)], { kind: 'observation' }),
      card('Box', box ? kv([['GT', `gt ${box.id} ${box.class_name} · track ${box.track_id}`], ['velocity', `${fmtField(box.velocity?.[0])}, ${fmtField(box.velocity?.[1])} m/s`],
        ['', h('button', { class: 'btn btn-ghost', onclick: () => { selPoint = null; ts.lastPick = 'gt'; applyPick(ctx, bundle, { type: 'gt', id: box.id }); } }, 'inspect box')]])
        : h('div', { class: 'dim' }, r.has_gt ? 'not inside any GT box' : 'no GT in this run'), { kind: 'observation', subtitle: r.in_det_box ? `inside a detection (score ${fmtField(r.det_score)})` : '' }),
      card(`Interpretation hints (${r.hints.length})`, hintsBlock(r.hints), { kind: 'hypothesis', subtitle: r.hint_label }),
    );
  }

  /** @param {any} r */
  function boxCard(r) {
    const st = r.stats;
    const sens = Object.entries(st.sensors).map(([sid, s]) => {
      /** @type {Array<[string, any]>} */
      const rows = [['points', s.points]];
      if (s.kind === 'radar') {
        rows.push(['points (raw gate)', s.points_raw_gate], ['RCS max / mean', `${fmtField(s.rcs.max, 'dBsm')} / ${fmtField(s.rcs.mean, 'dBsm')}`],
          ['RCS sum (linear)', fmtField(s.rcs_sum_dbsm, 'dBsm')], ['SNR max', s.snr ? fmtField(s.snr.max, 'dB') : '—'],
          ['v_r_og median / std', `${fmtField(s.vr_og.median, 'm/s')} / ${fmtField(s.vr_og.std, 'm/s')}`], ['static fraction', fmtField(s.static_frac)],
          ['Doppler consistent', s.doppler.consistent_frac === null ? '—' : `${(s.doppler.consistent_frac * 100).toFixed(0)}% (|e| ≤ ${s.doppler.threshold_mps} m/s, median |e| ${fmtField(s.doppler.residual_median_abs_mps, 'm/s')})`],
          ['scans', s.scans], ...scanSummaryRows(s.scan_support));
      } else {
        rows.push(['expected (upper bound)', fmtField(s.expected_upper_bound)], ['observed / expected', fmtField(s.observed_ratio)],
          ['intensity max / mean', `${fmtField(s.intensity.max)} / ${fmtField(s.intensity.mean)}`], ['≥ 250 fraction', fmtField(s.frac_intensity_ge_250)], ['z span', fmtField(s.z_span_m, 'm')]);
      }
      for (const [n, q] of Object.entries(s.radar_attrs || {})) rows.push([`${n} (debug)`, `${fmtField(q.median)} (p10 ${fmtField(q.p10)}, p90 ${fmtField(q.p90)})`]);   // capture-only fields (W40)
      return card(`${sid} (${s.kind})`, [kv(rows), s.kind === 'radar' && s.scan_support ? scanTable(s.scan_support) : null], { kind: 'observation' });
    });
    return h('div', null,
      card(`${st.kind} ${st.id} · ${st.class_name ?? '?'}`, kv([['range', fmtField(st.range_m, 'm')], ['azimuth', fmtField(st.azimuth_deg, 'deg')], ['speed', fmtField(st.speed_mps, 'm/s')],
        ['size', `${fmtField(st.length_m)} × ${fmtField(st.width_m)} × ${fmtField(st.height_m)} m`], ['bottom above ground', fmtField(st.box_bottom_hag_m, 'm')],
        st.score !== null && st.score !== undefined ? ['score', fmtField(st.score)] : ['track', st.track_id]]), { kind: 'observation' }),
      ...sens,
      ...fp.hintCards(r, hintsBlock),
      fp.trackCard(r),
      st.sensors && Object.values(st.sensors).some((/** @type {any} */ x) => x.radar_attrs) ? h('button', { class: 'btn btn-ghost', title: 'Which radar attributes separate false positives from real objects', onclick: () => ctx.navigate('radar_attrs') }, 'Radar attributes tab →') : null,
      h('div', { class: 'dim' }, st.kind === 'gt' ? 'Radar gate: BEV box + 0.5 m, each point moved by -v_box·delta_t (scan time). Doppler e = v_r_og − v_box·u.' : 'Detection: same gates, detection velocity.'),
    );
  }

  // ------------------------------------------------------------------ statistics
  let statsCtl = /** @type {AbortController | null} */ (null);
  /** @type {any} */
  let histChart = null;
  const scatter = new ScatterPlot(h('div'), { height: 280, onPick: (p) => {
    if (!bundle || !ts.stats.sensor) return;
    const frame = refLidar.frameOf(ts.stats.sensor, p.frame);
    if (frame === undefined) return;
    if (frame === bundle.index) selectPoint(ts.stats.sensor, p.i);
    else { pendingSelect = { sensor: ts.stats.sensor, i: p.i, frame }; ctx.store.set({ frame }); }
  } });

  function loadStats() {
    if (statsCtl) statsCtl.abort();   // first: an early return must not leave a request that draws into the cleared host
    if (histChart) { histChart.destroy(); histChart = null; }   // the old chart goes with the cleared host, whatever the new request does
    clear(statsHost);
    if (!bundle || !clouds.size) return;
    const sid = ts.stats.sensor && clouds.has(ts.stats.sensor) ? ts.stats.sensor : clouds.keys().next().value;
    if (!sid) return;
    ts.stats.sensor = sid;
    const cl = /** @type {Cloud} */ (clouds.get(sid));
    const cols = cl.header.columns;
    if (!ts.stats.histField || !cols.includes(ts.stats.histField)) ts.stats.histField = defaultColorField(cl.header.kind, cols);
    if (!cols.includes(ts.stats.x)) ts.stats.x = cols.includes('azimuth_deg') ? 'azimuth_deg' : cols[0];
    if (!cols.includes(ts.stats.y)) ts.stats.y = cl.header.kind === 'radar' ? (cols.includes('radial_velocity') ? 'radial_velocity' : 'radial_velocity_over_ground') : 'intensity';
    const opt = (/** @type {string[]} */ xs) => xs.map((n) => ({ value: n, label: n }));
    const groups = ['none', 'box_class', ...(cols.includes('device_role') ? ['device_role'] : []), ...(cols.includes('synthetic_tag') ? ['synthetic_tag'] : [])];
    if (!groups.includes(ts.stats.group)) ts.stats.group = 'box_class';
    const head = h('div', { class: 'player-stats-head' },
      h('b', null, 'Statistics'),
      selectEl(opt(Array.from(clouds.keys())), sid, (v) => { ts.stats.sensor = v; loadStats(); }, { title: 'sensor' }),
      segmented([{ value: 'frame', label: 'frame' }, { value: 'seq', label: 'sequence', title: 'all frames of the sequence (sampled, max 40)' }], ts.stats.scope, (v) => { ts.stats.scope = v; loadStats(); }, 'Scope'),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'group'), selectEl(opt(groups), ts.stats.group, (v) => { ts.stats.group = v; loadStats(); })),
      selectEl([{ value: '', label: 'scatter presets…' }, ...STATS_PRESETS.filter((p) => p.kind === cl.header.kind).map((p) => ({ value: p.id, label: p.label }))], '', (v) => {
        const p = STATS_PRESETS.find((x) => x.id === v);
        if (!p) return;
        const q = presetQuery(p, sid, cols);
        ts.stats.x = q.x; ts.stats.y = q.y; ts.stats.group = groups.includes(q.group) ? q.group : 'box_class'; ts.stats.curve = !!q.curve;
        loadStats();
      }),
      h('span', { class: 'dim' }, ts.filters.length ? `filters: ${whereParam(ts.filters, cols) || 'none for this sensor'}` : ''));
    const histHead = h('div', { class: 'player-stats-sub' }, h('span', { class: 'fb-label' }, 'histogram'),
      selectEl(opt(cols), ts.stats.histField, (v) => { ts.stats.histField = v; loadStats(); }));
    const histBox = h('div', { class: 'player-chart' });
    const scHead = h('div', { class: 'player-stats-sub' }, h('span', { class: 'fb-label' }, 'scatter x'),
      selectEl(opt(cols), ts.stats.x, (v) => { ts.stats.x = v; loadStats(); }), h('span', { class: 'fb-label' }, 'y'),
      selectEl(opt(cols), ts.stats.y, (v) => { ts.stats.y = v; loadStats(); }),
      h('label', { class: 'field', title: 'static-world Doppler curve per radar (x = azimuth_deg, y = radial_velocity / v_r_og)' }, h('input', { type: 'checkbox', checked: ts.stats.curve, onchange: (/** @type {Event} */ e) => { ts.stats.curve = /** @type {HTMLInputElement} */ (e.target).checked; loadStats(); } }), h('span', null, 'static curve')));
    const scBox = h('div', { class: 'player-chart' });
    statsHost.append(head, h('div', { class: 'player-stats-grid' }, h('div', null, histHead, histBox), h('div', null, scHead, scBox)));
    scBox.append(scatter.root);
    statsCtl = new AbortController();
    const signal = statsCtl.signal;
    const at = refLidar.address(bundle.run, bundle.seq, bundle.index, sid);
    if (!at) return;
    const base = `${framePath(at)}/stats`;
    const where = whereParam(ts.filters, cols);
    const group = ts.stats.group === 'none' ? undefined : ts.stats.group;
    const labelFn = (/** @type {string} */ g) => labelGroup(ts.stats.group, g, sid);
    apiGet(ctx, `${base}/hist`, { sensor: at.sensor, field: ts.stats.histField, bins: ts.stats.bins, group, scope: ts.stats.scope, where: where || undefined }, { signal, cache: false })
      .then((r) => {
        if (signal.aborted) return;
        if (histChart) histChart.destroy();
        const labels = r.counts.map((/** @type {number} */ _, k) => fmtField((r.edges[k] + r.edges[k + 1]) / 2));
        const series = r.groups ? Object.keys(r.groups).sort().map((g, k) => {
          const [cr, cg, cb] = /outside|no GT|NaN/.test(g) ? [140, 140, 140] : categoryRGB(k);
          return { name: labelFn(g), values: r.groups[g], color: `rgb(${cr},${cg},${cb})` };
        }) : [{ name: r.field, values: r.counts }];
        histChart = createChart(histBox, 'bar', { labels, series, stacked: true }, { height: 240, title: `${r.field}${r.unit ? ' [' + r.unit + ']' : ''} · n=${r.n - r.nan} · p50 ${fmtField(r.summary.p50)} · ${r.scope}${r.frames > 1 ? ' (' + r.frames + ' frames)' : ''}` });
      })
      .catch((err) => { if (!isAbortError(err)) histBox.append(errorBox(err)); });
    apiGet(ctx, `${base}/scatter`, { sensor: at.sensor, x: ts.stats.x, y: ts.stats.y, bins: 70, group, scope: ts.stats.scope, where: where || undefined, curve: ts.stats.curve ? 'static' : undefined, max_points: 4000 }, { signal, cache: false })
      .then((r) => scatter.setData(r, labelFn))
      .catch((err) => { if (!isAbortError(err)) scBox.append(errorBox(err)); });
  }

  /** @param {string} group @param {string} g @param {string} sid */
  function labelGroup(group, g, sid) {
    if (group === 'device_role') {
      const devices = (pointSensors().find((/** @type {any} */ s) => s.id === sid) || {}).devices || [];
      return categoryLabel('device_role', Number(g), { devices });
    }
    return g;
  }

  // ------------------------------------------------------------------ boxes table (player_fp_table.js)
  function loadBoxes() {
    if (!bundle || !clouds.size) { clear(boxesHost); return; }
    boxTable.refresh();
  }

  // ------------------------------------------------------------------ store links
  disposers.push(ctx.store.subscribe(() => {
    if (!bundle) return;
    refreshViews();
    const s = ctx.store.getState();
    if (s.selectedGt !== null || s.selectedDet !== null || s.selectedTrack !== null) selPoint = null;
    loadSide();
    ss.sync();
    stage.showSelected();
    if (!stage.belowOff()) loadBoxes();
    fp.sync();
  }, (s) => [s.selectedDet, s.selectedGt, s.selectedTrack]));
  disposers.push(ctx.store.subscribe(() => { if (bundle) { refreshViews(); bev.requestDraw(); fp.refreshFp(); ss.refreshBar(); } }, (s) => [s.filters.showGt, s.filters.showDet, s.filters.minScore, s.filters.classes, s.filters.statuses, s.filters.maxRange, s.filters.search]));
  disposers.push(ctx.store.subscribe(() => { if (bundle && ts.queries !== 'off') { refreshViews(); bev.requestDraw(); } }, (s) => [s.selectedQuery, s.layer]));

  renderToolbar();
  renderSideDefault();

  // Judging labels (label_review.js): one labelled object after the other, started on the page GT quality; else nothing is added
  const caseView = createCaseOpener({ ctx, ss, rendered: () => (bundle && renderedKey === tab.dataset.renderedKey ? renderedKey : ''),
    views: () => ({ bev, orbit, camera: cams.find((c) => c.native && c.native.id === stage.camId) || null, draw: () => { if (bundle) drawNow(bundle); } }) });
  const review = createLabelReview({ ctx, ts, openCase: (c, signal) => { ss.open(); return caseView.openCase(c, signal); },
    ahead: (c) => { ss.readAhead(c).then((/** @type {any} */ at) => { if (at && bundle) loadEarly(at); }).catch(() => {}); }, showEveryBox: ss.showEveryBox, settings: ss.settings });
  if (review) { tab.append(review.bar); tab.classList.add('judging'); }

  return {
    unmount() {
      if (review) review.destroy();
      watcher.dispose();
      disposers.forEach((d) => d());
      if (statsCtl) statsCtl.abort();
      boxTable.destroy();
      fp.destroy();
      if (inspectorCtl) inspectorCtl.abort();
      health.destroy();
      bev.destroy();
      orbit.destroy();
      cams.forEach((c) => c.destroy());
      scatter.destroy();
      if (histChart) histChart.destroy();
    },
  };
}
