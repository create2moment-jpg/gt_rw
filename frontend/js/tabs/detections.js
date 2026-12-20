// @ts-check
/**
 * Detections: BEV (zoom/pan, GT vs predictions, TP/FP/FN colouring, filters) + the five camera
 * views with projected boxes + a virtualised table of detections and GT.
 */
import { h, clear, fmt } from '../core/util.js';
import { egoDistance } from '../core/geometry.js';
import { className } from '../core/frameIndex.js';
import { palette } from '../core/colors.js';
import { BevCanvas } from '../components/BevCanvas.js';
import { CameraView } from '../components/CameraView.js';
import { DataTable } from '../components/DataTable.js';
import { legend, segmented } from '../components/ui.js';
import { frameBevItems, frameCameraBoxes, pickTooltip, visibleObjects, bevFeatureMaps, featureMapUnderlay, auxDetections, auxBevItems, auxCameraItems } from '../components/scene.js';
import { watchFrame, stateOverlay, applyPick, filterBar } from './_shared.js';
import { surroundLayout, hasSurround, LAYOUT_OPTIONS, gridStyle, cellStyle, missingText } from './surround_logic.js';
import { labelText } from '../core/labels.js';
import { createSplit } from '../components/SplitPane.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('detections');
  ts.fm = ts.fm ?? 'off';
  ts.labels = ts.labels ?? false;
  ts.follow = ts.follow ?? true;
  ts.aux = ts.aux ?? true;
  ts.layout = ts.layout ?? 'list';   // camera layout: list (normal) | ring | strip (surround_logic.js; only with tv_* cameras)
  const pal = palette();
  /** @type {FrameBundle | null} */
  let bundle = null;

  const fb = filterBar(ctx, []);
  const toolbarHost = h('div', { class: 'tab-toolbar' });
  const bevHost = h('div', { class: 'bev-host' });
  const camHost = h('div', { class: 'cam-grid' });
  const tableHost = h('div', { class: 'table-host' });
  const legendEl = legend([
    { label: 'TP', color: pal.tp }, { label: 'FP', color: pal.fp }, { label: 'below thr', color: pal.below },
    { label: 'GT', color: pal.gt, shape: 'outline' }, { label: 'FN (GT)', color: pal.fn, shape: 'outline' }, { label: 'duplicate pair', color: pal.warn, shape: 'outline' },
  ]);
  const main = h('div', { class: 'det-main' });
  const detBev = h('div', { class: 'det-bev panel' }, bevHost);
  const detCams = h('div', { class: 'det-cams panel' }, camHost);
  // Layouts add-on: with layouts on, the BEV and the camera column sit in a split saved in the layout (ctx.layout('detections')); off: the old grid
  const lay = ctx.layout ? ctx.layout('detections') : null;
  if (lay && lay.enabled) {
    const split = createSplit({ first: detBev, second: detCams, direction: 'row', fraction: lay.split('main', 0.625), defaultFraction: 0.625, min: 0.25, max: 0.85,
      label: 'BEV and cameras: resize', onCommit: (f) => lay.setSplit('main', f) });
    main.classList.add('det-split');
    main.append(split.el);
  } else main.append(detBev, detCams);
  const tableBox = h('div', { class: 'det-table panel' }, tableHost);
  const body = h('div', { class: 'tab-body' });
  if (lay && lay.enabled) {   // views (BEV + cameras) above, the table below: a height split ``rows``
    const rows = createSplit({ first: main, second: tableBox, direction: 'vertical', fraction: lay.split('rows', 0.63), defaultFraction: 0.63, min: 0.2, max: 0.85,
      label: 'Views and table: resize height', onCommit: (f) => lay.setSplit('rows', f) });
    body.classList.add('det-rows');
    body.append(rows.el);
  } else body.append(main, tableBox);
  const tab = h('div', { class: 'tab detections' }, h('div', { class: 'tab-head' }, fb.root), toolbarHost, body);
  root.append(tab);
  const overlay = stateOverlay(body, () => watcher.reload());

  /** @type {((ctx: CanvasRenderingContext2D, bev: BevCanvas) => void) | undefined} */
  let underlay;
  const bev = new BevCanvas(bevHost, {
    onPick: (p) => applyPick(ctx, bundle, p),
    tooltip: (p) => (bundle ? pickTooltip(bundle, p) : null),
    underlay: (c, bv) => underlay && underlay(c, bv),
    onViewChange: (v) => { ts.view = v; },
    ariaLabel: 'Detections bird’s-eye view',
  });
  if (ts.view) bev.setView(ts.view, { silent: true });

  /** @type {CameraView[]} */
  let cams = [];
  /** Identifies what buildCams made: the camera count, and with a surround layout also the layout and the ids. @param {FrameBundle} b */
  const camKey = (b) => {
    const frameCams = b.frame.cameras || [];
    const sl = surroundLayout(frameCams, ts.layout);
    return sl.layout === 'list' ? String(frameCams.length) : `${sl.layout}|${frameCams.map((/** @type {any} */ c) => c.id).join(',')}`;
  };
  let builtKey = '';
  const buildCams = () => {
    cams.forEach((c) => c.destroy());
    cams = [];
    clear(camHost);
    if (!bundle) return;
    const frameCams = bundle.frame.cameras || [];
    const sl = surroundLayout(frameCams, ts.layout);   // 'list' (no cells) unless the frame has tv_* cameras and a surround layout is chosen
    builtKey = camKey(bundle);
    const surround = sl.layout !== 'list';
    camHost.classList.toggle('cam-grid-surround', surround);
    main.classList.toggle('det-surround', surround);
    if (surround) camHost.setAttribute('style', gridStyle(sl)); else camHost.removeAttribute('style');
    for (const cam of frameCams) {
      const cell = sl.cells.find((c) => c.id === cam.id);
      const cv = new CameraView(camHost, {
        compact: !surround && ts.focusCam && ts.focusCam !== cam.id,
        onPick: (p) => applyPick(ctx, bundle, p),
        onClickTitle: surround ? undefined : () => {
          ts.focusCam = ts.focusCam === cam.id ? null : cam.id;
          buildCams();
          refresh();
        },
      });
      if (cell) cv.root.setAttribute('style', cellStyle(cell));
      if (!surround && ts.focusCam === cam.id) cv.root.classList.add('cam-focus');
      cams.push(cv);
    }
  };

  /** @type {DataTable<any>} */
  const table = new DataTable(tableHost, {
    columns: [
      { key: 'kind', label: 'kind', width: 46 },
      { key: 'id', label: 'id', width: 48, align: 'right' },
      { key: 'clsName', label: 'class', width: 90 },
      { key: 'score', label: 'score', width: 60, align: 'right', format: (v) => fmt(v) },
      { key: 'status', label: 'status', width: 70, render: (r) => h('span', { class: `st st-${String(r.status).toLowerCase()}` }, r.status) },
      { key: 'range', label: 'range m', width: 70, align: 'right', format: (v) => fmt(v, 1) },
      { key: 'dist', label: 'Δ m', width: 60, align: 'right', format: (v) => fmt(v), title: 'distance to matched / nearest object' },
      { key: 'iou', label: 'IoU', width: 54, align: 'right', format: (v) => fmt(v) },
      { key: 'slot', label: 'slot', width: 60, align: 'right' },
      { key: 'type', label: 'type', width: 70 },
      { key: 'track', label: 'track', width: 60, align: 'right' },
      { key: 'hyps', label: 'hypotheses', width: 'minmax(120px, 1fr)', value: (r) => r.hyps.join(' '), sortable: false },
    ],
    getId: (r) => r.key,
    onSelect: (r) => r && applyPick(ctx, bundle, { type: r.kind === 'gt' ? 'gt' : 'det', id: r.id }),
    rowClass: (r) => `row-${String(r.status).toLowerCase()}`,
    sort: { key: 'score', dir: -1 },
    searchPlaceholder: 'quick filter rows…',
    ariaLabel: 'Detections and ground truth',
  });

  const renderToolbar = () => {
    clear(toolbarHost);
    const fmNames = bundle ? (bundle.tensors ? bevFeatureMaps(bundle) : bundle.model.featureMaps.filter((f) => f.kind === 'bev').map((f) => `fm.${f.id}`)) : [];
    toolbarHost.append(
      legendEl,
      h('span', { class: 'spacer' }),
      h('label', { class: 'field' }, h('input', { type: 'checkbox', checked: ts.labels, onchange: (/** @type {Event} */ e) => { ts.labels = /** @type {HTMLInputElement} */ (e.target).checked; refresh(); } }), h('span', null, 'ids')),
      bundle && auxDetections(bundle.frame).length ? h('label', { class: 'field', title: 'Auxiliary-head outputs (aux_detections: camera focal 2D boxes, radar BEV boxes). Display only, not matched.' },
        h('input', { type: 'checkbox', checked: ts.aux, onchange: (/** @type {Event} */ e) => { ts.aux = /** @type {HTMLInputElement} */ (e.target).checked; refresh(); } }),
        h('span', { style: `color:${pal.aux}` }, `aux heads (${auxDetections(bundle.frame).length})`)) : '',
      h('label', { class: 'field', title: 'Centre the BEV on the selected object' }, h('input', { type: 'checkbox', checked: ts.follow, onchange: (/** @type {Event} */ e) => { ts.follow = /** @type {HTMLInputElement} */ (e.target).checked; } }), h('span', null, 'follow')),
      fmNames.length ? h('span', { class: 'field' }, h('span', { class: 'fb-label' }, 'BEV map'),
        segmented([{ value: 'off', label: 'off' }, ...fmNames.map((n) => ({ value: n, label: n.slice(3), title: 'channel-L2-norm map (rows = x, cols = y, per manifest fm_layout)' }))], ts.fm, (v) => { ts.fm = v; renderToolbar(); refresh(); ensureTensors(); }, 'Feature map underlay')) : null,
      bundle && hasSurround(bundle.frame.cameras) ? surroundToggle(bundle) : null,
      h('button', { class: 'btn btn-ghost', title: 'Fit BEV (double-click / 0)', onclick: () => bev.fit() }, 'Fit'),
    );
  };

  /** Camera layout switch; only for frames with tv_* cameras (a run without them gets no control and no change). @param {FrameBundle} b */
  const surroundToggle = (b) => {
    const miss = missingText(surroundLayout(b.frame.cameras, ts.layout === 'list' ? 'ring' : ts.layout));
    return h('span', { class: 'field', title: miss || null },
      h('span', { class: 'fb-label' }, labelText('surround', 'cameras')),
      segmented(LAYOUT_OPTIONS, ts.layout, (v) => { ts.layout = v; renderToolbar(); buildCams(); refresh(); }, 'Camera layout'),
      miss ? h('span', { class: 'dim' }, miss) : null);
  };

  let lastTableKey = '';
  const refresh = () => {
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const vis = visibleObjects(b, s);
    underlay = ts.fm !== 'off' ? featureMapUnderlay(b, ts.fm) : undefined;
    const showAux = ts.aux && auxDetections(b.frame).length > 0;
    bev.setItems([...(showAux ? auxBevItems(b) : []), ...frameBevItems(b, s, { ...vis, labels: ts.labels })]);
    bev.setHud(`${s.seq} · frame ${s.frame} · TP ${b.fi.counts.tp} FP ${b.fi.counts.fp} FN ${b.fi.counts.fn} · shown ${vis.dets.length} det / ${vis.gts.length} gt`);
    const boxes = frameCameraBoxes(b, s, vis);
    const frameCams = b.frame.cameras || [];
    if (cams.length !== frameCams.length) buildCams();
    cams.forEach((cv, i) => {
      const cam = frameCams[i];
      cv.setCamera(cam, ctx.client.artifactUrl(b.run, cam.image));
      const aux = showAux ? auxCameraItems(b, cam.id) : { rects: [], boxes: [] };
      cv.setBoxes([...aux.boxes, ...boxes]);
      cv.setRects(aux.rects);
    });
    const tableKey = `${b.run}/${b.seq}/${b.index}/${JSON.stringify(s.filters)}`;
    if (tableKey !== lastTableKey) {
      lastTableKey = tableKey;
      table.setRows(tableRows(b, vis));
    }
    const selKey = s.selectedDet !== null ? `det:${s.selectedDet}` : s.selectedGt !== null ? `gt:${s.selectedGt}` : null;
    table.setSelected(selKey);
  };

  const followSelection = () => {
    if (!bundle || !ts.follow) return;
    const s = ctx.store.getState();
    const obj = s.selectedDet !== null ? bundle.fi.detById.get(s.selectedDet) : s.selectedGt !== null ? bundle.fi.gtById.get(s.selectedGt) : null;
    if (!obj) return;
    const bd = bev.bounds();
    const m = 8;
    if (obj.center[0] < bd.xmin + m || obj.center[0] > bd.xmax - m || obj.center[1] < bd.ymin + m || obj.center[1] > bd.ymax - m) bev.centerOn(obj.center[0], obj.center[1]);
  };

  /** @type {string | null} */
  let fmLoading = null;
  const ensureTensors = () => {
    const b = bundle;
    if (!b || b.tensors || ts.fm === 'off') return;
    const key = `${b.run}/${b.seq}/${b.index}`;
    if (fmLoading === key) return;
    fmLoading = key;
    ctx.data.tensors(b.run, b.seq, b.index).then((T) => {
      fmLoading = null;
      if (bundle === b && T) {
        bundle = { ...b, tensors: T };
        refresh();
      }
    }).catch(() => { fmLoading = null; });
  };
  const watcher = watchFrame(ctx, (b) => {
    const needCams = !bundle || builtKey !== camKey(b);
    bundle = b;
    fb.setClasses(b.model.classes);
    fb.setProfile(b.model.profile);
    if (needCams) buildCams();
    renderToolbar();
    refresh();
    followSelection();
    // Feature-map underlays need the tensor blob; fetch only when an underlay is enabled.
    ensureTensors();
  }, { tensors: false, onState: (st, err) => overlay.set(st, err) });

  const unsub = ctx.store.subscribe(() => {
    refresh();
    followSelection();
  }, (s) => [s.selectedDet, s.selectedGt, s.selectedQuery, s.filters]);

  return {
    unmount() {
      watcher.dispose();
      unsub();
      fb.dispose();
      bev.destroy();
      cams.forEach((c) => c.destroy());
      table.destroy();
    },
  };
}

/**
 * @param {FrameBundle} b
 * @param {{dets: any[], gts: any[]}} vis
 */
function tableRows(b, vis) {
  const rows = [];
  for (const d of vis.dets) {
    const a = b.fi.detAna.get(d.id);
    rows.push({
      key: `det:${d.id}`, kind: 'det', id: d.id, clsName: className(b.model.classes, d.cls), score: d.score,
      status: a ? a.status : '?', range: egoDistance(d.center), dist: a ? a.dist : null, iou: a ? a.iou_bev : null,
      slot: d.query, type: b.model.kindOf(d.query) ?? '—', track: d.track_id,
      hyps: a && a.hypotheses ? a.hypotheses.map((/** @type {any} */ x) => x.code) : [],
    });
  }
  for (const g of vis.gts) {
    const a = b.fi.gtAna.get(g.id);
    rows.push({
      key: `gt:${g.id}`, kind: 'gt', id: g.id, clsName: className(b.model.classes, g.cls), score: null,
      status: a ? a.status : g.ignore ? 'IGNORED' : '?', range: egoDistance(g.center), dist: a ? a.nearest_det_dist : null, iou: null,
      slot: null, type: g.manual ? 'manual' : 'auto', track: g.track_id, hyps: [],
    });
  }
  return rows;
}
