// @ts-check
/**
 * Sampling Microscope: one query x layer. BEV with the reference point, per-layer sampling points
 * and predicted boxes; all camera views with the projected sample point (validity per camera);
 * validity matrix; per-sensor contribution bars; lidar stride-4 vs stride-32 comparison.
 * The model samples ONE point per query per layer (F-12), so the microscope walks the layers.
 */
import { h, clear, fmt } from '../core/util.js';
import { palette, layerColor } from '../core/colors.js';
import { card, empty, segmented, badge } from '../components/ui.js';
import { createChart } from '../components/charts.js';
import { samplingCard, sensorContributionCard, decoderEvolutionCard } from '../components/evidence.js';
import { watchFrame, stateOverlay, applyPick, slotBadge } from './_shared.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const ts = ctx.tabState('microscope');
  ts.layerMode = ts.layerMode ?? 'selected';
  ts.allCams = ts.allCams ?? true;
  /** @type {FrameBundle | null} */
  let bundle = null;
  /** @type {Array<() => void>} */
  let bag = [];
  const toolbar = h('div', { class: 'tab-toolbar' });
  const content = h('div', { class: 'micro-grid' });
  const body = h('div', { class: 'tab-body tab-scroll' }, content);
  root.append(h('div', { class: 'tab microscope' }, toolbar, body));
  const overlay = stateOverlay(body, () => watcher.reload());

  const renderToolbar = () => {
    clear(toolbar);
    const s = ctx.store.getState();
    const slotInput = /** @type {HTMLInputElement} */ (h('input', { type: 'number', class: 'num', min: '0', step: '1', value: s.selectedQuery ?? '', style: 'width:80px', 'aria-label': 'Query slot', placeholder: 'slot' }));
    slotInput.addEventListener('change', () => {
      const v = Number(slotInput.value);
      if (Number.isInteger(v) && v >= 0 && bundle && v < bundle.model.numSlots) applyPick(ctx, bundle, { type: 'query', id: v });
    });
    toolbar.append(
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'slot'), slotInput),
      s.selectedQuery !== null && bundle ? slotBadge(s.selectedQuery, bundle.model.numLearned) : null,
      h('span', { class: 'fb-label' }, 'layers'),
      segmented([{ value: 'selected', label: `L${s.layer} only ([ ])` }, { value: 'all', label: 'all layers' }], ts.layerMode, (v) => { ts.layerMode = v; renderToolbar(); render(); }, 'Layer display'),
      h('label', { class: 'field' }, h('input', { type: 'checkbox', checked: ts.allCams, onchange: (/** @type {Event} */ e) => { ts.allCams = /** @type {HTMLInputElement} */ (e.target).checked; render(); } }), h('span', null, 'show all cameras')),
      h('span', { class: 'spacer' }),
      h('span', { class: 'hint' }, 'One sampling point per query per layer; out-of-view cameras still add a constant vector (F-10).'),
    );
  };

  const render = () => {
    bag.forEach((f) => f());
    bag = [];
    clear(content);
    if (!bundle) return;
    const b = bundle;
    const s = ctx.store.getState();
    const slot = s.selectedQuery;
    if (slot === null) {
      content.append(empty('No query selected', 'Select a detection or query anywhere, or type a slot number above.'));
      return;
    }
    if (!b.tensors) {
      content.append(empty('Query tensors not captured for this frame', b.tensorError || 'Needs capture level "detailed".'));
      return;
    }
    const pal = palette();
    const T = b.tensors;
    const L = b.model.numLayers;
    const onPick = (/** @type {any} */ p) => applyPick(ctx, b, p);
    const det = b.fi.detBySlot.get(slot);
    const focus = [];
    if (det) {
      const a = b.fi.detAna.get(det.id);
      focus.push({ center: det.center, size: det.size, yaw: det.yaw, color: a && a.status === 'TP' ? pal.tp : a && a.status === 'FP' ? pal.fp : pal.below });
      if (a && a.gt_id !== null && a.gt_id !== undefined) {
        const g = b.fi.gtById.get(a.gt_id);
        if (g) focus.push({ center: g.center, size: g.size, yaw: g.yaw, color: pal.gt });
      }
    }
    const layer = ts.layerMode === 'all' ? null : s.layer;
    content.append(h('div', { class: 'micro-main' }, samplingCard(b, slot, {
      layer, bag, store: ctx.store, client: ctx.client, focus, onPick, allCameras: ts.allCams, bevHeight: 380,
      title: `Slot ${slot}${det ? ` → det ${det.id}` : ''} · ${layer === null ? 'all layers' : 'layer L' + layer}`,
    })));

    // validity heat (layers x cameras)
    const cams = b.frame.cameras || [];
    const vShape = T.shape('q.layer.cam_valid');
    if (vShape) {
      const vals = [];
      for (let l = 0; l < L; l++) {
        const v = T.sub('q.layer.cam_valid', l, slot);
        for (let c = 0; c < cams.length; c++) vals.push(v ? v[c] : NaN);
      }
      const host = h('div');
      const n = vals.filter((x) => x === 1).length;
      content.append(card('Projection validity (layer x camera)', [host,
        h('div', { class: 'hint' }, `Valid in ${n} of ${L * cams.length} layer-camera pairs. Valid iff z > 0.5 m in the camera frame and the cylindrical projection lands inside the image.`)], { kind: 'observation' }));
      const c = createChart(host, 'heat', {
        rows: L, cols: cams.length, values: vals, vmin: 0, vmax: 1,
        color: (/** @type {number} */ t) => (t >= 0.5 ? pal.tp : pal.grid),
        rowLabels: Array.from({ length: L }, (_, l) => `L${l}`), colLabels: cams.map((/** @type {any} */ x) => x.id),
        tip: (/** @type {number} */ r, /** @type {number} */ cc, /** @type {number} */ v) => `L${r} ${cams[cc].id}: ${v === 1 ? 'valid' : 'invalid'}`,
      }, { height: 26 * L + 24 });
      bag.push(() => c.destroy());
    }
    content.append(sensorContributionCard(b, slot, { layer: s.layer, bag, height: 170 }));

    // lidar level comparison
    const nShape = T.shape('q.layer.sensor_norm');
    if (nShape) {
      const maps = b.model.featureMaps;
      const lidar = maps.map((m, i) => ({ m, i })).filter((x) => x.m.kind === 'bev' || x.m.sensor === 'lidar');
      if (lidar.length) {
        const host = h('div');
        content.append(card('Lidar levels per layer', [host, h('div', { class: 'hint' }, 'Sampled-vector norm per lidar BEV level (strides differ: fine vs coarse context).')], { kind: 'observation' }));
        const c = createChart(host, 'line', {
          xLabels: Array.from({ length: L }, (_, l) => `L${l}`),
          series: lidar.map((x, k) => ({
            name: x.m.id, color: pal.sensors[(x.i) % pal.sensors.length], dash: k ? [4, 3] : undefined,
            values: Array.from({ length: L }, (_, l) => { const v = T.sub('q.layer.sensor_norm', l, slot); return v ? v[x.i] : null; }),
          })),
          highlightX: s.layer,
        }, { height: 140 });
        bag.push(() => c.destroy());
      }
    }
    content.append(decoderEvolutionCard(b, slot, { gt: null, bag, scoreThr: s.filters.scoreThr, layer: s.layer }));

    // per-layer sample point table
    const rows = [];
    for (let l = 0; l < L; l++) {
      const sp = T.sub('q.layer.sample_point', l, slot);
      const v = T.sub('q.layer.cam_valid', l, slot);
      const uv = T.sub('q.layer.cam_uv', l, slot);
      rows.push(h('tr', { class: l === s.layer ? 'row-active' : '' },
        h('td', { style: `color:${layerColor(l, pal)}` }, `L${l}`),
        h('td', { class: 'mono' }, sp ? `${fmt(sp[0], 1)}, ${fmt(sp[1], 1)}, ${fmt(sp[2], 1)}` : '—'),
        ...cams.map((/** @type {any} */ _c, ci) => h('td', { class: 'mono' }, v && v[ci] ? (uv ? `${uv[ci * 2].toFixed(0)},${uv[ci * 2 + 1].toFixed(0)}` : 'valid') : h('span', { class: 'dim' }, 'out')))));
    }
    content.append(card('Sample point per layer', h('table', { class: 'tbl compact' },
      h('thead', null, h('tr', null, h('th', null, 'layer'), h('th', null, 'xyz (ego, m)'), ...cams.map((/** @type {any} */ c) => h('th', null, `${c.id} u,v`)))),
      h('tbody', null, rows)), { kind: 'observation', subtitle: det ? '' : 'slot not decoded in the top-K' }));
    if (!det) content.prepend(h('div', { class: 'note' }, badge('note', 'warn'), ` Slot ${slot} is not among this frame's decoded detections.`));
  };

  const watcher = watchFrame(ctx, (b) => {
    bundle = b;
    renderToolbar();
    render();
  }, { tensors: true, onState: (st, err) => overlay.set(st, err) });
  const unsub = ctx.store.subscribe(() => { renderToolbar(); render(); }, (s) => [s.selectedQuery, s.layer]);
  return {
    unmount() {
      watcher.dispose();
      unsub();
      bag.forEach((f) => f());
    },
  };
}
