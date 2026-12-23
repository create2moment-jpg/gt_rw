// @ts-check
/**
 * Sampling Microscope: one query x layer. BEV with the reference point, per-layer sampling points
 * and predicted boxes; all camera views with the projected sample point (validity per camera);
 * validity matrix; per-sensor contribution bars; lidar stride-4 vs stride-32 comparison.
 * P sampling points per query and layer come from the tensor rank rules (P = 1 for 1.0 bundles).
 */
import { h, clear, fmt } from '../core/util.js';
import { palette, layerColor, withAlpha } from '../core/colors.js';
import { card, empty, segmented, badge, noteBadge } from '../components/ui.js';
import { noteFor, perPoint, reducePoints, samplingPoints } from '../core/profile.js';
import { createChart } from '../components/charts.js';
import { samplingCard, sensorContributionCard, decoderEvolutionCard } from '../components/evidence.js';
import { watchFrame, stateOverlay, nextEmpty, applyPick, slotBadge } from './_shared.js';
import { patchPanelCard, patchesRelevant } from './ext/patches.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */

/**
 * Toolbar hint from the profile: number of sampling points and the out-of-view note if present.
 * @param {FrameBundle} b
 */
function microscopeHint(b) {
  const P = samplingPoints(b.tensors, b.model.profile);
  const note = noteFor(b.model.profile, 'microscope.validity');
  return h('span', { class: 'hint' }, P > 1 ? `${P} sampling points per query per layer.` : 'One sampling point per query per layer.',
    note ? h('span', null, ' ', noteBadge(note)) : null);
}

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
  const overlay = stateOverlay(body, () => watcher.reload(), () => nextEmpty(ctx, 'capture'));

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
      s.selectedQuery !== null && bundle ? slotBadge(s.selectedQuery, bundle.model.profile) : '',
      h('span', { class: 'fb-label' }, 'layers'),
      segmented([{ value: 'selected', label: `L${s.layer} only ([ ])` }, { value: 'all', label: 'all layers' }], ts.layerMode, (v) => { ts.layerMode = v; renderToolbar(); render(); }, 'Layer display'),
      h('label', { class: 'field' }, h('input', { type: 'checkbox', checked: ts.allCams, onchange: (/** @type {Event} */ e) => { ts.allCams = /** @type {HTMLInputElement} */ (e.target).checked; render(); } }), h('span', null, 'show all cameras')),
      h('span', { class: 'spacer' }),
      bundle ? microscopeHint(bundle) : '',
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
    if (patchesRelevant(b)) content.append(patchPanelCard(ctx, b, slot, s.layer)); // W23 feature patches

    // validity heat (layers x cameras)
    const cams = b.frame.cameras || [];
    const vShape = T.shape('q.layer.cam_valid');
    const P = samplingPoints(T, b.model.profile);
    if (vShape) {
      // Per-point validity (rank rules); the heat shows the share of the P points valid per layer x camera.
      const vals = [];
      for (let l = 0; l < L; l++) {
        const vp = perPoint(T, 'q.layer.cam_valid', l, slot);
        for (let c = 0; c < cams.length; c++) vals.push(vp ? vp.filter((x) => x[c] === 1).length / vp.length : NaN);
      }
      const host = h('div');
      const n = vals.filter((x) => x > 0).length;
      const vNote = noteFor(b.model.profile, 'microscope.validity');
      content.append(card(`Projection validity (layer x camera${P > 1 ? `, share of ${P} points` : ''})`, [host,
        h('div', { class: 'hint' }, `${P > 1 ? 'At least one point valid' : 'Valid'} in ${n} of ${L * cams.length} layer-camera pairs. Valid iff z > 0.5 m in the camera frame and the cylindrical projection lands inside the image.`,
          vNote ? h('span', null, ' ', noteBadge(vNote), ` ${vNote.text}`) : null)], { kind: 'observation' }));
      const c = createChart(host, 'heat', {
        rows: L, cols: cams.length, values: vals, vmin: 0, vmax: 1,
        color: (/** @type {number} */ t) => (P > 1 ? (t > 0 ? withAlpha(pal.tp, 0.25 + 0.75 * t) : pal.grid) : t >= 0.5 ? pal.tp : pal.grid),
        showValues: P > 1, fmt: (/** @type {number} */ v) => `${Math.round(v * P)}/${P}`,
        rowLabels: Array.from({ length: L }, (_, l) => `L${l}`), colLabels: cams.map((/** @type {any} */ x) => x.id),
        tip: (/** @type {number} */ r, /** @type {number} */ cc, /** @type {number} */ v) => `L${r} ${cams[cc].id}: ${P > 1 ? `${Math.round(v * P)} of ${P} points valid` : v === 1 ? 'valid' : 'invalid'}`,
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
            values: Array.from({ length: L }, (_, l) => { const v = reducePoints(perPoint(T, 'q.layer.sensor_norm', l, slot), 'mean'); return v ? v[x.i] : null; }),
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
      const sps = perPoint(T, 'q.layer.sample_point', l, slot) || [];
      const vs = perPoint(T, 'q.layer.cam_valid', l, slot) || [];
      const uvs = perPoint(T, 'q.layer.cam_uv', l, slot) || [];
      const n = Math.max(1, sps.length);
      for (let p = 0; p < n; p++) {
        const sp = sps[p], v = vs[p], uv = uvs[p];
        rows.push(h('tr', { class: l === s.layer ? 'row-active' : '' },
          h('td', { style: `color:${layerColor(l, pal)}` }, n > 1 ? `L${l}.${p}` : `L${l}`),
          h('td', { class: 'mono' }, sp ? `${fmt(sp[0], 1)}, ${fmt(sp[1], 1)}, ${fmt(sp[2], 1)}` : '—'),
          ...cams.map((/** @type {any} */ _c, ci) => h('td', { class: 'mono' }, v && v[ci] ? (uv ? `${uv[ci * 2].toFixed(0)},${uv[ci * 2 + 1].toFixed(0)}` : 'valid') : h('span', { class: 'dim' }, 'out')))));
      }
    }
    content.append(card(P > 1 ? `Sample points per layer (${P} per query)` : 'Sample point per layer', h('table', { class: 'tbl compact' },
      h('thead', null, h('tr', null, h('th', null, P > 1 ? 'layer.point' : 'layer'), h('th', null, 'xyz (ego, m)'), ...cams.map((/** @type {any} */ c) => h('th', null, `${c.id} u,v`)))),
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
