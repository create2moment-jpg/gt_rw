// @ts-check
/**
 * Evidence cards built from a FrameBundle and a query slot. Shared by the FP/FN Investigation,
 * Sampling Microscope, Self-attention and Queries tabs. Every builder pushes its cleanup into
 * `bag` (array of functions) so the caller can dispose canvases on re-render.
 *
 * Labelling (design doc section 1): observation = computed value, correlation = statistic over
 * many objects, hypothesis = suggested explanation.
 */
import { h, fmt, fmtVec, isAbortError } from '../core/util.js';
import { dist2d, projectCylindrical } from '../core/geometry.js';
import { className } from '../core/frameIndex.js';
import { palette, layerColor, statusColor, withAlpha } from '../core/colors.js';
import { queryFromTensors } from '../api/data.js';
import { card, empty, kv, badge, errorBox, loading, simpleTable } from './ui.js';
import { createChart } from './charts.js';
import { BevCanvas } from './BevCanvas.js';
import { CameraView } from './CameraView.js';
import { Timeline } from './Timeline.js';
import { frameBevItems, queryTrajectory, pickTooltip } from './scene.js';

/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */
/** @typedef {Array<() => void>} Bag */

const NOT_CAPTURED = 'Not captured at this capture level (needs "standard"/"detailed" tensors).';

/**
 * Per-layer score / displacement / distance-to-GT for a slot.
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{gt?: any | null, bag: Bag, scoreThr: number, layer?: number}} o
 */
export function decoderEvolutionCard(b, slot, o) {
  const q = queryFromTensors(b.tensors, slot, b.model.numLayers);
  if (!q || q.layers[0].score === null) return card('Decoder-layer evolution', empty(NOT_CAPTURED), { kind: 'observation' });
  const pal = palette();
  const L = q.layers.length;
  const scores = q.layers.map((l) => l.score);
  /** @type {(number | null)[]} */
  const disp = [];
  /** @type {(number | null)[]} */
  const dgt = [];
  for (let l = 0; l < L; l++) {
    const c = q.layers[l].center;
    const prev = l === 0 ? q.ref_point : q.layers[l - 1].center;
    disp.push(c && prev ? dist2d(c, prev) : null);
    dgt.push(c && o.gt ? dist2d(c, o.gt.center) : null);
  }
  const host = h('div');
  const chart = createChart(host, 'line', {
    xLabels: q.layers.map((_, l) => `L${l}`),
    series: [{ name: 'score', values: scores, color: pal.accent }],
    right: [
      { name: '|Δ centre| m', values: disp, color: pal.warn },
      ...(o.gt ? [{ name: 'dist to GT m', values: dgt, color: pal.tp, dash: [4, 3] }] : []),
    ],
    yMin: 0, yMax: 1, refLine: o.scoreThr, highlightX: o.layer, fmtRight: (/** @type {number} */ v) => v.toFixed(1),
  }, { height: 150 });
  o.bag.push(() => chart.destroy());
  const rows = q.layers.map((l, i) => [
    h('span', { style: `color:${layerColor(i, pal)}` }, `L${i}`), fmt(l.score), className(b.model.classes, l.cls ?? -1),
    fmtVec(l.center, 1), fmt(disp[i]), o.gt ? fmt(dgt[i]) : '—',
    l.sample_point && q.ref_point ? fmt(dist2d(l.sample_point, q.ref_point)) : '—',
  ]);
  const note = h('div', { class: 'hint' }, `Δ centre at L0 is measured from the reference point. Dashed line = score threshold ${o.scoreThr}. All layers start from the same reference point (no iterative refinement, F-13).`);
  return card('Decoder-layer evolution', [host, simpleTable(['layer', 'score', 'cls', 'centre', '|Δ| m', '→GT m', 'sample↔ref m'], rows, { cls: 'num-right compact' }), note], { kind: 'observation', subtitle: `slot ${slot}` });
}

/**
 * Per-sensor sampled-vector norms per layer (the replacement for cross-attention weights).
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{layer: number, bag: Bag, height?: number}} o
 */
export function sensorContributionCard(b, slot, o) {
  const T = b.tensors;
  const shape = T ? T.shape('q.layer.sensor_norm') : null;
  if (!T || !shape) return card('Sensor contributions', empty(NOT_CAPTURED), { kind: 'observation' });
  const pal = palette();
  const L = shape[0];
  const M = shape[2];
  const maps = b.model.featureMaps.length === M ? b.model.featureMaps : Array.from({ length: M }, (_, i) => ({ id: `map${i}`, sensor: '?', kind: '?' }));
  const camIds = (b.frame.cameras || []).map((/** @type {any} */ c) => c.id);
  const labels = maps.map((m) => m.id);
  const series = [];
  for (let l = 0; l < L; l++) {
    const v = T.sub('q.layer.sensor_norm', l, slot);
    series.push({ name: `L${l}`, values: v ? Array.from(v) : [], color: layerColor(l, pal) });
  }
  const host = h('div');
  const chart = createChart(host, 'bar', { labels, series, fmt: (/** @type {number} */ v) => v.toFixed(2) }, { height: o.height ?? 150 });
  o.bag.push(() => chart.destroy());
  const lay = Math.min(o.layer, L - 1);
  const v = T.sub('q.layer.sensor_norm', lay, slot);
  const valid = T.sub('q.layer.cam_valid', lay, slot);
  let total = 0;
  if (v) for (let i = 0; i < v.length; i++) total += v[i];
  const rows = maps.map((m, i) => {
    const ci = camIds.indexOf(m.sensor);
    const isCam = m.kind === 'camera' && ci >= 0;
    const vis = isCam && valid ? valid[ci] === 1 : null;
    return [
      h('span', { class: 'mono' }, m.id), m.kind,
      v ? fmt(v[i]) : '—',
      v && total > 0 ? h('span', { class: 'bar-cell' }, h('span', { class: 'bar-fill', style: `width:${(100 * v[i]) / total}%;background:${pal.sensors[i % pal.sensors.length]}` }), `${((100 * v[i]) / total).toFixed(1)}%`) : '—',
      isCam ? (vis ? badge('in view', 'tp') : badge('out of view', 'fp', 'Projection invalid: the sampled feature is zero, the embedder still adds a constant vector (F-10)')) : '—',
    ];
  });
  return card('Sensor contributions per layer', [
    host,
    simpleTable(['feature map', 'kind', `norm L${lay}`, 'share of sum', 'camera validity'], rows, { cls: 'compact' }),
    h('div', { class: 'hint' }, 'L2 norm of each feature map’s sampled 512-d vector that enters the fixed (unweighted) sum. There are no cross-attention weights in this model (F-12). Norm share is an observation, not an attribution.'),
  ], { kind: 'observation', subtitle: `slot ${slot}` });
}

/**
 * Mini BEV centred on the query + camera thumbnails with the per-layer sample points.
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{layer: number | null, bag: Bag, store: import('../core/store.js').Store, client: import('../api/client.js').ApiClient,
 *          focus?: {center: number[], size: number[], yaw: number, color: string}[], onPick?: (p: any) => void,
 *          allCameras?: boolean, bevHeight?: number, title?: string}} o
 */
export function samplingCard(b, slot, o) {
  const T = b.tensors;
  if (!T || !T.has('q.layer.sample_point')) {
    return card(o.title || 'Sampling points per layer', empty(NOT_CAPTURED), { kind: 'observation' });
  }
  const pal = palette();
  const L = b.model.numLayers;
  const bevHost = h('div', { class: 'mini-bev', style: `height:${o.bevHeight ?? 280}px` });
  const camHost = h('div', { class: 'cam-grid cam-grid-thumbs' });
  const s = o.store.getState();
  const bev = new BevCanvas(bevHost, {
    onPick: o.onPick,
    tooltip: (p) => pickTooltip(b, p),
    rings: false,
  });
  o.bag.push(() => bev.destroy());
  const context = frameBevItems(b, s, { dim: true, dupLinks: false });
  const focusItems = (o.focus || []).map((f) => /** @type {import('./BevCanvas.js').BevItem} */ ({ kind: 'box', center: f.center, size: f.size, yaw: f.yaw, stroke: f.color, width: 2.5, fill: withAlpha(f.color, 0.08) }));
  bev.setItems([...context, ...focusItems, ...queryTrajectory(b, slot, { layer: o.layer })]);
  const ref = T.sub('q.ref_point', slot);
  const cL = T.sub('q.layer.center', L - 1, slot);
  const centre = cL || ref;
  // centre after first layout
  requestAnimationFrame(() => {
    if (centre) bev.setView({ cx: centre[0], cy: centre[1], scale: 9 }, { silent: true });
  });
  const cams = b.frame.cameras || [];
  const uvShape = T.shape('q.layer.cam_uv');
  let shown = 0;
  cams.forEach((/** @type {any} */ cam, ci) => {
    /** @type {import('./CameraView.js').CamPoint[]} */
    const pts = [];
    let anyValid = false;
    for (let l = 0; l < L; l++) {
      let u = null, v = null, valid = false;
      const uv = uvShape ? T.sub('q.layer.cam_uv', l, slot, ci) : null;
      const vv = T.sub('q.layer.cam_valid', l, slot);
      if (uv) { u = uv[0]; v = uv[1]; valid = vv ? vv[ci] === 1 : true; }
      else {
        const sp = T.sub('q.layer.sample_point', l, slot);
        if (sp) {
          const r = projectCylindrical(sp, cam);
          u = r.u; v = r.v; valid = r.valid;
        }
      }
      if (u === null || v === null) continue;
      anyValid = anyValid || valid;
      const active = o.layer === null || o.layer === l;
      pts.push({ u, v, color: layerColor(l, pal), r: active ? 5 : 3.5, valid, label: `s${l}`, selected: o.layer === l && valid });
    }
    const focusVisible = (o.focus || []).some((f) => projectCylindrical(f.center, cam).valid);
    if (!o.allCameras && !anyValid && !focusVisible) return;
    shown++;
    const cv = new CameraView(camHost, { compact: true });
    o.bag.push(() => cv.destroy());
    cv.setCamera(cam, o.client.artifactUrl(b.run, cam.image), anyValid ? 'sample in view' : 'sample out of view');
    cv.setBoxes((o.focus || []).map((f) => ({ center: f.center, size: f.size, yaw: f.yaw, color: f.color, width: 1.6 })));
    cv.setPoints(pts.filter((p) => p.valid || o.allCameras));
  });
  const validRows = [];
  const vvShape = T.shape('q.layer.cam_valid');
  if (vvShape) {
    for (let l = 0; l < L; l++) {
      const vv = T.sub('q.layer.cam_valid', l, slot);
      validRows.push([h('span', { style: `color:${layerColor(l, pal)}` }, `L${l}`), ...cams.map((_c, ci) => (vv && vv[ci] ? '●' : '·'))]);
    }
  }
  return card(o.title || 'Sampling points per layer', [
    bevHost,
    h('div', { class: 'hint' }, 'Cross = learned/propagated reference point; squares s0..s3 = 3D sampling point per layer (one point per query, F-12); circles c0..c3 = predicted centre per layer. Click the view (or hold Ctrl) and use the wheel to zoom.'),
    vvShape ? simpleTable(['layer', ...cams.map((/** @type {any} */ c) => c.id)], validRows, { cls: 'compact center' }) : null,
    shown ? camHost : empty('Sample point is not inside any camera image at any layer.'),
  ], { kind: 'observation', subtitle: `slot ${slot}` });
}

/**
 * Head-averaged self-attention top-K partners of a slot at one layer.
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{layer: number, onPick?: (p: any) => void}} o
 */
export function attentionCard(b, slot, o) {
  const T = b.tensors;
  const shape = T ? T.shape('q.layer.attn_topk_idx') : null;
  if (!T || !shape) return card('Self-attention top-K', empty(NOT_CAPTURED), { kind: 'observation' });
  const pal = palette();
  const lay = Math.min(o.layer, shape[0] - 1);
  const idx = T.sub('q.layer.attn_topk_idx', lay, slot);
  const w = T.sub('q.layer.attn_topk_w', lay, slot);
  if (!idx || !w) return card('Self-attention top-K', empty('No attention data for this slot'), { kind: 'observation' });
  const me = T.sub('q.layer.center', lay, slot);
  let wmax = 0;
  for (let k = 0; k < w.length; k++) wmax = Math.max(wmax, w[k]);
  const N = b.model.numSlots;
  const rows = [];
  for (let k = 0; k < idx.length; k++) {
    const p = idx[k];
    if (p < 0 || p >= N) continue;
    const det = b.fi.detBySlot.get(p);
    const a = det ? b.fi.detAna.get(det.id) : null;
    const pc = T.sub('q.layer.center', lay, p);
    rows.push(h('tr', {
      class: 'clickable', tabindex: '0',
      onclick: () => o.onPick && o.onPick({ type: 'query', id: p }),
      onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter' && o.onPick) o.onPick({ type: 'query', id: p }); },
    },
    h('td', null, String(k + 1)),
    h('td', { class: 'mono' }, p === slot ? `${p} (self)` : String(p)),
    h('td', null, p < b.model.numLearned ? badge('learned', 'learned') : badge('memory', 'memory')),
    h('td', null, h('span', { class: 'bar-cell' }, h('span', { class: 'bar-fill', style: `width:${(100 * w[k]) / (wmax || 1)}%;background:${pal.accent}` }), fmt(w[k], 3))),
    h('td', { class: 'num' }, fmt(T.at('q.layer.score', lay, p))),
    h('td', null, det ? h('span', { style: `color:${statusColor(a ? a.status : 'BELOW', pal)}` }, `det ${det.id} ${a ? a.status : ''}`) : '—'),
    h('td', { class: 'num' }, me && pc ? fmt(dist2d(me, pc), 1) : '—')));
  }
  return card(`Self-attention top-${idx.length} (L${lay})`, [
    h('table', { class: 'tbl compact' }, h('thead', null, h('tr', null, ['#', 'slot', 'type', 'weight', 'score', 'detection', 'dist m'].map((x) => h('th', null, x)))), h('tbody', null, rows)),
    h('div', { class: 'hint' }, 'Weights are averaged over heads and truncated to the top-K captured; per-head weights are not stored.'),
  ], { kind: 'observation', subtitle: `slot ${slot}` });
}

/**
 * Query origin (learned vs memory, track, misses) and lineage back/forward through frames.
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{bag: Bag, data: import('../api/data.js').DataService, store: import('../core/store.js').Store}} o
 */
export function queryOriginCard(b, slot, o) {
  const T = b.tensors;
  const isMem = slot >= b.model.numLearned;
  const tid = T ? T.at('q.track_id', slot) : null;
  const misses = T ? T.at('q.num_misses', slot) : null;
  const ref = T ? T.sub('q.ref_point', slot) : null;
  const det = b.fi.detBySlot.get(slot);
  const memPos = (b.frame.memory_selected_slots || []).indexOf(slot);
  const lineageHost = h('div', { class: 'lineage' }, loading('Loading lineage…'));
  const tlHost = h('div', { class: 'lineage-tl' });
  const ctl = new AbortController();
  o.bag.push(() => ctl.abort());
  o.data.query(b.run, b.seq, b.index, slot, ctl.signal).then((q) => {
    lineageHost.textContent = '';
    const back = (q.lineage && q.lineage.back) || [];
    const fwd = (q.lineage && q.lineage.forward) || [];
    const chain = [...back.slice().reverse(), { seq_id: b.seq, index: b.index, slot, current: true }, ...fwd];
    const pal = palette();
    const list = h('div', { class: 'chain' });
    const jump = (/** @type {any} */ c) => o.store.set({ frame: c.index, selectedQuery: c.slot, selectedDet: null, selectedTrack: null, selectedGt: null });
    chain.forEach((c, i) => {
      if (i) list.append(h('span', { class: 'chain-arrow' }, '→'));
      const mem = c.slot >= b.model.numLearned;
      list.append(h('button', {
        class: `chain-node ${c.current ? 'current' : ''} ${mem ? 'mem' : 'learned'}`, title: `${c.seq_id} frame ${c.index}, slot ${c.slot} (${mem ? 'memory' : 'learned'})`,
        onclick: () => !c.current && jump(c),
      }, `f${c.index}`, h('small', null, ` s${c.slot}`)));
    });
    lineageHost.append(
      h('div', { class: 'hint' }, back.length ? `Carried for ${back.length} frame(s); origin: ${back.length ? (back[back.length - 1].slot < b.model.numLearned ? 'learned slot ' + back[back.length - 1].slot : 'memory slot ' + back[back.length - 1].slot) + ' @ frame ' + back[back.length - 1].index : ''}.` : 'No earlier lineage: this slot did not come from the previous frame’s memory selection.'),
      list,
    );
    const frames = chain.map((c) => c.index);
    if (frames.length > 1) {
      const lo = Math.min(...frames), hi = Math.max(...frames);
      const all = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
      const tl = new Timeline(tlHost, { height: 34, onSeek: (f) => { const c = chain.find((x) => x.index === f); if (c && !c.current) jump(c); } });
      o.bag.push(() => tl.destroy());
      tl.setFrames(all);
      tl.setCursor(b.index);
      tl.setMarkers(chain.map((c) => ({ frame: c.index, value: 1, color: c.slot >= b.model.numLearned ? pal.memory : pal.learned, title: `slot ${c.slot}` })));
    }
    if (q.layers && !T) {
      lineageHost.append(h('div', { class: 'hint' }, `Per-layer data from the query endpoint: last-layer score ${fmt(q.layers[q.layers.length - 1]?.score)}.`));
    }
  }).catch((err) => {
    if (isAbortError(err)) return;
    lineageHost.textContent = '';
    lineageHost.append(errorBox(err));
  });
  return card('Query origin & lineage', [
    kv([
      ['slot', h('span', null, String(slot), ' ', isMem ? badge('memory', 'memory') : badge('learned', 'learned'))],
      ['range', isMem ? `[${b.model.numLearned}, ${b.model.numSlots}) memory/tracked` : `[0, ${b.model.numLearned}) learned (fixed reference point)`],
      ['track id', tid === null ? '—' : tid < 0 ? 'inactive (−1)' : String(tid)],
      ['misses', misses ?? '—'],
      ['reference point', fmtVec(ref, 2)],
      ['decoded as', det ? `detection ${det.id} (score ${fmt(det.score)})` : 'not in the decoded top-K'],
      ['kept in memory', memPos >= 0 ? `yes → memory slot ${b.model.numLearned + memPos} next frame` : 'no (not in top-256 selection)'],
    ]),
    lineageHost, tlHost,
  ], { kind: 'observation' });
}
