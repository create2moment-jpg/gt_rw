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
import { palette, layerColor, statusColor, withAlpha, slotColor } from '../core/colors.js';
import { queryFromTensors } from '../api/data.js';
import { groupOfSlot, groupRangeText, hasLineage, memorySlot, noteFor, perPoint, pointAxis, reducePoints, samplingPoints, sensorView } from '../core/profile.js';
import { card, empty, kv, badge, errorBox, loading, simpleTable, noteBadge, slotKindBadge } from './ui.js';
import { createChart } from './charts.js';
import { BevCanvas } from './BevCanvas.js';
import { CameraView } from './CameraView.js';
import { applyGrid, onLayoutChange, updateSwitch } from './cameraLayout.js';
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
  const refNote = noteFor(b.model.profile, 'decoder.refinement');
  const note = h('div', { class: 'hint' }, `Δ centre at L0 is measured from the reference point. Dashed line = score threshold ${o.scoreThr}.`,
    refNote ? h('span', null, ' ', noteBadge(refNote), ` ${refNote.text}`) : null);
  return card('Decoder-layer evolution', [host, simpleTable(['layer', 'score', 'cls', 'centre', '|Δ| m', '→GT m', 'sample↔ref m'], rows, { cls: 'num-right compact' }), note], { kind: 'observation', subtitle: `slot ${slot}` });
}

/**
 * Per-sensor contributions per layer. Shows the model's cross-attention weights (q.layer.xattn_w,
 * summed over the P sampling points) when capabilities.cross_attn_weights; otherwise the
 * per-sensor sampled-vector norms (mean over points) with an explanation.
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{layer: number, bag: Bag, height?: number}} o
 */
export function sensorContributionCard(b, slot, o) {
  const T = b.tensors;
  const p = b.model.profile;
  const mode = sensorView(p, T);
  const name = mode === 'weights' ? 'q.layer.xattn_w' : 'q.layer.sensor_norm';
  const shape = T ? T.shape(name) : null;
  if (!T || !shape) return card('Sensor contributions', empty(NOT_CAPTURED), { kind: 'observation' });
  const pal = palette();
  const L = shape[0];
  const M = shape[shape.length - 1];
  const P = pointAxis(name, shape).P;
  const reduce = mode === 'weights' ? 'sum' : 'mean';
  /** @param {number} l */
  const valuesAt = (l) => reducePoints(perPoint(T, name, l, slot), reduce);
  const maps = b.model.featureMaps.length === M ? b.model.featureMaps : Array.from({ length: M }, (_, i) => ({ id: `map${i}`, sensor: '?', kind: '?' }));
  const camIds = (b.frame.cameras || []).map((/** @type {any} */ c) => c.id);
  const labels = maps.map((m) => m.id);
  const series = [];
  for (let l = 0; l < L; l++) {
    const v = valuesAt(l);
    series.push({ name: `L${l}`, values: v || [], color: layerColor(l, pal) });
  }
  const host = h('div');
  const chart = createChart(host, 'bar', { labels, series, fmt: (/** @type {number} */ v) => v.toFixed(mode === 'weights' ? 3 : 2) }, { height: o.height ?? 150 });
  o.bag.push(() => chart.destroy());
  const lay = Math.min(o.layer, L - 1);
  const v = valuesAt(lay);
  const validPP = perPoint(T, 'q.layer.cam_valid', lay, slot);
  const oov = noteFor(p, 'sensor.out_of_view');
  let total = 0;
  if (v) for (let i = 0; i < v.length; i++) total += v[i];
  const rows = maps.map((m, i) => {
    const ci = camIds.indexOf(m.sensor);
    const isCam = m.kind === 'camera' && ci >= 0;
    const nIn = isCam && validPP ? validPP.filter((x) => x[ci] === 1).length : null;
    let validity = /** @type {any} */ ('—');
    if (isCam && nIn !== null) {
      const txt = P > 1 ? `${nIn}/${validPP ? validPP.length : P} in view` : nIn ? 'in view' : 'out of view';
      validity = nIn ? badge(txt, nIn === (validPP ? validPP.length : 1) ? 'tp' : 'warn') : h('span', null, badge(txt, 'fp', 'Projection invalid for this camera'), oov ? h('span', null, ' ', noteBadge(oov)) : null);
    }
    return [
      h('span', { class: 'mono' }, m.id), m.kind,
      v ? fmt(v[i], mode === 'weights' ? 3 : 2) : '—',
      v && total > 0 ? h('span', { class: 'bar-cell' }, h('span', { class: 'bar-fill', style: `width:${(100 * v[i]) / total}%;background:${pal.sensors[i % pal.sensors.length]}` }), `${((100 * v[i]) / total).toFixed(1)}%`) : '—',
      validity,
    ];
  });
  const sensNote = noteFor(p, 'sensor.contributions');
  const dim = b.model.embedDim ? `${b.model.embedDim}-d ` : '';
  const pts = P > 1 ? ` (${reduce === 'sum' ? 'summed' : 'averaged'} over ${P} sampling points)` : '';
  const hint = mode === 'weights'
    ? h('div', { class: 'hint' }, `Weights (model): head-averaged cross-attention weights over (sampling point, feature map)${pts}, as captured in q.layer.xattn_w. They are the model's own weighting, still not a causal attribution.`)
    : h('div', { class: 'hint' }, `L2 norm of each feature map’s sampled ${dim}vector${pts}. This model has no cross-attention weights${p && p.capabilities.cross_attn_weights ? ' captured for this frame' : ''}, so the norms stand in for them; norm share is an observation, not an attribution.`,
      sensNote ? h('span', null, ' ', noteBadge(sensNote), ` ${sensNote.text}`) : null);
  return card(`Sensor contributions per layer · ${mode === 'weights' ? 'weights (model)' : 'norm share'}`, [
    host,
    simpleTable(['feature map', 'kind', mode === 'weights' ? `weight L${lay}` : `norm L${lay}`, mode === 'weights' ? 'share' : 'share of sum', 'camera validity'], rows, { cls: 'compact' }),
    hint,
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
  const P = samplingPoints(T, b.model.profile);
  let shown = 0;
  /** @type {Array<{id: string, root: HTMLElement}>} */
  const views = [];
  cams.forEach((/** @type {any} */ cam, ci) => {
    /** @type {import('./CameraView.js').CamPoint[]} */
    const pts = [];
    let anyValid = false;
    for (let l = 0; l < L; l++) {
      // Rank rules: one uv / validity block per sampling point; project the 3D point when uv is absent.
      const uvs = perPoint(T, 'q.layer.cam_uv', l, slot);
      const vvs = perPoint(T, 'q.layer.cam_valid', l, slot);
      const sps = perPoint(T, 'q.layer.sample_point', l, slot) || [];
      const n = uvs ? uvs.length : sps.length;
      for (let p = 0; p < n; p++) {
        let u = null, v = null, valid = false;
        const uv = uvs ? uvs[p] : null;
        if (uv) {
          u = uv[ci * 2]; v = uv[ci * 2 + 1];
          valid = vvs && vvs[p] ? vvs[p][ci] === 1 : true;
        } else if (sps[p]) {
          const r = projectCylindrical(sps[p], cam);
          u = r.u; v = r.v; valid = r.valid;
        }
        if (u === null || v === null || u === undefined || v === undefined) continue;
        anyValid = anyValid || valid;
        const active = o.layer === null || o.layer === l;
        pts.push({ u, v, color: layerColor(l, pal), r: (active ? 5 : 3.5) * (n > 1 ? 0.8 : 1), valid, label: n > 1 ? `s${l}.${p}` : `s${l}`, selected: o.layer === l && valid });
      }
    }
    const focusVisible = (o.focus || []).some((f) => projectCylindrical(f.center, cam).valid);
    if (!o.allCameras && !anyValid && !focusVisible) return;
    shown++;
    const cv = new CameraView(camHost, { compact: true });
    views.push({ id: cam.id, root: cv.root });
    o.bag.push(() => cv.destroy());
    cv.setCamera(cam, o.client.artifactUrl(b.run, cam.image), anyValid ? 'sample in view' : 'sample out of view');
    cv.setBoxes((o.focus || []).map((f) => ({ center: f.center, size: f.size, yaw: f.yaw, color: f.color, width: 1.6 })));
    cv.setPoints(pts.filter((p) => p.valid || o.allCameras));
  });
  // camera layout: only the grid cells change, the views and their points stay
  const layoutHost = h('div', { class: 'cam-layout-bar' });
  const arrange = () => {
    const { place } = applyGrid(camHost, cams);
    for (const v of views) place(v.root, v.id);
    updateSwitch(layoutHost, cams, 'The usual grid of camera thumbnails');
  };
  arrange();
  o.bag.push(onLayoutChange(arrange));
  const validRows = [];
  const vvShape = T.shape('q.layer.cam_valid');
  if (vvShape) {
    for (let l = 0; l < L; l++) {
      const vvs = perPoint(T, 'q.layer.cam_valid', l, slot) || [];
      validRows.push([h('span', { style: `color:${layerColor(l, pal)}` }, `L${l}`), ...cams.map((_c, ci) => {
        const k = vvs.filter((vv) => vv[ci] === 1).length;
        if (vvs.length <= 1) return k ? '●' : '·';
        return k ? `${k}/${vvs.length}` : '·';
      })]);
    }
  }
  const spNote = noteFor(b.model.profile, 'sampling.points');
  const lastL = L - 1;
  const pText = P > 1 ? `${P} sampling points per query and layer (s<layer>.<point>)` : 'one sampling point per query and layer';
  return card(o.title || 'Sampling points per layer', [
    bevHost,
    h('div', { class: 'hint' }, `Cross = reference point; squares s0..s${lastL} = 3D sampling points (${pText}); circles c0..c${lastL} = predicted centre per layer. Click the view (or hold Ctrl) and use the wheel to zoom.`,
      spNote ? h('span', null, ' ', noteBadge(spNote), ` ${spNote.text}`) : null),
    vvShape ? simpleTable(['layer', ...cams.map((/** @type {any} */ c) => c.id)], validRows, { cls: 'compact center' }) : null,
    vvShape && P > 1 ? h('div', { class: 'hint' }, 'k/P = number of the P sampling points that project validly into the camera.') : null,
    shown ? layoutHost : null,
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
    h('td', null, slotKindBadge(b.model.kindOf(p))),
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
  const prof = b.model.profile;
  const group = groupOfSlot(prof, slot);
  const kind = group ? group.kind : 'other';
  const temporal = hasLineage(prof);
  const memSize = prof.capabilities.memory_size;
  const tid = T ? T.at('q.track_id', slot) : null;
  const misses = T ? T.at('q.num_misses', slot) : null;
  const ref = T ? T.sub('q.ref_point', slot) : null;
  const det = b.fi.detBySlot.get(slot);
  const memPos = (b.frame.memory_selected_slots || []).indexOf(slot);
  const lineageHost = h('div', { class: 'lineage' }, temporal ? loading('Loading lineage…') : empty('No lineage', 'This model has no temporal memory: queries are not carried between frames.'));
  const tlHost = h('div', { class: 'lineage-tl' });
  const ctl = new AbortController();
  o.bag.push(() => ctl.abort());
  /** @param {number} s */
  const kindOf = (s) => b.model.kindOf(s) || 'other';
  /** @param {string} k */
  const chainCls = (k) => (k === 'memory' ? 'mem' : k);
  if (temporal) o.data.query(b.run, b.seq, b.index, slot, ctl.signal).then((q) => {
    lineageHost.textContent = '';
    const back = (q.lineage && q.lineage.back) || [];
    const fwd = (q.lineage && q.lineage.forward) || [];
    const chain = [...back.slice().reverse(), { seq_id: b.seq, index: b.index, slot, current: true }, ...fwd];
    const pal = palette();
    const list = h('div', { class: 'chain' });
    const jump = (/** @type {any} */ c) => o.store.set({ frame: c.index, selectedQuery: c.slot, selectedDet: null, selectedTrack: null, selectedGt: null });
    chain.forEach((c, i) => {
      if (i) list.append(h('span', { class: 'chain-arrow' }, '→'));
      const k = kindOf(c.slot);
      list.append(h('button', {
        class: `chain-node ${c.current ? 'current' : ''} ${chainCls(k)}`, title: `${c.seq_id} frame ${c.index}, slot ${c.slot} (${k})`,
        onclick: () => !c.current && jump(c),
      }, `f${c.index}`, h('small', null, ` s${c.slot}`)));
    });
    const origin = back.length ? back[back.length - 1] : null;
    lineageHost.append(
      h('div', { class: 'hint' }, origin ? `Carried for ${back.length} frame(s); origin: ${kindOf(origin.slot)} slot ${origin.slot} @ frame ${origin.index}.` : 'No earlier lineage: this slot did not come from the previous frame’s memory selection.'),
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
      tl.setMarkers(chain.map((c) => ({ frame: c.index, value: 1, color: slotColor(kindOf(c.slot), pal), title: `slot ${c.slot}` })));
    }
    if (q.layers && !T) {
      lineageHost.append(h('div', { class: 'hint' }, `Per-layer data from the query endpoint: last-layer score ${fmt(q.layers[q.layers.length - 1]?.score)}.`));
    }
  }).catch((err) => {
    if (isAbortError(err)) return;
    lineageHost.textContent = '';
    lineageHost.append(errorBox(err));
  });
  const groupDesc = {
    learned: 'learned (fixed reference point)', memory: 'memory (carried from the previous frame)',
    radar: 'radar (per-frame reference point from radar)', other: 'other',
  };
  /** @type {Array<[string, any]>} */
  const rows = [
    ['slot', h('span', null, String(slot), ' ', slotKindBadge(kind, group ? group.id : kind))],
    ['range', group ? `${groupRangeText(group)} ${groupDesc[kind]}` : 'outside the manifest slot groups'],
    ['reference point', fmtVec(ref, 2)],
    ['decoded as', det ? `detection ${det.id} (score ${fmt(det.score)})` : 'not in the decoded top-K'],
  ];
  if (temporal) {
    rows.splice(2, 0, ['track id', tid === null ? '—' : tid < 0 ? 'inactive (−1)' : String(tid)], ['misses', misses ?? '—']);
    rows.push(['kept in memory', memPos >= 0 ? `yes → memory slot ${memorySlot(prof, memPos)} next frame` : `no (not in the top-${memSize} memory selection)`]);
  }
  return card(temporal ? 'Query origin & lineage' : 'Query origin', [kv(rows), lineageHost, tlHost], { kind: 'observation' });
}
