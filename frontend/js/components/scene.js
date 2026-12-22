// @ts-check
/**
 * Shared scene builders: turn a FrameBundle (+filters, selection) into BevCanvas items and
 * CameraView boxes so every tab draws detections / GT / queries the same way.
 */
import { palette, statusColor, withAlpha, rampColor, rampRGB, layerColor, slotColor, classColor } from '../core/colors.js';
import { perPoint } from '../core/profile.js';
import { filterDetections, filterGt } from '../core/filters.js';
import { className } from '../core/frameIndex.js';
import { fmt } from '../core/util.js';

/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */
/** @typedef {import('../core/store.js').AppState} AppState */
/** @typedef {import('./BevCanvas.js').BevItem} BevItem */

/**
 * Visible detections and GT after filters.
 * @param {FrameBundle} b
 * @param {AppState} s
 */
export function visibleObjects(b, s) {
  const f = s.filters;
  const dets = f.showDet ? filterDetections(b.frame.detections || [], b.fi.detAna, f, b.model.classes, b.model.profile) : [];
  const gts = f.showGt ? filterGt(b.frame.gt || [], b.fi.gtAna, f, b.model.classes) : [];
  return { dets, gts };
}

/** Sensor data without a model: a label without a detection is no miss there. @param {FrameBundle} b */
const noModel = (b) => b.model.profile?.headType === 'none';

/**
 * BEV items for detections and GT.
 * @param {FrameBundle} b
 * @param {AppState} s
 * @param {{dets?: any[], gts?: any[], labels?: boolean, dupLinks?: boolean, dim?: boolean}} [o]
 * @returns {BevItem[]}
 */
export function frameBevItems(b, s, o = {}) {
  const pal = palette();
  const vis = o.dets && o.gts ? { dets: o.dets, gts: o.gts } : visibleObjects(b, s);
  /** @type {BevItem[]} */
  const items = [];
  for (const g of vis.gts) {
    const a = b.fi.gtAna.get(g.id);
    const st = noModel(b) ? (g.ignore ? 'IGNORED' : 'TP') : a ? a.status : g.ignore ? 'IGNORED' : 'TP';
    const color = st === 'FN' ? pal.fn : st === 'IGNORED' ? pal.ignored : pal.gt;
    items.push({
      kind: 'box', center: g.center, size: g.size, yaw: g.yaw, stroke: color, width: st === 'FN' ? 2 : 1.2,
      dash: st === 'IGNORED' ? [3, 3] : [5, 3], fill: st === 'FN' ? withAlpha(pal.fn, 0.12) : undefined,
      selected: s.selectedGt === g.id, pick: { type: 'gt', id: g.id }, priority: st === 'FN' ? 2 : 0,
      label: o.labels ? `gt${g.id}` : undefined, alpha: o.dim ? 0.5 : 1,
    });
  }
  for (const d of vis.dets) {
    const a = b.fi.detAna.get(d.id);
    const st = a ? a.status : 'BELOW';
    const color = statusColor(st, pal);
    items.push({
      kind: 'box', center: d.center, size: d.size, yaw: d.yaw, stroke: color, fill: withAlpha(color, st === 'BELOW' ? 0.05 : 0.18),
      width: 1.5, selected: s.selectedDet === d.id, pick: { type: 'det', id: d.id }, priority: st === 'FP' ? 3 : 1,
      label: o.labels ? `${d.id}` : undefined, alpha: o.dim ? 0.5 : 1,
    });
  }
  if (o.dupLinks !== false) {
    for (const pair of b.frame.analysis?.duplicates || []) {
      const da = b.fi.detById.get(pair[0]);
      const db = b.fi.detById.get(pair[1]);
      if (!da || !db) continue;
      items.push({ kind: 'line', points: [da.center, db.center], stroke: pal.warn, width: 1.5, dash: [2, 2] });
    }
  }
  return items;
}

/**
 * Camera boxes for detections and GT.
 * @param {FrameBundle} b
 * @param {AppState} s
 * @param {{dets?: any[], gts?: any[]}} [o]
 */
export function frameCameraBoxes(b, s, o = {}) {
  const pal = palette();
  const vis = o.dets && o.gts ? { dets: o.dets, gts: o.gts } : visibleObjects(b, s);
  /** @type {import('./CameraView.js').CamBox[]} */
  const boxes = [];
  for (const g of vis.gts) {
    const a = b.fi.gtAna.get(g.id);
    const st = a && !noModel(b) ? a.status : 'TP';
    boxes.push({ center: g.center, size: g.size, yaw: g.yaw, color: st === 'FN' ? pal.fn : pal.gt, dash: [4, 3], width: 1, selected: s.selectedGt === g.id, pick: { type: 'gt', id: g.id } });
  }
  for (const d of vis.dets) {
    const a = b.fi.detAna.get(d.id);
    boxes.push({ center: d.center, size: d.size, yaw: d.yaw, color: statusColor(a ? a.status : 'BELOW', pal), selected: s.selectedDet === d.id, pick: { type: 'det', id: d.id }, label: s.selectedDet === d.id ? `det ${d.id}` : undefined });
  }
  return boxes;
}

/**
 * Tooltip text for a BEV pick.
 * @param {FrameBundle} b
 * @param {{type: string, id: number}} pick
 */
export function pickTooltip(b, pick) {
  if (!pick) return null;
  if (pick.type === 'det') {
    const d = b.fi.detById.get(pick.id);
    const a = b.fi.detAna.get(pick.id);
    if (!d) return null;
    const hyps = a && a.hypotheses && a.hypotheses.length ? ` · hyp: ${a.hypotheses.map((/** @type {any} */ x) => x.code).join(',')}` : '';
    return `det ${d.id} ${className(b.model.classes, d.cls)} ${fmt(d.score)} ${a ? a.status : ''} · slot ${d.query} (${b.model.kindOf(d.query) ?? '?'}) · trk ${d.track_id}${a && a.dist !== null && a.dist !== undefined ? ` · ${fmt(a.dist)} m to gt${a.gt_id}` : ''}${hyps}`;
  }
  if (pick.type === 'gt') {
    const g = b.fi.gtById.get(pick.id);
    const a = b.fi.gtAna.get(pick.id);
    if (!g) return null;
    return `gt ${g.id} ${className(b.model.classes, g.cls)} ${a ? a.status : ''} · gt-trk ${g.track_id}${a && a.nearest_det_dist !== null && a.nearest_det_dist !== undefined ? ` · nearest det ${fmt(a.nearest_det_dist)} m` : ''}${g.ignore ? ' · ignore' : ''}`;
  }
  if (pick.type === 'query') {
    const T = b.tensors;
    const L = b.model.numLayers;
    const sc = T ? T.at('q.layer.score', L - 1, pick.id) : null;
    const tid = T ? T.at('q.track_id', pick.id) : null;
    return `slot ${pick.id} (${b.model.kindOf(pick.id)}) · score ${fmt(sc)} · trk ${tid}`;
  }
  return null;
}

/**
 * BEV points for all query slots at a layer, coloured by score or slot type.
 * @param {FrameBundle} b
 * @param {AppState} s
 * @param {{colorBy?: 'score' | 'type', position?: 'ref' | 'center', range?: [number, number], only?: Set<number>, minScore?: number}} [o]
 * @returns {BevItem[]}
 */
export function queryPoints(b, s, o = {}) {
  const T = b.tensors;
  if (!T) return [];
  const pal = palette();
  const L = b.model.numLayers;
  const layer = Math.min(s.layer, L - 1);
  const pos = o.position === 'center' ? T.get('q.layer.center') : T.get('q.ref_point');
  const score = T.get('q.layer.score');
  const N = b.model.numSlots;
  if (!pos) return [];
  const [lo, hi] = o.range || [0, N];
  /** @type {BevItem[]} */
  const items = [];
  const posOff = o.position === 'center' ? layer * N * 3 : 0;
  for (let i = lo; i < hi; i++) {
    if (o.only && !o.only.has(i)) continue;   // the Queries tab's slot filter (groups / state)
    const sc = score ? score[layer * N + i] : 0;
    if (o.minScore !== undefined && sc < o.minScore) continue;
    const x = pos[posOff + i * 3];
    const y = pos[posOff + i * 3 + 1];
    const kind = b.model.kindOf(i);
    const isMem = kind === 'memory';
    const fill = o.colorBy === 'type' ? slotColor(kind, pal) : rampColor(Math.sqrt(Math.max(0, sc)));
    items.push({
      kind: 'point', x, y, r: isMem ? 3 : 2.2, fill, shape: isMem ? 'diamond' : kind === 'radar' ? 'triangle' : 'circle',
      selected: s.selectedQuery === i, pick: { type: 'query', id: i }, priority: sc,
      alpha: 0.35 + 0.65 * Math.min(1, sc * 2),
    });
  }
  return items;
}

/**
 * Per-layer trajectory of a query: reference point, predicted centres and sample points.
 * @param {FrameBundle} b
 * @param {number} slot
 * @param {{layer?: number | null, showBoxes?: boolean}} [o]
 * @returns {BevItem[]}
 */
export function queryTrajectory(b, slot, o = {}) {
  const T = b.tensors;
  if (!T) return [];
  const pal = palette();
  const L = b.model.numLayers;
  /** @type {BevItem[]} */
  const items = [];
  const ref = T.sub('q.ref_point', slot);
  if (ref) items.push({ kind: 'point', x: ref[0], y: ref[1], r: 5, shape: 'cross', stroke: pal.text, label: 'ref' });
  /** @type {number[][]} */
  const centers = [];
  for (let l = 0; l < L; l++) {
    const c = T.sub('q.layer.center', l, slot);
    // Rank rule: one block per sampling point (P = 1 for 1.0 layouts).
    const sps = perPoint(T, 'q.layer.sample_point', l, slot) || [];
    const color = layerColor(l, pal);
    const active = o.layer === null || o.layer === undefined || o.layer === l;
    if (c) {
      centers.push([c[0], c[1]]);
      if (o.showBoxes !== false && active) {
        const sz = T.sub('q.layer.size', l, slot);
        const yaw = T.at('q.layer.yaw', l, slot);
        if (sz && yaw !== null) items.push({ kind: 'box', center: c, size: sz, yaw, stroke: color, width: o.layer === l ? 2 : 1, alpha: active ? 1 : 0.35, heading: true });
      }
      items.push({ kind: 'point', x: c[0], y: c[1], r: 3, fill: color, shape: 'circle', label: `c${l}`, alpha: active ? 1 : 0.4 });
    }
    sps.forEach((sp, p) => {
      const label = sps.length > 1 ? `s${l}.${p}` : `s${l}`;
      items.push({ kind: 'point', x: sp[0], y: sp[1], r: sps.length > 1 ? 3.5 : 4.5, fill: color, stroke: pal.bg, shape: 'square', label, alpha: active ? 1 : 0.4 });
      if (ref) items.push({ kind: 'line', points: [ref, sp], stroke: color, width: 1, dash: [3, 3], alpha: active ? 0.8 : 0.3 });
    });
  }
  if (centers.length > 1) items.push({ kind: 'line', points: centers, stroke: pal.textDim, width: 1.2, arrow: true });
  return items;
}

/**
 * Auxiliary-head outputs of a frame (schema 1.1 `aux_detections`): display only, never matched.
 * @param {any} frame
 * @returns {any[]}
 */
export function auxDetections(frame) {
  return Array.isArray(frame && frame.aux_detections) ? frame.aux_detections : [];
}

/**
 * BEV overlay items for aux detections that carry a 3D centre (e.g. radar_bev heads).
 * @param {FrameBundle} b
 * @returns {BevItem[]}
 */
export function auxBevItems(b) {
  const pal = palette();
  /** @type {BevItem[]} */
  const items = [];
  for (const a of auxDetections(b.frame)) {
    if (!Array.isArray(a.center)) continue;
    if (Array.isArray(a.size) && typeof a.yaw === 'number') {
      items.push({ kind: 'box', center: a.center, size: a.size, yaw: a.yaw, stroke: pal.aux, width: 1, dash: [1, 2], alpha: 0.85 });
    } else {
      items.push({ kind: 'point', x: a.center[0], y: a.center[1], r: 3, shape: 'triangle', stroke: pal.aux, fill: withAlpha(pal.aux, 0.3) });
    }
  }
  return items;
}

/**
 * Camera overlays for aux detections: 2D boxes (box2d on this camera) and 3D boxes.
 * @param {FrameBundle} b @param {string} camId
 * @returns {{rects: import('./CameraView.js').CamRect[], boxes: import('./CameraView.js').CamBox[]}}
 */
export function auxCameraItems(b, camId) {
  const pal = palette();
  /** @type {import('./CameraView.js').CamRect[]} */
  const rects = [];
  /** @type {import('./CameraView.js').CamBox[]} */
  const boxes = [];
  for (const a of auxDetections(b.frame)) {
    const label = `${a.head || 'aux'} ${className(b.model.classes, a.cls)} ${fmt(a.score)}`;
    if (Array.isArray(a.box2d) && (!a.camera_id || a.camera_id === camId)) rects.push({ box: a.box2d, color: classColor(a.cls ?? 0, pal), label, dash: [3, 2] });
    else if (Array.isArray(a.center) && Array.isArray(a.size) && typeof a.yaw === 'number') boxes.push({ center: a.center, size: a.size, yaw: a.yaw, color: pal.aux, dash: [1, 2], width: 1 });
  }
  return { rects, boxes };
}

/**
 * Names of BEV feature-map tensors present in a bundle (`fm.<id>` whose manifest kind is "bev").
 * @param {FrameBundle} b
 */
export function bevFeatureMaps(b) {
  if (!b.tensors) return [];
  const bevIds = new Set(b.model.featureMaps.filter((f) => f.kind === 'bev').map((f) => f.id));
  return b.tensors.names().filter((n) => n.startsWith('fm.') && (bevIds.size === 0 || bevIds.has(n.slice(3))));
}

/**
 * BevCanvas underlay drawing a u8 [H, W] BEV feature-map norm tensor over the BEV range.
 * Layout (backend README, manifest fm_layout): row i <-> x from x_min upward, column j <-> y from y_min.
 * @param {FrameBundle} b
 * @param {string} name tensor name, e.g. "fm.lidar_s32"
 * @param {number} [alpha]
 * @returns {((ctx: CanvasRenderingContext2D, bev: import('./BevCanvas.js').BevCanvas) => void) | undefined}
 */
export function featureMapUnderlay(b, name, alpha = 0.55) {
  const T = b.tensors;
  if (!T) return undefined;
  let per = underlayMemo.get(T);
  if (!per) underlayMemo.set(T, (per = new Map()));
  const key = `${name}|${alpha}`;
  if (per.has(key)) return per.get(key);
  const fn = buildUnderlay(b, T, name, alpha);
  per.set(key, fn);
  return fn;
}

/** @type {WeakMap<object, Map<string, any>>} */
const underlayMemo = new WeakMap();

/**
 * @param {FrameBundle} b @param {import('../core/tensors.js').TensorBundle} T @param {string} name @param {number} alpha
 * @returns {((ctx: CanvasRenderingContext2D, bev: import('./BevCanvas.js').BevCanvas) => void) | undefined}
 */
function buildUnderlay(b, T, name, alpha) {
  const shape = T.shape(name);
  const data = T.get(name);
  if (!shape || shape.length !== 2 || !data) return undefined;
  const [H, W] = shape;
  const off = document.createElement('canvas');
  off.width = W;
  off.height = H;
  const octx = off.getContext('2d');
  if (!octx) return undefined;
  const img = octx.createImageData(W, H);
  for (let i = 0; i < H; i++) {
    for (let j = 0; j < W; j++) {
      const v = data[i * W + j] / 255;
      // screen orientation: +x up (row 0 of the image = x_max), +y left (column 0 = y_max)
      const px = W - 1 - j;
      const py = H - 1 - i;
      const o = (py * W + px) * 4;
      const [cr, cg, cb] = rampRGB(v);
      img.data[o] = cr;
      img.data[o + 1] = cg;
      img.data[o + 2] = cb;
      img.data[o + 3] = Math.round(255 * Math.min(1, 0.15 + v));
    }
  }
  octx.putImageData(img, 0, 0);
  const r = b.model.bevRange;
  // Extent: manifest fm_cell_m (row i: x = x_min + (i+0.5)*cell; col j: y = y_min + (j+0.5)*cell),
  // else assume the map spans the BEV range.
  const meta = b.model.featureMaps.find((f) => `fm.${f.id}` === name);
  const cell = meta && Number(meta.fm_cell_m) > 0 ? Number(meta.fm_cell_m) : null;
  const xMax = cell ? r.x[0] + H * cell : r.x[1];
  const yMax = cell ? r.y[0] + W * cell : r.y[1];
  return (ctx, bev) => {
    const [x0, y0] = bev.w2s(xMax, yMax);
    const [x1, y1] = bev.w2s(r.x[0], r.y[0]);
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, x0, y0, x1 - x0, y1 - y0);
    ctx.globalAlpha = 1;
  };
}
