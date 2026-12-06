// @ts-check
/**
 * Feature-map explorer pure logic (no DOM): the `fm.<id>` tensors are u8 [H, W] channel-L2-norm maps, min-max scaled
 * 0..255 PER FRAME (relative within a frame; the scale is not stored).
 *   mapCatalog          manifest maps grouped camera / BEV, flagged when the tensor is missing in this frame
 *   summarize           mean / p50 / p95 / max / zero_frac / sat_frac / hist16 (same definitions as backend featuremaps.py)
 *   cameraGrid / cameraCellRect / cameraCellAt   cell <-> image pixels (stride grid, clipped, stretched when sizes differ)
 *   bevGeometry / bevCellCenter / worldToBevCell  cell <-> world metres (row i <-> x, col j <-> y; fm_cell_m or bev range)
 *   diffMaps / blockMean / alignFactor           change vs another frame; pooling to a coarser grid
 *   prevIndex / sequenceSeries                   neighbouring frame, chart series from the sequence route
 */

export const SAT_MIN = 250;
export const SCALING_NOTE = 'u8 per-frame min-max: values are relative within one frame, not absolute activations';
export const DELTA_NOTE = 'raw grid difference, not ego-compensated; per-frame scaling';

/**
 * @typedef {Object} MapMeta
 * @property {string} id @property {string} name tensor name (fm.<id>) @property {string | null} sensor
 * @property {'camera' | 'bev' | string | null} kind @property {number | null} stride
 * @property {number[] | null} shape [H, W] from the tensor index (null when this frame lacks the tensor)
 * @property {number | null} cellM manifest fm_cell_m
 * @property {boolean | null} present tensor stored in this frame (null: tensors not loaded)
 * @property {string | null} problem set when the stored tensor is not a u8 [H, W] map (shape is then null)
 */

/**
 * Manifest feature maps with this frame's tensor presence, grouped for the picker (camera maps by sensor, then BEV).
 * @param {{model?: {featureMaps?: any[]}, tensors?: {names(): string[], shape(n: string): number[] | null, has(n: string): boolean} | null}} bundle
 * @returns {{maps: MapMeta[], groups: Array<{kind: string, label: string, maps: MapMeta[]}>, anyPresent: boolean}}
 */
export function mapCatalog(bundle) {
  const T = bundle.tensors || null;
  const declared = (bundle.model && bundle.model.featureMaps) || [];
  /** @param {string} name */
  const probe = (name) => {
    const shape = T ? T.shape(name) : null;
    const e = T && T.entry ? T.entry(name) : null;
    const bad = T && shape && ((e && e.dtype !== 'u8') || shape.length !== 2);
    return bad
      ? { shape: null, problem: `${name} is ${e ? e.dtype : 'not u8'} [${shape.join(', ')}], expected a u8 [H, W] map` }
      : { shape, problem: null };
  };
  /** @type {MapMeta[]} */
  const maps = declared.map((f) => {
    const name = `fm.${f.id}`;
    return {
      id: String(f.id), name, sensor: f.sensor ?? null, kind: f.kind ?? null, stride: Number(f.stride) > 0 ? Number(f.stride) : null,
      ...probe(name), cellM: Number(f.fm_cell_m) > 0 ? Number(f.fm_cell_m) : null, present: T ? T.has(name) : null,
    };
  });
  if (T) {
    const known = new Set(maps.map((m) => m.name));
    for (const n of T.names()) {
      if (n.startsWith('fm.') && !known.has(n)) maps.push({ id: n.slice(3), name: n, sensor: null, kind: null, stride: null, ...probe(n), cellM: null, present: true });
    }
  }
  const order = (/** @type {MapMeta} */ m) => (m.kind === 'camera' ? 0 : m.kind === 'bev' ? 1 : 2);
  maps.sort((a, b) => order(a) - order(b) || String(a.sensor).localeCompare(String(b.sensor)) || (a.stride || 0) - (b.stride || 0));
  const labels = /** @type {Record<string, string>} */ ({ camera: 'Camera', bev: 'BEV', other: 'Other' });
  /** @type {Array<{kind: string, label: string, maps: MapMeta[]}>} */
  const groups = [];
  for (const m of maps) {
    const kind = m.kind === 'camera' || m.kind === 'bev' ? m.kind : 'other';
    let g = groups.find((x) => x.kind === kind);
    if (!g) groups.push((g = { kind, label: labels[kind], maps: [] }));
    g.maps.push(m);
  }
  return { maps, groups, anyPresent: maps.some((m) => m.present === true) };
}

/**
 * Default selection: the first present BEV map, else the first present map.
 * @param {MapMeta[]} maps @param {string | null} [current]
 */
export function pickDefaultMap(maps, current) {
  const usable = (/** @type {MapMeta} */ m) => m.present !== false && !m.problem;
  const cur = maps.find((m) => m.id === current && usable(m));
  if (cur) return cur.id;
  const ok = maps.filter(usable);
  return (ok.find((m) => m.kind === 'bev') || ok[0] || maps.find((m) => m.present === true) || { id: '' }).id;
}

/** Exact 256-bin histogram. @param {ArrayLike<number>} u8 */
export function hist256(u8) {
  const h = new Array(256).fill(0);
  for (let i = 0; i < u8.length; i++) h[u8[i] & 255]++;
  return h;
}

/**
 * Smallest value whose cumulative count reaches ceil(q * n) (at least 1); 0 for an empty histogram.
 * @param {number[]} hist @param {number} q
 */
export function percentile(hist, q) {
  let n = 0;
  for (const c of hist) n += c;
  if (!n) return 0;
  const need = Math.max(1, Math.ceil(q * n));
  let acc = 0;
  for (let v = 0; v < hist.length; v++) {
    acc += hist[v];
    if (acc >= need) return v;
  }
  return hist.length - 1;
}

/**
 * Same definitions as backend featuremaps.summarize (saturated: value >= 250; hist16: 16 bins of width 16).
 * @param {ArrayLike<number>} u8
 */
export function summarize(u8) {
  const n = u8.length;
  const hist = hist256(u8);
  if (!n) return { n: 0, mean: null, p50: null, p95: null, max: null, zero_frac: null, sat_frac: null, hist16: new Array(16).fill(0) };
  let sum = 0, sat = 0, max = 0;
  for (let v = 0; v < 256; v++) {
    sum += v * hist[v];
    if (v >= SAT_MIN) sat += hist[v];
    if (hist[v]) max = v;
  }
  const hist16 = new Array(16).fill(0);
  for (let v = 0; v < 256; v++) hist16[v >> 4] += hist[v];
  return { n, mean: sum / n, p50: percentile(hist, 0.5), p95: percentile(hist, 0.95), max, zero_frac: hist[0] / n, sat_frac: sat / n, hist16 };
}

/**
 * Cell size in image pixels. The stride grid [ceil(H/s), ceil(W/s)] is used when it matches the map shape, else the
 * map is stretched to the whole image (scaled: true; the view shows a "scaled to image" note).
 * @param {{stride?: number | null, shape: number[]}} meta @param {number[]} imageSize [W, H]
 */
export function cameraGrid(meta, imageSize) {
  const [W, H] = imageSize;
  const [mh, mw] = meta.shape;
  const s = Number(meta.stride) > 0 ? Number(meta.stride) : 0;
  if (s && Math.ceil(H / s) === mh && Math.ceil(W / s) === mw) return { sx: s, sy: s, scaled: false };
  return { sx: W / mw, sy: H / mh, scaled: true };
}

/**
 * Pixel rectangle covered by cell (i, j), clipped to the image: {u0, v0, u1, v1}. Null when outside the map.
 * @param {{stride?: number | null, shape: number[]}} meta @param {number[]} imageSize [W, H] @param {number} i @param {number} j
 */
export function cameraCellRect(meta, imageSize, i, j) {
  const [mh, mw] = meta.shape;
  if (!(i >= 0 && i < mh && j >= 0 && j < mw)) return null;
  const { sx, sy } = cameraGrid(meta, imageSize);
  const [W, H] = imageSize;
  return { u0: Math.min(W, j * sx), v0: Math.min(H, i * sy), u1: Math.min(W, (j + 1) * sx), v1: Math.min(H, (i + 1) * sy) };
}

/**
 * Cell [i, j] under image pixel (u, v), or null outside the image.
 * @param {{stride?: number | null, shape: number[]}} meta @param {number[]} imageSize [W, H] @param {number} u @param {number} v
 */
export function cameraCellAt(meta, imageSize, u, v) {
  const [W, H] = imageSize;
  if (!(u >= 0 && v >= 0 && u < W && v < H)) return null;
  const { sx, sy } = cameraGrid(meta, imageSize);
  const [mh, mw] = meta.shape;
  return [Math.min(mh - 1, Math.floor(v / sy)), Math.min(mw - 1, Math.floor(u / sx))];
}

/**
 * BEV map geometry: row i <-> x = x0 + (i + 0.5) * cx, column j <-> y = y0 + (j + 0.5) * cy. With fm_cell_m the map is
 * anchored at the BEV range minimum with square cells, else it spans the whole BEV range (as the BEV underlay does).
 * @param {{cellM?: number | null}} meta @param {{x: number[], y: number[]}} bevRange @param {number} H @param {number} W
 */
export function bevGeometry(meta, bevRange, H, W) {
  const x0 = bevRange.x[0], y0 = bevRange.y[0];
  if (meta.cellM && meta.cellM > 0) return { x0, y0, cx: meta.cellM, cy: meta.cellM, spans: false };
  return { x0, y0, cx: (bevRange.x[1] - x0) / H, cy: (bevRange.y[1] - y0) / W, spans: true };
}

/** World centre [x, y] of cell (i, j). @param {{cellM?: number | null}} meta @param {{x: number[], y: number[]}} bevRange @param {number} H @param {number} W @param {number} i @param {number} j */
export function bevCellCenter(meta, bevRange, H, W, i, j) {
  const g = bevGeometry(meta, bevRange, H, W);
  return [g.x0 + (i + 0.5) * g.cx, g.y0 + (j + 0.5) * g.cy];
}

/** Cell [i, j] containing the world point, or null outside the map. @param {{cellM?: number | null}} meta @param {{x: number[], y: number[]}} bevRange @param {number} H @param {number} W @param {number} x @param {number} y */
export function worldToBevCell(meta, bevRange, H, W, x, y) {
  const g = bevGeometry(meta, bevRange, H, W);
  const i = Math.floor((x - g.x0) / g.cx), j = Math.floor((y - g.y0) / g.cy);
  return i >= 0 && i < H && j >= 0 && j < W ? [i, j] : null;
}

/**
 * Absolute difference of two equally shaped u8 maps. changed_frac counts cells with |a - b| >= `threshold`.
 * @param {ArrayLike<number>} a @param {ArrayLike<number>} b @param {number} [threshold]
 * @returns {{diff: Uint8Array, mean_abs: number, changed_frac: number, max_abs: number} | null} null when the sizes differ
 */
export function diffMaps(a, b, threshold = 16) {
  if (a.length !== b.length || !a.length) return null;
  const diff = new Uint8Array(a.length);
  let sum = 0, changed = 0, max = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    diff[i] = d;
    sum += d;
    if (d >= threshold) changed++;
    if (d > max) max = d;
  }
  return { diff, mean_abs: sum / a.length, changed_frac: changed / a.length, max_abs: max };
}

/**
 * Mean over factor x factor blocks (partial blocks at the border average what exists). Values are rounded to u8.
 * @param {ArrayLike<number>} u8 @param {number} H @param {number} W @param {number} factor
 * @returns {{data: Uint8Array, h: number, w: number}}
 */
export function blockMean(u8, H, W, factor) {
  const f = Math.max(1, Math.floor(factor));
  const h = Math.ceil(H / f), w = Math.ceil(W / f);
  const data = new Uint8Array(h * w);
  for (let bi = 0; bi < h; bi++) {
    for (let bj = 0; bj < w; bj++) {
      let s = 0, n = 0;
      for (let i = bi * f; i < Math.min(H, (bi + 1) * f); i++) {
        for (let j = bj * f; j < Math.min(W, (bj + 1) * f); j++) { s += u8[i * W + j]; n++; }
      }
      data[bi * w + bj] = Math.round(s / n);
    }
  }
  return { data, h, w };
}

/**
 * Integer pooling factor that maps a fine grid onto a coarse one (same ceil-grid), or null.
 * @param {number[]} fine [H, W] @param {number[]} coarse [H, W]
 */
export function alignFactor(fine, coarse) {
  for (let f = 1; f <= 64; f++) {
    if (Math.ceil(fine[0] / f) === coarse[0] && Math.ceil(fine[1] / f) === coarse[1]) return f;
  }
  return null;
}

/**
 * Maps of one sensor ordered fine -> coarse, each with the factor that pools it onto the coarsest grid.
 * @param {MapMeta[]} maps present maps of one sensor
 * @returns {Array<{map: MapMeta, factor: number | null}>}
 */
export function multiscaleSet(maps) {
  const withShape = maps.filter((m) => m.shape && m.shape.length === 2 && m.present !== false);
  withShape.sort((a, b) => /** @type {number[]} */ (b.shape)[0] * /** @type {number[]} */ (b.shape)[1] - /** @type {number[]} */ (a.shape)[0] * /** @type {number[]} */ (a.shape)[1]);
  const coarse = withShape[withShape.length - 1];
  return withShape.map((m) => ({ map: m, factor: coarse ? alignFactor(/** @type {number[]} */ (m.shape), /** @type {number[]} */ (coarse.shape)) : null }));
}

/**
 * Frame index before `index` in a sequence of the manifest, or null.
 * @param {{sequences?: Array<{id: string, frames: Array<{index: number}>}>} | null | undefined} manifest @param {string} seq @param {number} index
 */
export function prevIndex(manifest, seq, index) {
  const s = manifest && manifest.sequences ? manifest.sequences.find((x) => x.id === seq) : null;
  if (!s) return null;
  let best = null;
  for (const f of s.frames) if (f.index < index && (best === null || f.index > best)) best = f.index;
  return best;
}

/**
 * Chart series from the sequence-stats route: x labels (frame indices) and one array per metric for a map.
 * @param {{rows?: Array<{index: number, per_map: Record<string, any>}>} | null | undefined} resp @param {string} mapId
 */
export function sequenceSeries(resp, mapId) {
  const rows = (resp && resp.rows) || [];
  const pick = (/** @type {string} */ k) => rows.map((r) => {
    const v = r.per_map && r.per_map[mapId] ? r.per_map[mapId][k] : null;
    return typeof v === 'number' ? v : null;
  });
  const errors = rows.filter((r) => r.per_map && r.per_map[mapId] && r.per_map[mapId].error).length;
  return { errors, index: rows.map((r) => r.index), mean: pick('mean'), p95: pick('p95'), zero_frac: pick('zero_frac'), contrast: pick('contrast') };
}

/**
 * Nearest sampled row for a frame index (click on the sequence chart -> frame).
 * @param {number[]} indices @param {number} slot position in the chart
 */
export function frameAtSlot(indices, slot) {
  if (!indices.length) return null;
  return indices[Math.max(0, Math.min(indices.length - 1, Math.round(slot)))];
}

/**
 * Why a Δ view cannot be drawn.
 * @param {'missing' | 'error' | 'shape' | 'none' | null | undefined} reason @param {number | null} prev @param {string} name
 */
export function deltaReasonText(reason, prev, name) {
  if (reason === 'none' || prev === null) return 'No previous frame in this sequence';
  if (reason === 'missing') return `Frame ${prev} does not store ${name} (no tensors for it)`;
  if (reason === 'shape') return `${name} has a different shape in frame ${prev}`;
  if (reason === 'error') return `Could not load the tensors of frame ${prev}`;
  return 'Loading previous frame…';
}

/**
 * Readout line for the hovered cell.
 * @param {{kind: string | null, id: string}} meta @param {number} i @param {number} j @param {number} value
 * @param {{x?: number, y?: number, u0?: number, v0?: number, u1?: number, v1?: number} | null} where
 */
export function cellReadout(meta, i, j, value, where) {
  const head = `${meta.id} cell [${i}, ${j}] = ${value} (${Math.round((value / 255) * 100)}% of this frame's max)`;
  if (!where) return head;
  if (meta.kind === 'bev' && where.x !== undefined && where.y !== undefined) return `${head} · world x ${where.x.toFixed(1)} m, y ${where.y.toFixed(1)} m`;
  if (where.u0 !== undefined) return `${head} · pixels u ${Math.round(where.u0)}..${Math.round(/** @type {number} */ (where.u1))}, v ${Math.round(/** @type {number} */ (where.v0))}..${Math.round(/** @type {number} */ (where.v1))}`;
  return head;
}

/**
 * Chart position (0..n-1, fractional) of a click at canvas x, matching the plot area of components/charts.js drawLines
 * (left margin 34 px, right margin 34 px with a right axis else 8 px).
 * @param {number} x @param {number} width canvas width @param {number} n points @param {boolean} rightAxis
 */
export function slotFromX(x, width, n, rightAxis) {
  const left = 34, right = rightAxis ? 34 : 8;
  const plotW = width - left - right;
  if (n <= 1 || plotW <= 0) return 0;
  return Math.max(0, Math.min(n - 1, ((x - left) / plotW) * (n - 1)));
}
