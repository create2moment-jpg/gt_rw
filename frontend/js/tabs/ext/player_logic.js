// @ts-check
/**
 * Sensor player: pure logic (no DOM), unit-tested in tests/frontend/test_player.js.
 *  - parseCloud: the backend's GTPC binary (header JSON + column-major float32 columns)
 *  - colour scales (continuous / categorical), packed RGBA colours, legend ticks, sizes
 *  - value-range filters -> point mask
 *  - orbit camera (perspective projection for the 3D view) and nearest-point picking
 *  - statistics presets and query builders
 */
import { rampRGB } from '../../core/colors.js';

/**
 * @typedef {Object} CloudHeader
 * @property {string} sensor
 * @property {string} kind  radar | lidar
 * @property {number} count
 * @property {number} total
 * @property {number} stride
 * @property {string[]} columns
 * @property {string[]} column_kinds
 * @property {string[]} units
 * @property {string[]} [available] every column the backend can send for this sensor (raw + derived)
 * @property {string[]} [available_kinds]
 * @property {any} [ego_motion]
 */
/**
 * @typedef {Object} Cloud
 * @property {CloudHeader} header
 * @property {Record<string, Float32Array>} cols
 * @property {number} n
 */

const MAGIC = [0x47, 0x54, 0x50, 0x43]; // "GTPC"

/**
 * Parse the binary points response.
 * @param {ArrayBuffer} buf
 * @returns {Cloud}
 */
export function parseCloud(buf) {
  const u8 = new Uint8Array(buf);
  if (u8.length < 8 || MAGIC.some((m, i) => u8[i] !== m)) throw new Error('not a GTPC point cloud');
  const hlen = new DataView(buf).getUint32(4, true);
  const header = /** @type {CloudHeader} */ (JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + hlen))));
  const off = 8 + hlen;
  const n = header.count;
  const C = header.columns.length;
  if (off + C * n * 4 > buf.byteLength) throw new Error(`point cloud truncated: need ${off + C * n * 4} bytes, got ${buf.byteLength}`);
  // the float block starts at a 4-byte aligned offset (header padded by the backend)
  const all = off % 4 === 0 ? new Float32Array(buf, off, C * n) : new Float32Array(buf.slice(off, off + C * n * 4));
  /** @type {Record<string, Float32Array>} */
  const cols = {};
  header.columns.forEach((name, j) => { cols[name] = all.subarray(j * n, (j + 1) * n); });
  return { header, cols, n };
}

/** Fields that are categories (ids, classes, flags), coloured with distinct swatches. */
export const CATEGORICAL = new Set(['device_role', 'device_model', 'box_class', 'gt_id', 'synthetic_tag', 'is_static', 'scan_age', 'model_used']);

/** @param {string} name */
export function isCategorical(name) {
  return CATEGORICAL.has(name);
}

/** Default colour field per sensor kind. @param {string} kind @param {string[]} columns */
export function defaultColorField(kind, columns) {
  const pref = kind === 'radar' ? ['radial_velocity_over_ground', 'rcs', 'z'] : ['intensity', 'height_above_ground_m', 'z'];
  return pref.find((f) => columns.includes(f)) || columns[2] || columns[0];
}

/**
 * Robust value range (finite values, percentile clip).
 * @param {ArrayLike<number>} v @param {Uint8Array | null} [mask] @param {number} [p] percentile (0..0.5)
 * @returns {[number, number]}
 */
export function robustRange(v, mask = null, p = 0.02) {
  const xs = [];
  const step = Math.max(1, Math.floor(v.length / 20000));
  for (let i = 0; i < v.length; i += step) {
    if (mask && !mask[i]) continue;
    const x = v[i];
    if (Number.isFinite(x)) xs.push(x);
  }
  if (!xs.length) return [0, 1];
  xs.sort((a, b) => a - b);
  let lo = xs[Math.floor(p * (xs.length - 1))];
  let hi = xs[Math.ceil((1 - p) * (xs.length - 1))];
  if (!(hi > lo)) { lo = xs[0]; hi = xs[xs.length - 1]; }
  if (!(hi > lo)) hi = lo + 1;
  return [lo, hi];
}

/** Symmetric range for signed velocity-like fields. @param {string} name */
export function isDiverging(name) {
  return /velocity|doppler|residual|vr|delta/.test(name) && !name.startsWith('abs_');
}

const CAT_COLORS = [[78, 161, 255], [255, 169, 77], [62, 207, 142], [255, 107, 154], [197, 140, 255], [255, 209, 102],
  [90, 209, 230], [176, 184, 196], [163, 217, 119], [255, 143, 92], [140, 120, 255], [220, 220, 90], [120, 200, 200],
  [230, 120, 220], [150, 150, 150], [255, 255, 255]];

/** @param {number} k @returns {[number, number, number]} */
export function categoryRGB(k) {
  const c = CAT_COLORS[((Math.round(k) % CAT_COLORS.length) + CAT_COLORS.length) % CAT_COLORS.length];
  return [c[0], c[1], c[2]];
}

/**
 * Diverging blue - grey - red ramp, t in [0, 1] (0.5 = neutral).
 * @param {number} t @returns {[number, number, number]}
 */
export function divergingRGB(t) {
  const x = Math.max(-1, Math.min(1, (Number.isFinite(t) ? t : 0.5) * 2 - 1));
  if (x >= 0) return [Math.round(150 + 105 * x), Math.round(150 - 90 * x), Math.round(150 - 100 * x)];
  return [Math.round(150 + 100 * x), Math.round(150 + 40 * x), Math.round(150 - 105 * x)];
}

/**
 * Colour scale for a field.
 * @param {string} field
 * @param {ArrayLike<number>} values
 * @param {{lo?: number | null, hi?: number | null, mask?: Uint8Array | null}} [o]
 * @returns {{field: string, type: 'cat' | 'seq' | 'div', lo: number, hi: number, categories: number[], rgb: (v: number) => [number, number, number]}}
 */
export function colorScale(field, values, o = {}) {
  if (isCategorical(field)) {
    /** @type {Set<number>} */
    const seen = new Set();
    for (let i = 0; i < values.length && seen.size < 64; i++) if (Number.isFinite(values[i])) seen.add(values[i]);
    const categories = Array.from(seen).sort((a, b) => a - b);
    return { field, type: 'cat', lo: categories[0] ?? 0, hi: categories[categories.length - 1] ?? 1, categories, rgb: (v) => (Number.isFinite(v) ? categoryRGB(v < 0 ? CAT_COLORS.length - 2 : v) : [90, 90, 90]) };
  }
  let [lo, hi] = robustRange(values, o.mask || null);
  const div = isDiverging(field);
  if (div) {
    const m = Math.max(Math.abs(lo), Math.abs(hi));
    lo = -m;
    hi = m;
  }
  if (o.lo !== null && o.lo !== undefined && Number.isFinite(o.lo)) lo = o.lo;
  if (o.hi !== null && o.hi !== undefined && Number.isFinite(o.hi)) hi = o.hi;
  if (!(hi > lo)) hi = lo + 1;
  const span = hi - lo;
  const f = div ? divergingRGB : rampRGB;
  return { field, type: div ? 'div' : 'seq', lo, hi, categories: [], rgb: (v) => (Number.isFinite(v) ? f((v - lo) / span) : [90, 90, 90]) };
}

/**
 * Packed little-endian RGBA (ImageData Uint32 layout: 0xAABBGGRR).
 * @param {ArrayLike<number>} values
 * @param {(v: number) => [number, number, number]} rgb
 * @param {number} [alpha] 0..255
 */
export function packColors(values, rgb, alpha = 255) {
  const out = new Uint32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const [r, g, b] = rgb(values[i]);
    out[i] = ((alpha & 255) << 24 | (b & 255) << 16 | (g & 255) << 8 | (r & 255)) >>> 0;
  }
  return out;
}

/**
 * packColors for a colorScale, fast: continuous scales through a 1024-entry lookup table (colour steps below what
 * the eye resolves), categorical ones memoised per value. ~10x faster than packColors on 380k lidar points.
 * @param {ArrayLike<number>} values @param {ReturnType<typeof colorScale>} scale @param {number} [alpha]
 */
export function packColorsFast(values, scale, alpha = 255) {
  const out = new Uint32Array(values.length);
  const pack = (/** @type {[number, number, number]} */ c) => ((alpha & 255) << 24 | (c[2] & 255) << 16 | (c[1] & 255) << 8 | (c[0] & 255)) >>> 0;
  const none = pack(scale.rgb(NaN));
  if (scale.type === 'cat') {
    /** @type {Map<number, number>} */
    const memo = new Map();
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (!Number.isFinite(v)) { out[i] = none; continue; }
      let c = memo.get(v);
      if (c === undefined) { c = pack(scale.rgb(v)); memo.set(v, c); }
      out[i] = c;
    }
    return out;
  }
  const N = 1024;
  const lut = new Uint32Array(N);
  const lo = scale.lo, span = scale.hi - scale.lo;
  for (let k = 0; k < N; k++) lut[k] = pack(scale.rgb(lo + (k / (N - 1)) * span));
  const below = pack(scale.rgb(lo - Math.abs(span))), above = pack(scale.rgb(lo + 2 * Math.abs(span)));
  const f = (N - 1) / span;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!(v === v)) { out[i] = none; continue; }           // NaN
    const t = (v - lo) * f;
    out[i] = t < 0 ? below : t > N - 1 ? above : lut[(t + 0.5) | 0];
  }
  return out;
}

/** @param {number} c packed colour @returns {string} css */
export function packedToCss(c) {
  return `rgb(${c & 255},${(c >>> 8) & 255},${(c >>> 16) & 255})`;
}

/**
 * Point sizes in pixels (1 = smallest) from a field, or constant.
 * @param {ArrayLike<number> | null} values @param {number} base @param {number} [maxExtra]
 */
export function pointSizes(values, base, maxExtra = 3) {
  const n = values ? values.length : 0;
  const out = new Uint8Array(n);
  if (!values) return out;
  const [lo, hi] = robustRange(values);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    const t = Number.isFinite(v) ? Math.max(0, Math.min(1, (v - lo) / (hi - lo))) : 0;
    out[i] = Math.max(1, Math.round(base + t * maxExtra));
  }
  return out;
}

/**
 * Nice legend ticks between lo and hi.
 * @param {number} lo @param {number} hi @param {number} [n]
 */
export function legendTicks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / Math.max(1, n - 1);
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  const step = (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : +v.toPrecision(12));
  return out;
}

/**
 * @typedef {{field: string, min: number | null, max: number | null}} RangeFilter
 */

/**
 * Mask of points passing all range filters on fields this cloud has (other filters do not apply).
 * @param {Cloud} cloud @param {RangeFilter[]} filters
 * @returns {Uint8Array}
 */
export function filterMask(cloud, filters) {
  const m = new Uint8Array(cloud.n).fill(1);
  for (const f of filters || []) {
    const col = cloud.cols[f.field];
    if (!col) continue;
    const lo = f.min === null || f.min === undefined || !Number.isFinite(f.min) ? -Infinity : f.min;
    const hi = f.max === null || f.max === undefined || !Number.isFinite(f.max) ? Infinity : f.max;
    for (let i = 0; i < cloud.n; i++) {
      if (!m[i]) continue;
      const v = col[i];
      if (!(Number.isFinite(v) && v >= lo && v <= hi)) m[i] = 0;
    }
  }
  return m;
}

/** Backend `where` parameter for the stats routes. @param {RangeFilter[]} filters @param {string[]} columns */
export function whereParam(filters, columns) {
  return (filters || []).filter((f) => columns.includes(f.field) && (Number.isFinite(f.min) || Number.isFinite(f.max)))
    .map((f) => `${f.field}:${Number.isFinite(f.min) ? f.min : ''}:${Number.isFinite(f.max) ? f.max : ''}`).join(';');
}

/** @param {Uint8Array} mask */
export function countMask(mask) {
  let n = 0;
  for (let i = 0; i < mask.length; i++) n += mask[i];
  return n;
}

/**
 * Orbit camera around a target: yaw about +z, pitch above the ground plane, distance, vertical FOV.
 * Returns a projector to screen pixels (null when behind the camera).
 * @param {{yaw: number, pitch: number, dist: number, target: [number, number, number], fov?: number}} cam
 * @param {number} W @param {number} H
 */
export function orbitProjector(cam, W, H) {
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  // eye = target + dist * (dir from target to eye)
  const ex = cam.target[0] + cam.dist * cp * cy;
  const ey = cam.target[1] + cam.dist * cp * sy;
  const ez = cam.target[2] + cam.dist * sp;
  // forward f = target - eye (unit), right r = f x z, up u = r x f
  let fx = cam.target[0] - ex, fy = cam.target[1] - ey, fz = cam.target[2] - ez;
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let rx = fy, ry = -fx, rz = 0;
  const rl = Math.hypot(rx, ry) || 1;
  rx /= rl; ry /= rl;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  const focal = (H / 2) / Math.tan(((cam.fov ?? 50) * Math.PI) / 360);
  return {
    eye: [ex, ey, ez],
    /** @param {number} x @param {number} y @param {number} z @returns {[number, number, number] | null} */
    project(x, y, z) {
      const dx = x - ex, dy = y - ey, dz = z - ez;
      const d = dx * fx + dy * fy + dz * fz;
      if (d < 0.1) return null;
      const sx = W / 2 + (focal * (dx * rx + dy * ry + dz * rz)) / d;
      const syy = H / 2 - (focal * (dx * ux + dy * uy + dz * uz)) / d;
      return [sx, syy, d];
    },
    focal,
  };
}

/**
 * Nearest visible point to a screen position.
 * @param {Float32Array} sx @param {Float32Array} sy @param {Uint8Array} visible
 * @param {number} x @param {number} y @param {number} [maxPx]
 * @returns {number} index or -1
 */
export function nearestScreenPoint(sx, sy, visible, x, y, maxPx = 6) {
  let best = -1;
  let bd = maxPx * maxPx;
  for (let i = 0; i < sx.length; i++) {
    if (!visible[i]) continue;
    const dx = sx[i] - x, dy = sy[i] - y;
    const d = dx * dx + dy * dy;
    if (d <= bd) { bd = d; best = i; }
  }
  return best;
}

/**
 * Statistics presets ("how to distinguish objects" views). `sensor` is the sensor kind they need.
 */
export const STATS_PRESETS = [
  { id: 'doppler_az', label: 'Doppler vs azimuth (static-world curve)', kind: 'radar', x: 'azimuth_deg', y: 'radial_velocity', group: 'device_role', curve: 'static', fallbackY: 'radial_velocity_over_ground' },
  { id: 'vrog_az', label: 'v_r_og vs azimuth by class', kind: 'radar', x: 'azimuth_deg', y: 'radial_velocity_over_ground', group: 'box_class', curve: 'static' },
  { id: 'rcs_range', label: 'RCS vs range by class', kind: 'radar', x: 'range_m', y: 'rcs', group: 'box_class' },
  { id: 'snr_range', label: 'SNR vs range', kind: 'radar', x: 'range_m', y: 'signal_to_noise_ratio', group: 'box_class' },
  { id: 'ego_res', label: 'Ego-compensation residual vs sensor azimuth', kind: 'radar', x: 'sensor_azimuth_deg', y: 'ego_comp_residual_mps', group: 'device_role' },
  { id: 'z_range_radar', label: 'Radar z vs range (elevation quality)', kind: 'radar', x: 'range_m', y: 'z', group: 'box_class' },
  { id: 'int_range', label: 'Lidar intensity vs range by class', kind: 'lidar', x: 'range_m', y: 'intensity', group: 'box_class' },
  { id: 'hag_range', label: 'Lidar height above ground vs range', kind: 'lidar', x: 'range_m', y: 'height_above_ground_m', group: 'box_class' },
];

/**
 * Query parameters for a scatter preset on a sensor with the given columns.
 * @param {typeof STATS_PRESETS[number]} p @param {string} sensor @param {string[]} columns
 */
export function presetQuery(p, sensor, columns) {
  const y = columns.includes(p.y) ? p.y : p.fallbackY && columns.includes(p.fallbackY) ? p.fallbackY : p.y;
  /** @type {Record<string, string>} */
  const q = { sensor, x: p.x, y, group: p.group };
  if (p.curve) q.curve = p.curve;
  return q;
}

/**
 * Human formatting of a field value with its unit.
 * @param {any} v @param {string} [unit]
 */
export function fmtField(v, unit) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v !== 'number') return String(v);
  if (!Number.isFinite(v)) return 'NaN';
  const a = Math.abs(v);
  const s = Number.isInteger(v) && a < 1e6 ? String(v) : a >= 100 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
  return unit && unit !== 'id' && unit !== '0/1' && unit !== 'class' ? `${s} ${unit}` : s;
}

/**
 * Category label for legend entries.
 * @param {string} field @param {number} v @param {{classes?: string[], tags?: Record<string, string> | null, devices?: any[]}} ctx
 */
export function categoryLabel(field, v, ctx) {
  if (field === 'box_class') return v < 0 ? 'outside GT' : (ctx.classes || [])[v] ?? String(v);
  if (field === 'synthetic_tag') return (ctx.tags || {})[String(v)] ?? String(v);
  if (field === 'device_role') {
    const d = (ctx.devices || []).find((x) => Number(x.role) === v);
    return d ? `${v} ${d.id}` : String(v);
  }
  if (field === 'is_static') return v ? 'static' : 'moving';
  if (field === 'model_used') return v ? 'used by the model' : 'not used';
  if (field === 'scan_age') return v === 0 ? 'scan 0 (newest)' : `scan ${v}`;
  if (field === 'gt_id') return v < 0 ? 'none' : `gt ${v}`;
  return String(v);
}
