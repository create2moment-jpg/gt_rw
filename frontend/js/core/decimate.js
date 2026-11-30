// @ts-check
/**
 * Point budget for drawing (W25 player.*.max_points, player.decimation) and the settings filters (range, height,
 * intensity, ROI). Pure, O(n) per call, in place on a 0/1 mask copy; the cloud itself stays complete (statistics,
 * picking of visible points).
 *
 * Strategies:
 *   uniform           every k-th visible point
 *   range-stratified  equal budget per range band (0-10-20-40-80-160-inf m), unused budget flows to fuller bands,
 *                     so far points survive (a uniform cut thins the far field first in practice: it is sparse)
 *   keep-in-boxes     every visible point inside a box (BEV footprint and height), the rest uniform
 */

export const STRATEGIES = ['uniform', 'range-stratified', 'keep-in-boxes'];
export const BANDS = [10, 20, 40, 80, 160, Infinity];

/** Visible count of a mask. @param {Uint8Array} m */
export function count(m) {
  let n = 0;
  for (let i = 0; i < m.length; i++) n += m[i];
  return n;
}

/** Keep `keep` of the `n` set entries of `idx` (positions into mask) evenly. @param {Uint8Array} out @param {Int32Array | number[]} idx @param {number} n @param {number} keep */
function keepEvenly(out, idx, n, keep) {
  if (keep >= n) { for (let k = 0; k < n; k++) out[idx[k]] = 1; return n; }
  if (keep <= 0) return 0;
  let last = -1;
  let kept = 0;
  for (let k = 0; k < n; k++) {
    const slot = Math.floor((k * keep) / n);
    if (slot !== last) { out[idx[k]] = 1; last = slot; kept++; }
  }
  return kept;
}

/**
 * @param {Uint8Array} mask 0/1 visible
 * @param {ArrayLike<number>} xs @param {ArrayLike<number>} ys @param {ArrayLike<number> | null} zs
 * @param {number} max budget
 * @param {string} strategy
 * @param {Array<{center: number[], size: number[], yaw: number}>} [boxes]
 * @returns {{mask: Uint8Array, visible: number, kept: number, decimated: boolean}}
 */
export function decimate(mask, xs, ys, zs, max, strategy, boxes = []) {
  const visible = count(mask);
  if (!(max > 0) || visible <= max) return { mask, visible, kept: visible, decimated: false };
  const n = mask.length;
  const out = new Uint8Array(n);
  if (strategy === 'range-stratified') {
    const nb = BANDS.length;
    const band = new Uint8Array(n);
    const per = new Int32Array(nb);
    for (let i = 0; i < n; i++) {
      if (!mask[i]) continue;
      const r = Math.sqrt(xs[i] * xs[i] + ys[i] * ys[i]);
      let b = 0;
      while (r > BANDS[b]) b++;
      band[i] = b;
      per[b]++;
    }
    // water-filling: equal share per band, leftovers to bands that have more points
    const quota = new Int32Array(nb);
    let left = max;
    let open = Array.from({ length: nb }, (_, b) => b).filter((b) => per[b] > 0);
    while (left > 0 && open.length) {
      const share = Math.max(1, Math.floor(left / open.length));
      const next = [];
      for (const b of open) {
        const give = Math.min(share, per[b] - quota[b], left);
        quota[b] += give;
        left -= give;
        if (quota[b] < per[b]) next.push(b);
        if (left <= 0) break;
      }
      if (next.length === open.length && share === 1 && left > 0 && next.length > left) break;
      open = next;
    }
    const idx = Array.from({ length: nb }, (_, b) => new Int32Array(per[b]));
    const fill = new Int32Array(nb);
    for (let i = 0; i < n; i++) if (mask[i]) { const b = band[i]; idx[b][fill[b]++] = i; }
    let kept = 0;
    for (let b = 0; b < nb; b++) kept += keepEvenly(out, idx[b], per[b], quota[b]);
    return { mask: out, visible, kept, decimated: true };
  }
  if (strategy === 'keep-in-boxes' && boxes.length) {
    const bx = boxes.map((b) => ({ cx: b.center[0], cy: b.center[1], cz: b.center[2] ?? 0, c: Math.cos(b.yaw), s: Math.sin(b.yaw),
      hl: b.size[0] / 2 + 0.2, hw: b.size[1] / 2 + 0.2, hh: (b.size[2] ?? 4) / 2 + 0.3, rr: (Math.hypot(b.size[0], b.size[1]) / 2 + 0.3) ** 2 }));
    const rest = new Int32Array(visible);
    let nr = 0, kept = 0;
    for (let i = 0; i < n; i++) {
      if (!mask[i]) continue;
      const x = xs[i], y = ys[i];
      let inside = false;
      for (const b of bx) {
        const dx = x - b.cx, dy = y - b.cy;
        if (dx * dx + dy * dy > b.rr) continue;
        const lx = dx * b.c + dy * b.s, ly = -dx * b.s + dy * b.c;
        if (Math.abs(lx) <= b.hl && Math.abs(ly) <= b.hw && (!zs || Math.abs(zs[i] - b.cz) <= b.hh)) { inside = true; break; }
      }
      if (inside && kept < max) { out[i] = 1; kept++; } else rest[nr++] = i;
    }
    kept += keepEvenly(out, rest, nr, max - kept);
    return { mask: out, visible, kept, decimated: true };
  }
  const idx = new Int32Array(visible);
  let k = 0;
  for (let i = 0; i < n; i++) if (mask[i]) idx[k++] = i;
  const kept = keepEvenly(out, idx, visible, max);
  return { mask: out, visible, kept, decimated: true };
}

/**
 * Settings filters on top of a mask (in place): max range, height window, min intensity, ROI [x0, x1, y0, y1].
 * Fields a cloud does not have are not filtered (intensity on radar).
 * @param {Uint8Array} mask @param {Record<string, ArrayLike<number>>} cols
 * @param {{maxRange?: number | null, minZ?: number | null, maxZ?: number | null, minIntensity?: number | null, roi?: number[] | null}} f
 */
export function applyFilters(mask, cols, f) {
  const xs = cols.x, ys = cols.y, zs = cols.z;
  const inten = cols.intensity || cols.reflectivity || null;
  const r2 = f.maxRange ? f.maxRange * f.maxRange : 0;
  const roi = f.roi && f.roi.length === 4 ? f.roi : null;
  const hasZ = zs && (f.minZ !== null && f.minZ !== undefined || f.maxZ !== null && f.maxZ !== undefined);
  const minI = inten && f.minIntensity !== null && f.minIntensity !== undefined ? f.minIntensity : null;
  if (!r2 && !roi && !hasZ && minI === null) return mask;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const x = xs[i], y = ys[i];
    if (r2 && x * x + y * y > r2) { mask[i] = 0; continue; }
    if (roi && (x < roi[0] || x > roi[1] || y < roi[2] || y > roi[3])) { mask[i] = 0; continue; }
    if (hasZ) {
      const z = zs[i];
      if ((f.minZ !== null && f.minZ !== undefined && z < f.minZ) || (f.maxZ !== null && f.maxZ !== undefined && z > f.maxZ)) { mask[i] = 0; continue; }
    }
    if (minI !== null && inten && !(inten[i] >= minI)) mask[i] = 0;
  }
  return mask;
}
