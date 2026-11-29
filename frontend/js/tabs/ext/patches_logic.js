// @ts-check
/**
 * Feature patches (W23) pure logic: which columns the "What it saw" strip shows, heat-patch pixels in display
 * orientation, radar points and the sample-point marker in patch coordinates, per-layer summaries.
 * Orientation (manifest.model.patches): camera crops and camera-map patches are image rows / cols (v down, u right);
 * BEV maps, the lidar window and radar points have rows = +x, cols = +y, shown like the BEV view (x up, y left).
 * No DOM access (unit tested in tests/frontend/test_patches.js).
 */
import { rampRGB } from '../../core/colors.js';

/**
 * Columns of the strip: one per camera that is valid in at least one layer (crop + its feature map), then lidar
 * (BEV window + lidar maps) and radar (points + radar maps) when present.
 * @param {any} resp /api/x/patches/.../slot/{n} response
 * @returns {Array<{key: string, kind: 'camera' | 'lidar' | 'radar' | 'map', label: string, camera?: number, maps: number[]}>}
 */
export function stripColumns(resp) {
  const layers = (resp && resp.layers) || [];
  if (!layers.length) return [];
  const first = layers[0];
  const maps = first.maps || [];
  /** @type {Array<{key: string, kind: 'camera' | 'lidar' | 'radar' | 'map', label: string, camera?: number, maps: number[]}>} */
  const cols = [];
  const used = new Set();
  (first.cameras || []).forEach((/** @type {any} */ c, ci) => {
    const anyValid = layers.some((/** @type {any} */ L) => L.cameras[ci] && L.cameras[ci].valid);
    if (!anyValid) return;
    const mine = maps.map((/** @type {any} */ m, i) => ({ m, i })).filter((x) => mapMatchesCamera(x.m, c.camera_id, ci, maps)).map((x) => x.i);
    mine.forEach((i) => used.add(i));
    cols.push({ key: `cam:${ci}`, kind: 'camera', label: c.camera_id, camera: ci, maps: mine });
  });
  // camera maps whose camera is never valid are not shown (nothing was sampled there)
  maps.forEach((/** @type {any} */ m, i) => { if (mapGroup(m) === 'camera') used.add(i); });
  const hasLidar = layers.some((/** @type {any} */ L) => L.lidar);
  const lidarMaps = maps.map((/** @type {any} */ m, i) => ({ m, i })).filter((x) => !used.has(x.i) && mapGroup(x.m) === 'lidar').map((x) => x.i);
  if (hasLidar || lidarMaps.length) {
    lidarMaps.forEach((i) => used.add(i));
    cols.push({ key: 'lidar', kind: 'lidar', label: 'lidar', maps: lidarMaps });
  }
  const hasRadar = layers.some((/** @type {any} */ L) => L.radar);
  const radarMaps = maps.map((/** @type {any} */ m, i) => ({ m, i })).filter((x) => !used.has(x.i) && mapGroup(x.m) === 'radar').map((x) => x.i);
  if (hasRadar || radarMaps.length) {
    radarMaps.forEach((i) => used.add(i));
    cols.push({ key: 'radar', kind: 'radar', label: 'radar', maps: radarMaps });
  }
  const rest = maps.map((/** @type {any} */ _m, i) => i).filter((i) => !used.has(i));
  if (rest.length) cols.push({ key: 'maps', kind: 'map', label: 'other maps', maps: rest });
  return cols;
}

/**
 * camera | lidar | radar | other for a feature map entry of the response.
 * @param {any} m
 */
export function mapGroup(m) {
  const s = String(m.sensor || '').toLowerCase();
  const k = String(m.kind || '').toLowerCase();
  const id = String(m.map_id || '').toLowerCase();
  if (k === 'camera') return 'camera';
  if (s.includes('radar') || id.includes('radar')) return 'radar';
  if (s.includes('lidar') || id.includes('lidar')) return 'lidar';
  if (k === 'bev') return 'lidar';
  return 'other';
}

/**
 * @param {any} m map entry @param {string} camId @param {number} ci @param {any[]} maps
 */
function mapMatchesCamera(m, camId, ci, maps) {
  if (mapGroup(m) !== 'camera') return false;
  if (m.sensor) return m.sensor === camId;
  if (String(m.map_id || '').startsWith(camId)) return true;
  const camMaps = maps.filter((x) => mapGroup(x) === 'camera');
  return camMaps.indexOf(m) === ci;
}

/** @param {any} m */
export function isBevMap(m) {
  return mapGroup(m) !== 'camera';
}

/**
 * Largest valid norm over all layers and maps (absolute colour scale of the strip).
 * @param {any} resp
 */
export function normMax(resp) {
  let mx = 0;
  for (const L of (resp && resp.layers) || []) {
    for (const m of L.maps || []) {
      if (!m.valid || !m.grid) continue;
      for (const row of m.grid) for (const v of row) if (Number.isFinite(v) && v > mx) mx = v;
    }
  }
  return mx;
}

/**
 * RGBA pixels of an r x r grid in display orientation.
 * @param {number[][]} grid rows x cols @param {{bev?: boolean, vmax?: number, vmin?: number}} [o]
 * @returns {{w: number, h: number, data: Uint8ClampedArray}}
 */
export function heatPixels(grid, o = {}) {
  const h = grid.length;
  const w = h ? grid[0].length : 0;
  const data = new Uint8ClampedArray(w * h * 4);
  let vmax = o.vmax;
  if (vmax === undefined) { vmax = 0; for (const row of grid) for (const v of row) if (Number.isFinite(v) && v > vmax) vmax = v; }
  const vmin = o.vmin ?? 0;
  const span = Math.max(1e-9, vmax - vmin);
  for (let i = 0; i < h; i++) {
    for (let j = 0; j < w; j++) {
      // BEV: row = +x (up on screen), col = +y (left on screen)
      const di = o.bev ? h - 1 - i : i;
      const dj = o.bev ? w - 1 - j : j;
      const v = grid[i][j];
      const k = (di * w + dj) * 4;
      if (!Number.isFinite(v)) { data[k + 3] = 0; continue; }
      const [r, g, b] = rampRGB((v - vmin) / span);
      data[k] = r; data[k + 1] = g; data[k + 2] = b; data[k + 3] = 255;
    }
  }
  return { w, h, data };
}

/**
 * Canvas position of a radar point (dx, dy relative to the sample point) in a square window of `size` px covering
 * bev_m metres: x forward = up, y left = left. Null when outside the window.
 * @param {{dx?: number | null, dy?: number | null}} p @param {number} bevM @param {number} size
 */
export function radarToCanvas(p, bevM, size) {
  if (p.dx === null || p.dx === undefined || p.dy === null || p.dy === undefined) return null;
  const half = bevM / 2;
  if (Math.abs(p.dx) > half + 1e-6 || Math.abs(p.dy) > half + 1e-6) return null;
  return { x: size / 2 - (p.dy / bevM) * size, y: size / 2 - (p.dx / bevM) * size };
}

/**
 * Marker position (pixels) of the sample point in a crop drawn at `size` px.
 * @param {number[] | null} marker [fx, fy] in [0, 1] @param {number} size
 */
export function markerPx(marker, size) {
  if (!marker || marker.length < 2 || !Number.isFinite(marker[0]) || !Number.isFinite(marker[1])) return null;
  return { x: marker[0] * size, y: marker[1] * size };
}

/** Synthetic tags drawn as ghosts (mirror ghost, multipath ghost, doppler alias). */
export const GHOST_TAGS = new Set([3, 4, 7]);

/**
 * One line per layer: what the query saw per sensor.
 * @param {any} resp
 * @returns {string[]}
 */
export function sawLines(resp) {
  return ((resp && resp.summary) || []).map((/** @type {any} */ s) => {
    const parts = [];
    parts.push(`${s.cameras_valid} camera crop${s.cameras_valid === 1 ? '' : 's'}`);
    if (s.lidar_points !== null && s.lidar_points !== undefined) parts.push(`${s.lidar_points} lidar pts`);
    if (s.radar_points !== null && s.radar_points !== undefined) parts.push(`${s.radar_points} radar pts`);
    if (s.strongest_map) parts.push(`strongest ${s.strongest_map} ${Number(s.strongest_value).toFixed(2)}`);
    return `L${s.layer}: ${parts.join(' · ')}`;
  });
}

/**
 * Verdict hint from the patches of the last layer: a sensor-dominant sample whose other sensors saw nothing.
 * @param {any} resp
 * @returns {string | null}
 */
export function patchHint(resp) {
  const L = resp && resp.layers && resp.layers[resp.layers.length - 1];
  if (!L) return null;
  const lidar = L.lidar ? L.lidar.total : null;
  const radar = L.radar ? L.radar.n : null;
  const ghosts = L.radar ? L.radar.points.filter((/** @type {any} */ p) => GHOST_TAGS.has(p.tag)).length : 0;
  const maps = (L.maps || []).filter((/** @type {any} */ m) => m.valid && m.center_val !== null);
  const best = maps.length ? maps.reduce((a, b) => (b.center_val > a.center_val ? b : a)) : null;
  const g = best ? mapGroup(best) : null;
  if (g === 'radar' && radar && lidar === 0) return `Radar-driven: ${radar} radar point(s)${ghosts ? ` (${ghosts} tagged ghost)` : ''} but the lidar window is empty.`;
  if (g === 'camera' && lidar === 0 && !radar) return 'Camera-driven: the camera features fire but neither lidar nor radar has a point in the window.';
  if (g === 'camera' && lidar === null && !radar) return 'Camera-driven: the camera features fire but radar has no point in the window.';
  return null;
}
