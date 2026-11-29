// @ts-check
/** Feature-patch pure logic (js/tabs/ext/patches_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/patches_logic.js');
  const grid = (/** @type {number} */ v) => [[v, v, v], [v, v, v], [v, v, v]];
  const maps = [
    { map: 0, map_id: 'cam_a_s16', kind: 'camera', sensor: 'cam_a', valid: true, grid: grid(2), center_val: 2 },
    { map: 1, map_id: 'cam_b_s16', kind: 'camera', sensor: 'cam_b', valid: false, grid: null, center_val: null },
    { map: 2, map_id: 'lidar_s4', kind: 'bev', sensor: 'lidar', valid: true, grid: grid(1), center_val: 1 },
    { map: 3, map_id: 'radar_bev_s8', kind: 'bev', sensor: 'radar', valid: true, grid: [[0, 0, 0], [0, 7, 0], [0, 0, 9]], center_val: 7 },
  ];
  const layer = (/** @type {number} */ l, /** @type {boolean} */ bValid) => ({
    layer: l,
    cameras: [{ camera: 0, camera_id: 'cam_a', valid: true, marker: [0.5, 0.5], png: 'data:' }, { camera: 1, camera_id: 'cam_b', valid: bValid, marker: null, png: null }],
    maps,
    lidar: { r: 3, total: 0, max: 0, grid: grid(0), bev_m: 8 },
    radar: { n: 2, bev_m: 8, points: [{ dx: 1, dy: 0, tag: 3 }, { dx: -2, dy: 2, tag: 1 }] },
  });
  const resp = { available: true, layers: [layer(0, false), layer(1, false)], summary: [{ layer: 0, cameras_valid: 1, lidar_points: 0, radar_points: 2, strongest_map: 'radar_bev_s8', strongest_value: 7 }] };

  describe('patches.columns', () => {
    it('cameras with a valid layer, then lidar and radar with their maps', () => {
      const cols = P.stripColumns(resp);
      expect(cols.map((/** @type {any} */ c) => c.key)).toEqual(['cam:0', 'lidar', 'radar']);
      expect(cols[0].maps).toEqual([0]);
      expect(cols[1].maps).toEqual([2]);
      expect(cols[2].maps).toEqual([3]);
      const cols2 = P.stripColumns({ layers: [layer(0, false), layer(1, true)] });
      expect(cols2.map((/** @type {any} */ c) => c.key)).toEqual(['cam:0', 'cam:1', 'lidar', 'radar']);
      expect(P.stripColumns({ layers: [] })).toEqual([]);
    });
    it('map groups', () => {
      expect(maps.map((m) => P.mapGroup(m))).toEqual(['camera', 'camera', 'lidar', 'radar']);
      expect(P.isBevMap(maps[0])).toBe(false);
      expect(P.isBevMap(maps[3])).toBe(true);
    });
  });

  describe('patches.pixels', () => {
    it('heat pixels in display orientation (BEV: x up, y left)', () => {
      const g = [[1, 2], [3, 4]];     // rows = +x, cols = +y
      const plain = P.heatPixels(g, { vmax: 4 });
      const bev = P.heatPixels(g, { vmax: 4, bev: true });
      expect([plain.w, plain.h, plain.data.length]).toEqual([2, 2, 16]);
      // the max cell (row 1, col 1) is top-left in BEV display, bottom-right in image display
      expect(Array.from(bev.data.slice(0, 4))).toEqual(Array.from(plain.data.slice(12, 16)));
      const nan = P.heatPixels([[NaN]], { vmax: 1 });
      expect(nan.data[3]).toBe(0);
    });
    it('global norm max over valid maps', () => {
      expect(P.normMax(resp)).toBe(9);
      expect(P.normMax(null)).toBe(0);
    });
    it('radar points and the marker in patch pixels', () => {
      expect(P.radarToCanvas({ dx: 0, dy: 0 }, 8, 100)).toEqual({ x: 50, y: 50 });
      expect(P.radarToCanvas({ dx: 2, dy: 2 }, 8, 100)).toEqual({ x: 25, y: 25 });   // ahead-left -> up-left
      expect(P.radarToCanvas({ dx: 5, dy: 0 }, 8, 100)).toBeNull();
      expect(P.radarToCanvas({ dx: null, dy: 0 }, 8, 100)).toBeNull();
      expect(P.markerPx([0.25, 0.5], 64)).toEqual({ x: 16, y: 32 });
      expect(P.markerPx(null, 64)).toBeNull();
    });
  });

  describe('patches.summary', () => {
    it('per-layer lines and the sensor hint', () => {
      expect(P.sawLines(resp)[0]).toBe('L0: 1 camera crop · 0 lidar pts · 2 radar pts · strongest radar_bev_s8 7.00');
      expect(P.patchHint(resp)).toContain('Radar-driven');
      expect(P.patchHint(resp)).toContain('1 tagged ghost');
      const cam = { layers: [{ ...layer(0, false), maps: [{ ...maps[0], center_val: 9 }, maps[2]], radar: { n: 0, bev_m: 8, points: [] } }] };
      expect(P.patchHint(cam)).toContain('Camera-driven');
      expect(P.patchHint({ layers: [] })).toBeNull();
    });
  });
}
