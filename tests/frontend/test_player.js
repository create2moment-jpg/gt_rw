// @ts-check
/** Sensor player pure logic (js/tabs/ext/player_logic.js). */
import { describe, it, expect } from './runner.js';

/**
 * Build a GTPC buffer like the backend: magic, u32 header length, JSON header padded to 4 bytes, float32 columns.
 * @param {string[]} columns @param {number[][]} colValues
 */
function gtpc(columns, colValues) {
  const n = colValues[0].length;
  let hj = new TextEncoder().encode(JSON.stringify({ sensor: 'radar', kind: 'radar', count: n, total: n, stride: 1, columns, column_kinds: columns.map(() => 'raw'), units: columns.map(() => '') }));
  const pad = (4 - (hj.length % 4)) % 4;
  const padded = new Uint8Array(hj.length + pad).fill(32);
  padded.set(hj);
  hj = padded;
  const buf = new ArrayBuffer(8 + hj.length + 4 * n * columns.length);
  const u8 = new Uint8Array(buf);
  u8.set([0x47, 0x54, 0x50, 0x43]);
  new DataView(buf).setUint32(4, hj.length, true);
  u8.set(hj, 8);
  const f = new Float32Array(buf, 8 + hj.length, n * columns.length);
  colValues.forEach((col, j) => f.set(col, j * n));
  return buf;
}

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/player_logic.js');

  describe('player.parseCloud', () => {
    it('reads header and column-major float32 columns', () => {
      const c = P.parseCloud(gtpc(['x', 'y', 'rcs'], [[1, 2, 3], [4, 5, 6], [-10, NaN, 30]]));
      expect(c.n).toBe(3);
      expect(c.header.columns).toEqual(['x', 'y', 'rcs']);
      expect(Array.from(c.cols.y)).toEqual([4, 5, 6]);
      expect(Number.isNaN(c.cols.rcs[1])).toBe(true);
    });
    it('rejects other payloads and truncation', () => {
      expect(() => P.parseCloud(new ArrayBuffer(16))).toThrow();
      const b = gtpc(['x'], [[1, 2]]);
      expect(() => P.parseCloud(b.slice(0, b.byteLength - 4))).toThrow();
    });
  });

  describe('player colour scales', () => {
    it('categorical fields get swatches, NaN grey', () => {
      const s = P.colorScale('device_role', [0, 1, 1, 4, NaN]);
      expect(s.type).toBe('cat');
      expect(s.categories).toEqual([0, 1, 4]);
      expect(s.rgb(NaN)).toEqual([90, 90, 90]);
      expect(s.rgb(1)).toEqual(P.categoryRGB(1));
    });
    it('velocity fields use a symmetric diverging scale', () => {
      const s = P.colorScale('radial_velocity_over_ground', [-2, -1, 0, 1, 8, 8, 8]);
      expect(s.type).toBe('div');
      expect(s.lo).toBe(-s.hi);
      expect(s.rgb(0)).toEqual(P.divergingRGB(0.5));
    });
    it('manual range overrides the automatic one', () => {
      const s = P.colorScale('rcs', [0, 10, 20], { lo: -5, hi: 5 });
      expect([s.lo, s.hi]).toEqual([-5, 5]);
      expect(s.type).toBe('seq');
    });
    it('packs RGBA little-endian for ImageData', () => {
      const c = P.packColors([0], () => [1, 2, 3]);
      expect(c[0]).toBe(((255 << 24) | (3 << 16) | (2 << 8) | 1) >>> 0);
      expect(P.packedToCss(c[0])).toBe('rgb(1,2,3)');
    });
    it('legend ticks are nice numbers inside the range', () => {
      expect(P.legendTicks(0, 10, 6)).toEqual([0, 2, 4, 6, 8, 10]);
      const t = P.legendTicks(-22.4, 22.4, 5);
      expect(t[0] >= -22.4 && t[t.length - 1] <= 22.4).toBe(true);
      expect(t).toContain(0);
    });
    it('robust range clips outliers', () => {
      const v = Array.from({ length: 100 }, (_, i) => i);
      v.push(1e6);
      const [lo, hi] = P.robustRange(v);
      expect(lo).toBe(2);
      expect(hi < 1000).toBe(true);
    });
  });

  describe('player filters and sizes', () => {
    const cloud = P.parseCloud(gtpc(['x', 'rcs', 'abs_vr_og'], [[0, 1, 2, 3], [-5, 5, 15, NaN], [0, 2, 0.2, 3]]));
    it('range filters combine and skip unknown fields', () => {
      const m = P.filterMask(cloud, [{ field: 'rcs', min: 0, max: null }, { field: 'abs_vr_og', min: 1, max: null }, { field: 'intensity', min: 9, max: 9 }]);
      expect(Array.from(m)).toEqual([0, 1, 0, 0]);
      expect(P.countMask(m)).toBe(1);
    });
    it('where parameter only for fields of the sensor', () => {
      expect(P.whereParam([{ field: 'rcs', min: 0, max: null }, { field: 'intensity', min: 1, max: 2 }], cloud.header.columns)).toBe('rcs:0:');
    });
    it('sizes grow with the field', () => {
      const s = P.pointSizes([0, 5, 10], 1, 3);
      expect(s[0] < s[2]).toBe(true);
      expect(s[0] >= 1).toBe(true);
    });
  });

  describe('player 3D projection and picking', () => {
    it('the orbit target projects to the screen centre, points behind the camera are dropped', () => {
      const P3 = P.orbitProjector({ yaw: Math.PI, pitch: 0.3, dist: 50, target: [10, 0, 0], fov: 50 }, 400, 300);
      const c = P3.project(10, 0, 0);
      expect(c !== null).toBe(true);
      expect(/** @type {number[]} */ (c)[0]).toBeCloseTo(200, 1e-6);
      expect(/** @type {number[]} */ (c)[1]).toBeCloseTo(150, 1e-6);
      expect(P3.project(P3.eye[0] - 20, 0, P3.eye[2])).toBeNull();
      // +z is up on screen
      const up = /** @type {number[]} */ (P3.project(10, 0, 5));
      expect(up[1] < 150).toBe(true);
    });
    it('nearest screen point respects visibility and radius', () => {
      const sx = new Float32Array([10, 20, 30]), sy = new Float32Array([10, 10, 10]);
      expect(P.nearestScreenPoint(sx, sy, new Uint8Array([1, 1, 1]), 21, 11, 5)).toBe(1);
      expect(P.nearestScreenPoint(sx, sy, new Uint8Array([1, 0, 1]), 21, 11, 5)).toBe(-1);
    });
  });

  describe('player presets and formatting', () => {
    it('Doppler preset falls back to v_r_og without the raw field', () => {
      const p = P.STATS_PRESETS.find((x) => x.id === 'doppler_az');
      expect(P.presetQuery(/** @type {any} */ (p), 'radar', ['x', 'radial_velocity', 'azimuth_deg']).y).toBe('radial_velocity');
      const q = P.presetQuery(/** @type {any} */ (p), 'radar', ['x', 'radial_velocity_over_ground']);
      expect(q.y).toBe('radial_velocity_over_ground');
      expect(q.curve).toBe('static');
    });
    it('formats values with units and categories with names', () => {
      expect(P.fmtField(1.23456, 'm')).toBe('1.23 m');
      expect(P.fmtField(null)).toBe('—');
      expect(P.fmtField(true)).toBe('yes');
      expect(P.categoryLabel('box_class', -1, { classes: ['car'] })).toBe('outside GT');
      expect(P.categoryLabel('box_class', 0, { classes: ['car'] })).toBe('car');
      expect(P.categoryLabel('device_role', 2, { devices: [{ role: 2, id: 'front_right' }] })).toBe('2 front_right');
      expect(P.defaultColorField('lidar', ['x', 'y', 'z', 'intensity'])).toBe('intensity');
    });
  });
}
