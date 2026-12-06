// @ts-check
/** Feature-map explorer pure logic (js/tabs/ext/featuremaps_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const F = await import(base + 'js/tabs/ext/featuremaps_logic.js');
  const RANGE = { x: [-96, 192], y: [-48, 48] };

  /** Fake tensor bundle: {name: shape}. */
  const fakeTensors = (/** @type {Record<string, number[]>} */ shapes) => ({
    names: () => Object.keys(shapes), shape: (/** @type {string} */ n) => (shapes[n] ? shapes[n].slice() : null), has: (/** @type {string} */ n) => n in shapes,
  });

  describe('featuremaps.catalog', () => {
    const model = { featureMaps: [
      { id: 'lidar_s32', sensor: 'lidar', kind: 'bev', stride: 32, fm_cell_m: 4 },
      { id: 'tv_front_s16', sensor: 'tv_front', kind: 'camera', stride: 16 },
      { id: 'radar_bev_s8', sensor: 'radar', kind: 'bev', stride: 8 },
      { id: 'lidar_s4', sensor: 'lidar', kind: 'bev', stride: 4, fm_cell_m: 2 },
    ] };
    it('groups camera before BEV, orders by sensor and stride, flags the missing tensor', () => {
      const c = F.mapCatalog({ model, tensors: fakeTensors({ 'fm.lidar_s32': [72, 24], 'fm.lidar_s4': [144, 48], 'fm.tv_front_s16': [17, 30], 'q.x': [1] }) });
      expect(c.groups.map((/** @type {any} */ g) => g.kind)).toEqual(['camera', 'bev']);
      expect(c.groups[1].maps.map((/** @type {any} */ m) => m.id)).toEqual(['lidar_s4', 'lidar_s32', 'radar_bev_s8']);
      const radar = c.maps.find((/** @type {any} */ m) => m.id === 'radar_bev_s8');
      expect(radar.present).toBe(false);
      expect(radar.shape).toBeNull();
      const l32 = c.maps.find((/** @type {any} */ m) => m.id === 'lidar_s32');
      expect([l32.present, l32.shape, l32.cellM, l32.name]).toEqual([true, [72, 24], 4, 'fm.lidar_s32']);
      expect(c.anyPresent).toBe(true);
    });
    it('without tensors presence is unknown; extra tensors not in the manifest are listed', () => {
      const none = F.mapCatalog({ model, tensors: null });
      expect(none.maps.every((/** @type {any} */ m) => m.present === null)).toBe(true);
      expect(none.anyPresent).toBe(false);
      const extra = F.mapCatalog({ model: { featureMaps: [] }, tensors: fakeTensors({ 'fm.odd': [2, 2] }) });
      expect(extra.maps.map((/** @type {any} */ m) => [m.id, m.kind])).toEqual([['odd', null]]);
      expect(extra.groups[0].kind).toBe('other');
    });
    it('a stored tensor that is not a u8 [H, W] map is flagged and never selected', () => {
      const T = { ...fakeTensors({ 'fm.lidar_s32': [72, 24], 'fm.tv_front_s16': [1, 17, 30] }), entry: (/** @type {string} */ n) => ({ dtype: n === 'fm.lidar_s32' ? 'f16' : 'u8' }) };
      const c = F.mapCatalog({ model, tensors: T });
      const l32 = c.maps.find((/** @type {any} */ m) => m.id === 'lidar_s32');
      expect(l32.shape).toBeNull();
      expect(l32.problem).toContain('f16');
      expect(c.maps.find((/** @type {any} */ m) => m.id === 'tv_front_s16').problem).toContain('[1, 17, 30]');
      expect(F.pickDefaultMap(c.maps, 'lidar_s32') !== 'lidar_s32').toBe(true);
      const ok = F.mapCatalog({ model, tensors: { ...fakeTensors({ 'fm.lidar_s32': [72, 24] }), entry: () => ({ dtype: 'u8' }) } });
      expect(ok.maps.find((/** @type {any} */ m) => m.id === 'lidar_s32').problem).toBeNull();
    });
    it('default selection prefers a present BEV map and keeps a valid current one', () => {
      const c = F.mapCatalog({ model, tensors: fakeTensors({ 'fm.lidar_s32': [72, 24], 'fm.tv_front_s16': [17, 30] }) });
      expect(F.pickDefaultMap(c.maps, null)).toBe('lidar_s32');
      expect(F.pickDefaultMap(c.maps, 'tv_front_s16')).toBe('tv_front_s16');
      expect(F.pickDefaultMap(c.maps, 'radar_bev_s8')).toBe('lidar_s32');   // missing tensor: not selectable
      expect(F.pickDefaultMap([], null)).toBe('');
    });
  });

  describe('featuremaps.summarize', () => {
    it('matches the backend definitions (p50 / p95 = smallest value reaching ceil(q n), saturated >= 250)', () => {
      const s = F.summarize([0, 0, 5, 255]);
      expect([s.n, s.mean, s.p50, s.p95, s.max, s.zero_frac, s.sat_frac]).toEqual([4, 65, 0, 255, 255, 0.5, 0.25]);
      expect(s.hist16[0]).toBe(3);
      expect(s.hist16[15]).toBe(1);
      const ramp = Uint8Array.from({ length: 100 }, (_, i) => i);
      const r = F.summarize(ramp);
      expect([r.p50, r.p95, r.max]).toEqual([49, 94, 99]);
      expect(r.hist16.reduce((/** @type {number} */ a, /** @type {number} */ b) => a + b, 0)).toBe(100);
      expect(F.summarize([250, 249]).sat_frac).toBe(0.5);
    });
    it('empty input', () => {
      const e = F.summarize([]);
      expect([e.n, e.mean, e.p50, e.max]).toEqual([0, null, null, null]);
      expect(e.hist16.length).toBe(16);
    });
  });

  describe('featuremaps.camera', () => {
    const meta = { stride: 16, shape: [17, 30] };
    const size = [480, 270];
    it('stride 16 on 480x270: 17 x 30 grid, the last row is clipped to the image', () => {
      const g = F.cameraGrid(meta, size);
      expect([g.sx, g.sy, g.scaled]).toEqual([16, 16, false]);
      expect(F.cameraCellRect(meta, size, 0, 0)).toEqual({ u0: 0, v0: 0, u1: 16, v1: 16 });
      expect(F.cameraCellRect(meta, size, 16, 29)).toEqual({ u0: 464, v0: 256, u1: 480, v1: 270 });
      expect(F.cameraCellRect(meta, size, 17, 0)).toBeNull();
      expect(F.cameraCellRect(meta, size, 0, -1)).toBeNull();
    });
    it('a map whose grid does not match is stretched to the image and flagged', () => {
      const g = F.cameraGrid({ stride: 16, shape: [10, 20] }, size);
      expect([g.sx, g.sy, g.scaled]).toEqual([24, 27, true]);
      expect(F.cameraCellRect({ stride: null, shape: [10, 20] }, size, 9, 19)).toEqual({ u0: 456, v0: 243, u1: 480, v1: 270 });
    });
    it('pixel -> cell', () => {
      expect(F.cameraCellAt(meta, size, 0, 0)).toEqual([0, 0]);
      expect(F.cameraCellAt(meta, size, 479, 269)).toEqual([16, 29]);
      expect(F.cameraCellAt(meta, size, 17, 33)).toEqual([2, 1]);
      expect(F.cameraCellAt(meta, size, 480, 10)).toBeNull();
      expect(F.cameraCellAt(meta, size, -1, 10)).toBeNull();
    });
  });

  describe('featuremaps.bev', () => {
    it('cell <-> world round trip with fm_cell_m (row -> x, col -> y, cell centres)', () => {
      const m = { cellM: 4 };
      expect(F.bevCellCenter(m, RANGE, 72, 24, 0, 0)).toEqual([-94, -46]);
      expect(F.bevCellCenter(m, RANGE, 72, 24, 71, 23)).toEqual([190, 46]);
      for (const [i, j] of [[0, 0], [10, 5], [71, 23], [36, 12]]) {
        const [x, y] = F.bevCellCenter(m, RANGE, 72, 24, i, j);
        expect(F.worldToBevCell(m, RANGE, 72, 24, x, y)).toEqual([i, j]);
      }
      expect(F.worldToBevCell(m, RANGE, 72, 24, 193, 0)).toBeNull();
      expect(F.worldToBevCell(m, RANGE, 72, 24, 0, -49)).toBeNull();
    });
    it('without fm_cell_m the map spans the BEV range', () => {
      const m = { cellM: null };
      const g = F.bevGeometry(m, RANGE, 6, 2);
      expect([g.cx, g.cy, g.spans]).toEqual([48, 48, true]);
      expect(F.bevCellCenter(m, RANGE, 6, 2, 0, 0)).toEqual([-72, -24]);
      expect(F.bevCellCenter(m, RANGE, 6, 2, 5, 1)).toEqual([168, 24]);
      expect(F.worldToBevCell(m, RANGE, 6, 2, -72, -24)).toEqual([0, 0]);
      expect(F.worldToBevCell(m, RANGE, 6, 2, 191.9, 47.9)).toEqual([5, 1]);
      expect(F.worldToBevCell(m, RANGE, 6, 2, 192.1, 0)).toBeNull();
    });
  });

  describe('featuremaps.diff_pool', () => {
    it('diffMaps: abs difference, mean_abs, changed_frac, size mismatch', () => {
      const d = F.diffMaps([0, 10, 200, 255], [0, 30, 100, 250]);
      expect(Array.from(d.diff)).toEqual([0, 20, 100, 5]);
      expect(d.mean_abs).toBe(31.25);
      expect(d.changed_frac).toBe(0.5);          // 20 and 100 reach the default threshold 16
      expect(d.max_abs).toBe(100);
      expect(F.diffMaps([1, 2], [1, 2, 3])).toBeNull();
      expect(F.diffMaps([], [])).toBeNull();
      expect(F.diffMaps([1, 2], [1, 3], 1).changed_frac).toBe(0.5);
    });
    it('blockMean: exact blocks and partial border blocks', () => {
      const m = Uint8Array.from([0, 10, 20, 30, 40, 50, 60, 70]);   // 2 x 4
      const b = F.blockMean(m, 2, 4, 2);
      expect([b.h, b.w, Array.from(b.data)]).toEqual([1, 2, [25, 45]]);
      const odd = F.blockMean(Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]), 3, 3, 2);   // 3 x 3 -> 2 x 2
      expect([odd.h, odd.w, Array.from(odd.data)]).toEqual([2, 2, [3, 5, 8, 9]]);
      expect(Array.from(F.blockMean(m, 2, 4, 1).data)).toEqual(Array.from(m));
    });
    it('alignFactor and multiscaleSet pool the fine map onto the coarsest grid', () => {
      expect(F.alignFactor([144, 48], [72, 24])).toBe(2);
      expect(F.alignFactor([72, 24], [72, 24])).toBe(1);
      expect(F.alignFactor([100, 30], [72, 24])).toBeNull();
      const set = F.multiscaleSet([{ id: 'b', shape: [72, 24], present: true }, { id: 'a', shape: [144, 48], present: true }, { id: 'c', shape: null, present: false }]);
      expect(set.map((/** @type {any} */ x) => [x.map.id, x.factor])).toEqual([['a', 2], ['b', 1]]);
    });
  });

  describe('featuremaps.sequence', () => {
    const manifest = { sequences: [{ id: 's', frames: [{ index: 0 }, { index: 2 }, { index: 5 }] }] };
    it('previous frame index follows the manifest, not index - 1', () => {
      expect(F.prevIndex(manifest, 's', 5)).toBe(2);
      expect(F.prevIndex(manifest, 's', 0)).toBeNull();
      expect(F.prevIndex(manifest, 'nope', 5)).toBeNull();
      expect(F.prevIndex(null, 's', 5)).toBeNull();
    });
    it('series from the route rows, null for frames without the map', () => {
      const s = F.sequenceSeries({ rows: [{ index: 0, per_map: { m: { mean: 3, p95: 9, zero_frac: 0, contrast: 2 } } }, { index: 2, per_map: {} }] }, 'm');
      expect(s.index).toEqual([0, 2]);
      expect(s.mean).toEqual([3, null]);
      expect(s.contrast).toEqual([2, null]);
      expect(F.sequenceSeries(null, 'm').index).toEqual([]);
      expect(s.errors).toBe(0);
    });
    it('counts the rows where the map is stored but not a u8 map', () => {
      const s = F.sequenceSeries({ rows: [{ index: 0, per_map: { m: { error: 'f16' } } }, { index: 1, per_map: { m: { error: 'f16' } } }, { index: 2, per_map: {} }] }, 'm');
      expect([s.errors, s.mean]).toEqual([2, [null, null, null]]);
    });
    it('click position -> chart slot and frame', () => {
      expect(F.slotFromX(34, 234, 11, false)).toBe(0);
      expect(F.slotFromX(226, 234, 11, false)).toBe(10);
      expect(F.slotFromX(130, 234, 11, false)).toBe(5);
      expect(F.slotFromX(0, 234, 11, true)).toBe(0);
      expect(F.slotFromX(10, 100, 1, false)).toBe(0);
      expect(F.frameAtSlot([0, 3, 9], 1.6)).toBe(9);
      expect(F.frameAtSlot([], 0)).toBeNull();
    });
  });

  describe('featuremaps.delta_reason', () => {
    it('one text per reason', () => {
      expect(F.deltaReasonText('none', null, 'fm.a')).toContain('No previous frame');
      expect(F.deltaReasonText(null, null, 'fm.a')).toContain('No previous frame');
      expect(F.deltaReasonText('missing', 4, 'fm.a')).toBe('Frame 4 does not store fm.a (no tensors for it)');
      expect(F.deltaReasonText('shape', 4, 'fm.a')).toBe('fm.a has a different shape in frame 4');
      expect(F.deltaReasonText('error', 4, 'fm.a')).toBe('Could not load the tensors of frame 4');
      expect(F.deltaReasonText(undefined, 4, 'fm.a')).toContain('Loading');
    });
  });

  describe('featuremaps.parity', () => {
    // The same fixture and expected numbers as tests/backend/test_featuremaps.py (PARITY, PARITY_STATS, PARITY_CELLS):
    // a non-square, asymmetric 3 x 5 map.
    const PARITY = [0, 10, 20, 30, 255, 5, 5, 250, 251, 100, 0, 0, 7, 200, 64];
    it('summarize gives the backend numbers', () => {
      const s = F.summarize(PARITY);
      expect([s.n, s.mean, s.p50, s.p95, s.max, s.zero_frac, s.sat_frac]).toEqual([15, 79.8, 20, 255, 255, 0.2, 0.2]);
      expect(s.hist16).toEqual([7, 2, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 3]);
    });
    it('cell centres give the backend numbers (spanning grid and 10 m cells)', () => {
      const o = F.bevCellCenter({ cellM: null }, RANGE, 3, 5, 0, 0);
      const l = F.bevCellCenter({ cellM: null }, RANGE, 3, 5, 2, 4);
      expect([o[0], o[1]]).toEqual([-48, -38.4]);
      expect(l[0]).toBe(144);
      expect(l[1]).toBeCloseTo(38.4, 9);
      expect(F.bevCellCenter({ cellM: 10 }, RANGE, 3, 5, 2, 4)).toEqual([-71, -3]);
      expect(F.worldToBevCell({ cellM: null }, RANGE, 3, 5, 144, 38.4)).toEqual([2, 4]);
    });
  });

  describe('featuremaps.readout', () => {
    it('BEV cells show world x, y; camera cells show the pixel rectangle', () => {
      expect(F.cellReadout({ kind: 'bev', id: 'lidar_s32' }, 3, 4, 255, { x: -82, y: -30 })).toBe("lidar_s32 cell [3, 4] = 255 (100% of this frame's max) · world x -82.0 m, y -30.0 m");
      expect(F.cellReadout({ kind: 'camera', id: 'cam' }, 1, 2, 51, { u0: 32, v0: 16, u1: 48, v1: 32 })).toBe("cam cell [1, 2] = 51 (20% of this frame's max) · pixels u 32..48, v 16..32");
      expect(F.cellReadout({ kind: 'camera', id: 'cam' }, 0, 0, 0, null)).toBe("cam cell [0, 0] = 0 (0% of this frame's max)");
    });
  });
}
