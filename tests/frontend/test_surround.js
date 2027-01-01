// @ts-check
/** Surround layout of the Detections camera panel (tabs/surround_logic.js): which layout, which cell, what is missing. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/surround_logic.js');
  const { cameraUV } = await import(base + 'js/core/geometry.js');
  const cams = (/** @type {string[]} */ ...ids) => ids.map((id) => ({ id }));
  const FULL = cams('fc1', 'tv_front', 'tv_left', 'tv_right', 'tv_rear');
  const cell = (/** @type {any} */ l, /** @type {string} */ id) => l.cells.find((/** @type {any} */ c) => c.id === id);

  describe('surround.layout choice', () => {
    it('is the normal list without tv_* cameras, whatever was asked for', () => {
      for (const want of ['ring', 'strip', 'list', 'bogus', undefined, null]) {
        const l = L.surroundLayout(cams('fc1_trifocal_cnn_far', 'fc1_trifocal_cnn_wide'), want);
        expect(l.layout).toBe('list');
        expect(l.cells.length).toBe(0);
        expect(L.gridStyle(l)).toBe('');
      }
      expect(L.hasSurround(cams('fc1'))).toBe(false);
      expect(L.hasSurround(null)).toBe(false);
      expect(L.surroundLayout(null, 'ring').layout).toBe('list');
    });
    it('keeps the normal list until a surround layout is chosen', () => {
      expect(L.effectiveLayout('list', FULL)).toBe('list');
      expect(L.effectiveLayout(undefined, FULL)).toBe('list');
      expect(L.effectiveLayout('ring', FULL)).toBe('ring');
      expect(L.effectiveLayout('strip', FULL)).toBe('strip');
      expect(L.effectiveLayout('cube', FULL)).toBe('list');
    });
    it('recognises exactly the four capture ids', () => {
      expect(L.TV_ORDER.join()).toBe('tv_front,tv_left,tv_right,tv_rear');
      expect(L.tvRole('tv_rear')).toBe('rear');
      expect(L.tvRole('tv_reduced')).toBeNull();
      expect(L.tvRole('fc1')).toBeNull();
      expect(L.hasSurround(cams('tv_left'))).toBe(true);
    });
  });

  describe('surround.ring', () => {
    const l = L.surroundLayout(FULL, 'ring');
    it('puts front above, rear below, left and right at the sides, fc1 in the middle', () => {
      expect(l.cols).toBe(3);
      expect([cell(l, 'tv_front').row, cell(l, 'tv_front').col]).toEqual([1, 2]);
      expect([cell(l, 'tv_left').row, cell(l, 'tv_left').col]).toEqual([2, 1]);
      expect([cell(l, 'fc1').row, cell(l, 'fc1').col]).toEqual([2, 2]);
      expect([cell(l, 'tv_right').row, cell(l, 'tv_right').col]).toEqual([2, 3]);
      expect([cell(l, 'tv_rear').row, cell(l, 'tv_rear').col]).toEqual([3, 2]);
      expect(l.missing.length).toBe(0);
      expect(L.missingText(l)).toBe('');
    });
    it('gives every camera exactly one cell and no two cameras the same cell', () => {
      const seen = new Set(l.cells.map((/** @type {any} */ c) => `${c.row}/${c.col}`));
      expect(l.cells.length).toBe(5);
      expect(seen.size).toBe(5);
    });
    it('does not depend on the order of the cameras in the frame', () => {
      const shuffled = L.surroundLayout(cams('tv_rear', 'tv_left', 'fc1', 'tv_right', 'tv_front'), 'ring');
      for (const id of ['tv_front', 'tv_left', 'tv_right', 'tv_rear', 'fc1']) {
        expect([cell(shuffled, id).row, cell(shuffled, id).col]).toEqual([cell(l, id).row, cell(l, id).col]);
      }
    });
    it('gives every picture the same height, so the wide one in the middle gets its width', () => {
      const s = L.ringShape(l, (/** @type {string} */ id) => (id === 'fc1' ? 2 : 1));
      expect(s.columns.join()).toBe('1,2,1');
      expect(s.aspect).toBe(4 / 3);
      expect(s.share.get('tv_front')).toBe(0.5);
      expect(s.share.get('fc1')).toBe(1);
      expect(L.ringShape(l, () => null)).toBe(null);
    });
    it('styles the grid and the cells', () => {
      expect(L.gridStyle(l)).toBe('grid-template-columns: repeat(3, minmax(0, 1fr));');
      expect(L.cellStyle(cell(l, 'tv_rear'))).toBe('grid-row: 3; grid-column: 2 / span 1;');
    });
  });

  describe('surround.strip', () => {
    const l = L.surroundLayout(FULL, 'strip');
    it('is one 360 degree row (left, front, right, rear) with fc1 below', () => {
      expect(l.cols).toBe(4);
      expect(['tv_left', 'tv_front', 'tv_right', 'tv_rear'].map((id) => cell(l, id).col)).toEqual([1, 2, 3, 4]);
      expect(['tv_left', 'tv_front', 'tv_right', 'tv_rear'].every((id) => cell(l, id).row === 1)).toBe(true);
      expect([cell(l, 'fc1').row, cell(l, 'fc1').col, cell(l, 'fc1').colSpan]).toEqual([2, 2, 2]);
    });
  });

  describe('surround.trifocal and extras', () => {
    const tri = cams('fc1_trifocal_cnn_far', 'fc1_trifocal_cnn_mid', 'fc1_trifocal_cnn_wide', 'tv_front', 'tv_left', 'tv_right', 'tv_rear', 'scf');
    it('shows the wide crop in the middle and lists the other crops and cameras below', () => {
      const l = L.surroundLayout(tri, 'ring');
      expect(L.centerCamera(tri)).toBe('fc1_trifocal_cnn_wide');
      expect(cell(l, 'fc1_trifocal_cnn_wide').role).toBe('center');
      const extras = l.cells.filter((/** @type {any} */ c) => c.role === 'extra');
      expect(extras.map((/** @type {any} */ c) => c.id)).toEqual(['fc1_trifocal_cnn_far', 'fc1_trifocal_cnn_mid', 'scf']);
      expect(extras.every((/** @type {any} */ c) => c.row >= 4)).toBe(true);
      expect(l.cells.length).toBe(tri.length);
    });
    it('falls back to any fc1 crop as the middle camera, and leaves the middle empty without one', () => {
      expect(L.centerCamera(cams('tv_front', 'fc1_trifocal_cnn_mid'))).toBe('fc1_trifocal_cnn_mid');
      const noCenter = L.surroundLayout(cams('tv_front', 'tv_rear'), 'ring');
      expect(noCenter.cells.some((/** @type {any} */ c) => c.role === 'center')).toBe(false);
    });
    it('wraps the extras at the grid width', () => {
      const many = cams('tv_front', 'a', 'b', 'c', 'd');
      const l = L.surroundLayout(many, 'ring');
      expect(l.cells.filter((/** @type {any} */ c) => c.role === 'extra').map((/** @type {any} */ c) => `${c.row}/${c.col}`)).toEqual(['4/1', '4/2', '4/3', '5/1']);
    });
  });

  describe('surround.missing views', () => {
    it('lists the surround cameras a frame does not have and places the others', () => {
      const l = L.surroundLayout(cams('fc1', 'tv_front', 'tv_rear'), 'ring');
      expect(l.missing.join()).toBe('left,right');
      expect(L.missingText(l)).toBe('no tv_left, tv_right in this frame');
      expect(l.cells.length).toBe(3);
    });
  });

  describe('surround.projection of the TV (deformed cylinder) cameras', () => {
    it('keeps the horizon row and maps straight ahead to the principal point', () => {
      const intr = { fu: 458.3662, fv: 458.3662, u0: 768.0, v0: 606.0584, cut_angle: 20 * Math.PI / 180 };
      const [u, v] = cameraUV(0, 0, 10, intr);
      expect(Math.abs(u - 768)).toBeLessThan(1e-6);
      expect(Math.abs(v - 606.0584)).toBeLessThan(1e-6);
      const [uAbove] = cameraUV(0, -9, 10, intr);   // far above the cut angle: the spherical cap, still centred on u0
      expect(Math.abs(uAbove - 768)).toBeLessThan(1e-6);
    });
  });
}
