// @ts-check
/** Radar scan columns in the Sensor Player: pure logic (js/tabs/ext/player_scans_logic.js) and its hooks in the other pure modules. */
import { describe, it, expect } from './runner.js';

const SUP = {
  available: true, k: 6, k_source: 'assumed (model default)', k_note: null, status: null, gen: 5, latency_s: -0.08, used: 3, unused: 2, used_share: 0.6,
  fresh_share: 0.2, old_share: 0.4, fresh_max_age: 1, old_min_age: 3, scans_per_role: { 0: 9, 1: 9 }, eligible_per_role: { 0: 7, 1: 8 },
  rows: [{ scan_age: 3, role: 1, used: 2, unused: 0 }, { scan_age: 0, role: 1, used: 0, unused: 1 }, { scan_age: 3, role: 0, used: 1, unused: 0 }, { scan_age: 1, role: 0, used: 0, unused: 1 }],
};

/** @param {string} base */
export async function register(base) {
  const S = await import(base + 'js/tabs/ext/player_scans_logic.js');
  const PL = await import(base + 'js/tabs/ext/player_logic.js');
  const FPL = await import(base + 'js/tabs/ext/player_fp_logic.js');
  const RAL = await import(base + 'js/tabs/ext/radar_attrs_logic.js');

  describe('player scans: hide points the model does not use', () => {
    it('adds model_used:1:1 to the where filter and removes it again, keeping other filters', () => {
      const base0 = [{ field: 'rcs', min: 0, max: null }];
      const on = S.hideUnusedWhere(base0, true);
      expect(on.length).toBe(2);
      expect(PL.whereParam(on, ['rcs', 'model_used'])).toBe('rcs:0:;model_used:1:1');
      expect(S.isHidingUnused(on)).toBe(true);
      expect(S.hideUnusedWhere(on, true).length).toBe(2);
      const off = S.hideUnusedWhere(on, false);
      expect(off).toEqual(base0);
      expect(S.isHidingUnused(off)).toBe(false);
      expect(base0.length).toBe(1);
    });
    it('the filter keeps used radar points and ignores sensors without the column', () => {
      const radar = { n: 3, cols: { model_used: new Float32Array([1, 0, NaN]) } };
      const lidar = { n: 2, cols: { intensity: new Float32Array([1, 2]) } };
      const f = S.hideUnusedWhere([], true);
      expect(Array.from(PL.filterMask(/** @type {any} */ (radar), f))).toEqual([1, 0, 0]);
      expect(Array.from(PL.filterMask(/** @type {any} */ (lidar), f))).toEqual([1, 1]);
    });
    it('the boxes table notes a scan filter status', () => {
      const notes = FPL.emptyColumnNotes([{ speed_mps: 1, lidar_points_expected: 5, radar_used_pts: 0, scan_status: 'no_valid_points' }], 'gt', [{ kind: 'radar' }, { kind: 'lidar' }]);
      expect(notes.join(' ').includes('no_valid_points')).toBe(true);
    });
    it('the toggle is disabled with the reason when the filter was not evaluated', () => {
      expect(S.scanToggleState([{ available: ['model_used'], scan_status: 'unknown_gen: 3' }])).toEqual({ show: true, disabled: true, reason: 'unknown_gen: 3' });
      expect(S.scanToggleState([{ available: ['model_used'], scan_status: 'x' }, { available: ['model_used'], scan_status: null }]).disabled).toBe(false);
      expect(S.scanToggleState([{ available: ['x'] }]).show).toBe(false);
    });
    it('the toggle is offered only when a sensor has the column', () => {
      expect(S.offersModelUsed([{ available: ['x', 'model_used'] }])).toBe(true);
      expect(S.offersModelUsed([{ columns: ['x'] }, { available: ['x'] }])).toBe(false);
      expect(S.offersModelUsed([])).toBe(false);
    });
  });

  describe('player scans: legends are discrete', () => {
    it('scan_age and model_used are categorical with readable labels', () => {
      expect(PL.isCategorical('scan_age')).toBe(true);
      expect(PL.isCategorical('model_used')).toBe(true);
      expect(PL.categoryLabel('scan_age', 0, {})).toBe('scan 0 (newest)');
      expect(PL.categoryLabel('scan_age', 4, {})).toBe('scan 4');
      expect(PL.categoryLabel('model_used', 1, {})).toBe('used by the model');
      expect(PL.categoryLabel('model_used', 0, {})).toBe('not used');
      const sc = PL.colorScale('scan_age', new Float32Array([0, 1, 1, 2, NaN]), {});
      expect(sc.type).toBe('cat');
      expect(sc.categories).toEqual([0, 1, 2]);
    });
  });

  describe('player scans: box card', () => {
    it('scanAgeRows pivots by scan age and role', () => {
      const t = S.scanAgeRows(SUP);
      expect(t.roles).toEqual([0, 1]);
      expect(t.rows.map((r) => r.age)).toEqual([0, 1, 3]);
      expect(t.rows[0].cells).toEqual([null, { role: 1, used: 0, unused: 1 }]);
      expect(t.rows[2].used).toBe(3);
      expect(t.rows[2].unused).toBe(0);
      expect(t.available).toEqual({ 0: 9, 1: 9 });
      expect(t.eligible[0]).toBe(7);
    });
    it('an unavailable or missing summary has no rows', () => {
      expect(S.scanAgeRows(null).rows).toEqual([]);
      expect(S.scanAgeRows({ available: false, rows: SUP.rows }).rows).toEqual([]);
      expect(S.scanAgeRows(undefined).roles).toEqual([]);
    });
    it('kLabel says where k comes from', () => {
      expect(S.kLabel(SUP)).toBe('k = 6 (assumed (model default)), newest scans per sensor kept by the voxelizer');
      expect(S.kLabel({ k: 12, k_source: 'manifest (source.radar_accumulation.voxelizer_frames_per_sensor)' })).toContain('k = 12 (manifest (source.radar_accumulation.voxelizer_frames_per_sensor))');
      expect(S.kLabel({ k: 6, k_source: 'assumed (model default)', k_note: 'frames_per_sensor = "x" is not an integer' }).includes('not an integer')).toBe(true);
      expect(S.kLabel(null)).toBe('k unknown');
    });
    it('summary rows are labelled as the scan filter and say why they are empty', () => {
      const rows = S.scanSummaryRows(SUP);
      expect(rows[0][1].includes("passes the model's radar scan / validity filter")).toBe(true);
      expect(rows[0][1].includes('not replicated')).toBe(true);
      expect(rows[0][1].includes('3 of 5')).toBe(true);
      expect(rows.some((r) => r[0] === 'accumulation' && r[1].startsWith('k = 6'))).toBe(true);
      expect(S.scanSummaryRows({ ...SUP, used: null, unused: null, used_share: null, status: 'missing_fields: delta_t' })[0][1]).toBe('unavailable: missing_fields: delta_t');
      expect(S.scanSummaryRows({ ...SUP, used: 0, unused: 4, used_share: 0, status: 'no_valid_points' }).some((r) => r[0] === 'scan filter note' && r[1] === 'no_valid_points')).toBe(true);
      expect(S.scanSummaryRows(null)[0][1].includes('radar_scans.enabled')).toBe(true);
    });
  });

  describe('player scans: FP table and compare row', () => {
    it('the compare row has the used count and share, and flags a clearly lower share', () => {
      const row = (/** @type {any} */ o) => ({ id: 0, class_name: 'car', score: 0.9, status: 'TP', radar_used_pts: 10, used_share: 0.8, ...o });
      const rows = [row({ id: 1, status: 'FP', radar_used_pts: 1, used_share: 0.2 }), row({ id: 2 }), row({ id: 3, radar_used_pts: 12, used_share: 0.9 })];
      const c = FPL.compareRow(rows, 1);
      const by = Object.fromEntries(c.cells.map((/** @type {any} */ x) => [x.key, x]));
      expect(by.radar_used_pts.median).toBe(11);
      expect(by.radar_used_pts.flag).toBe(true);
      expect(by.used_share.flag).toBe(true);
      expect(Math.abs(by.used_share.median - 0.85) < 1e-9).toBe(true);
      expect(FPL.compareRow(rows, 2).cells.find((/** @type {any} */ x) => x.key === 'used_share').flag).toBe(false);
    });
    it('an empty used column is explained', () => {
      const notes = FPL.emptyColumnNotes([{ speed_mps: 1, doppler_consistent_frac: 0.5, radar_used_pts: null, lidar_points_expected: 3 }], 'det', [{ kind: 'radar' }, { kind: 'lidar' }]);
      expect(notes.some((/** @type {string} */ n) => n.includes('radar used'))).toBe(true);
      expect(FPL.emptyColumnNotes([{ speed_mps: 1, doppler_consistent_frac: 0.5, radar_used_pts: 4, lidar_points_expected: 3 }], 'det', [{ kind: 'radar' }]).some((/** @type {string} */ n) => n.includes('radar used'))).toBe(false);
    });
  });

  describe('player scans: radar attribute labels', () => {
    it('used_share and fresh_share have tooltips, other attributes none', () => {
      expect(RAL.featureTitle('used_share').includes("model's scan / validity filter")).toBe(true);
      expect(RAL.featureTitle('fresh_share').includes('radar_scans.fresh_max_age')).toBe(true);
      expect(RAL.featureTitle('n_pts')).toBe('');
    });
  });
}
