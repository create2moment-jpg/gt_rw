// @ts-check
/** Sensor health + display health pure logic (js/tabs/ext/player_health_logic.js). */
import { describe, it, expect } from './runner.js';

const SEQ = {
  frames: [0, 1, 2, 3],
  total_frames: 4,
  stride: 1,
  rows: [
    { id: 'radar', kind: 'radar', label: 'radar' },
    { id: 'radar:front', kind: 'radar_device', label: 'front', parent: 'radar' },
    { id: 'fc1', kind: 'camera', label: 'fc1' },
  ],
  cells: [[0, 0, 0, 3], [0, 2, 1, 3], [0, 0, 2, 0]],
  reasons: { 'radar:front': { 1: 'device points: 0', 2: 'dropout' }, fc1: { 2: 'image: file missing' } },
  summary: { status: 'fail', counts: { ok: 7, warn: 1, fail: 2 }, worst: [] },
};

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/player_health_logic.js');

  describe('player health: status mapping', () => {
    it('worst status and codes', () => {
      expect(L.worstStatus(['ok', 'warn', 'ok'])).toBe('warn');
      expect(L.worstStatus(['ok', 'fail', 'warn'])).toBe('fail');
      expect(L.worstStatus([])).toBe('ok');
      expect(L.codeStatus(0)).toBe('ok');
      expect(L.codeStatus(1)).toBe('warn');
      expect(L.codeStatus(2)).toBe('fail');
      expect(L.codeStatus(3)).toBe('skip');
      expect(L.codeStatus(-1)).toBe('none');
      expect(L.statusColorVar('fail')).toBe('--err');
      expect(L.statusColorVar('skip')).toBe('--below');
    });
    it('chip state from the frame summary', () => {
      expect(L.chipState(null).status).toBe('none');
      const ok = L.chipState({ summary: { status: 'ok', counts: { ok: 9, warn: 0, fail: 0 }, worst: [] } });
      expect(ok.status).toBe('ok');
      expect(ok.text).toBe('health ok');
      const bad = L.chipState({ summary: { status: 'fail', counts: { ok: 5, warn: 2, fail: 1 },
        worst: [{ status: 'fail', row: 'radar:front', title: 'device points', value: 0 }] } }, SEQ);
      expect(bad.status).toBe('fail');
      expect(bad.text).toBe('1 fail · 2 warn');
      expect(bad.title.includes('FAIL radar:front · device points: 0')).toBe(true);
      expect(bad.title.includes('sequence: 2 fail / 1 warn cells over 4 frames')).toBe(true);
    });
  });

  describe('player health: sequence strip', () => {
    it('one cell per frame per row, current column, reasons', () => {
      const m = L.stripModel(SEQ, 2);
      expect(m.rows.length).toBe(3);
      expect(m.currentCol).toBe(2);
      const dev = m.rows[1];
      expect(dev.parent).toBe('radar');
      expect(dev.cells.map((/** @type {any} */ c) => c.status)).toEqual(['ok', 'fail', 'warn', 'skip']);
      expect(dev.cells[1].reason).toBe('device points: 0');
      expect(dev.counts).toEqual({ fail: 1, warn: 1 });
      expect(dev.status).toBe('fail');
      expect(m.rows[0].status).toBe('ok');
    });
    it('folds radar devices into the radar row (skip never wins)', () => {
      const m = L.stripModel(SEQ, 0, { collapse: true });
      expect(m.rows.map((/** @type {any} */ r) => r.id)).toEqual(['radar', 'fc1']);
      expect(m.rows[0].cells.map((/** @type {any} */ c) => c.code)).toEqual([0, 2, 1, 3]);
      expect(m.rows[0].cells[1].reason.includes('front: device points: 0')).toBe(true);
      expect(m.rows[0].status).toBe('fail');
    });
    it('cell geometry and clicks', () => {
      expect(L.cellWidth(400, 400)).toBe(2);
      expect(L.cellWidth(1000, 10)).toBe(14);
      expect(L.cellWidth(600, 100)).toBe(6);
      expect(L.colAt(13, 4, 6)).toBe(2);
      expect(L.colAt(-1, 4, 6)).toBe(-1);
      expect(L.colAt(24, 4, 6)).toBe(-1);
      expect(L.stripModel(null, 0).rows.length).toBe(0);
    });
  });

  describe('player health: drawn vs available', () => {
    const dec = { strategy: 'range-stratified', cap: 400000, decimated: false };
    /** @param {any} o */
    const sensor = (o) => ({ id: 'lidar', kind: 'lidar', enabled: true, loaded: true, missing: false, total: 1000, received: 1000,
      afterTab: 1000, afterSettings: 1000, drawn: 1000, decimation: dec, ...o });
    it('accounts filters and decimation per sensor', () => {
      const a = L.displayAccounting({ sensors: [sensor({ afterTab: 900, afterSettings: 800, drawn: 500, decimation: { ...dec, cap: 500, decimated: true } })], cameras: { enabled: true, list: [] } });
      const x = a.sensors[0];
      expect(x.removed).toEqual({ tab: 100, settings: 100, decimation: 300 });
      expect(x.verdict.where).toBe('display');
      expect(x.verdict.text.includes('500 of 1000 drawn')).toBe(true);
      expect(x.verdict.text.includes('cap 500')).toBe(true);
      expect(a.displayIssues).toBe(1);
      expect(a.dataIssues).toBe(0);
    });
    it('separates DATA from DISPLAY for sensors', () => {
      const a = L.displayAccounting({ sensors: [
        sensor({ id: 'all' }),
        sensor({ id: 'gone', missing: true, loaded: false, total: 0, received: 0, afterTab: 0, afterSettings: 0, drawn: 0 }),
        sensor({ id: 'empty', total: 0, received: 0, afterTab: 0, afterSettings: 0, drawn: 0 }),
        sensor({ id: 'off', enabled: false }),
        sensor({ id: 'filtered', afterTab: 0, afterSettings: 0, drawn: 0 }),
      ], cameras: { enabled: true, list: [] } });
      const v = Object.fromEntries(a.sensors.map((/** @type {any} */ x) => [x.id, x.verdict]));
      expect(v.all.where).toBe('ok');
      expect(v.gone.where).toBe('data');
      expect(v.empty.where).toBe('data');
      expect(v.off).toEqual({ where: 'display', text: 'hidden by the sensor toggle' });
      expect(v.filtered.text).toBe('every point removed by the tab filters');
      expect(a.dataIssues).toBe(2);
      expect(a.displayIssues).toBe(2);
    });
    it('cameras: no image in the bundle vs failed to load vs hidden', () => {
      const health = { rows: [{ id: 'broken', status: 'fail', items: [{ id: 'image', status: 'fail', value: 'file missing' }] }] };
      const list = [
        { id: 'shown', inFrame: true, image: 'a.png', state: 'loaded', mode: 'native' },
        { id: 'noimg', inFrame: true, image: null, state: 'none' },
        { id: 'failed', inFrame: true, image: 'b.png', state: 'failed' },
        { id: 'broken', inFrame: true, image: 'c.png', state: 'failed' },
        { id: 'nocal', inFrame: false, image: null, state: 'none' },
      ];
      const a = L.displayAccounting({ sensors: [], cameras: { enabled: true, list }, health });
      const v = Object.fromEntries(a.cameras.map((/** @type {any} */ x) => [x.id, x.verdict]));
      expect(v.shown.where).toBe('ok');
      expect(v.noimg).toEqual({ where: 'data', text: 'camera: no image in the bundle' });
      expect(v.failed).toEqual({ where: 'display', text: 'camera image failed to load (the bundle has it)' });
      expect(v.broken.where).toBe('data');
      expect(v.nocal.where).toBe('data');
      const hidden = L.displayAccounting({ sensors: [], cameras: { enabled: false, list: [list[0]] } });
      expect(hidden.cameras[0].verdict).toEqual({ where: 'display', text: 'camera hidden by setting (cameras off)' });
    });
    it('stage line of the last load', () => {
      expect(L.stagesLine(null)).toBe('no load measured yet');
      expect(L.stagesLine({ stages: { ssd_read: 30, derive: 10 }, bottleneck: 'ssd_read' })).toBe('ssd_read 30 ms of 40 ms');
      expect(L.fmtValue(0.123456)).toBe('0.1235');
      expect(L.fmtValue(null)).toBe('—');
    });
  });
}
