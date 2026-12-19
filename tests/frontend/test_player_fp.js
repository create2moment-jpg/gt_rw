// @ts-check
/** Sensor Player FP analysis pure logic (js/tabs/ext/player_fp_logic.js) and the known-finding health logic. */
import { describe, it, expect } from './runner.js';

/** @param {Record<string, any>} o */
const row = (o) => ({ id: 0, class_name: 'cyclist', score: 0.9, radar_points: 10, lidar_points: 80, lidar_observed_ratio: 1, rcs_max: 10, snr_max: 20, doppler_consistent_frac: 0.8, hints: [], ...o });
const fi = {
  detById: new Map([[5, { id: 5, center: [-20.2, -6, 0.8], size: [1.8, 0.7, 1.6], track_id: 4 }]]),
  gtById: new Map([[2, { id: 2, center: [10, 1, 0.5], size: [4.5, 2, 1.6] }]]),
  detAna: new Map([[5, { status: 'FP' }], [6, { status: 'TP' }], [7, { status: 'TP' }], [8, { status: 'BELOW' }]]),
  gtAna: new Map([[2, { status: 'FN' }]]),
};
const F = { classes: null, minScore: 0, statuses: ['TP', 'FP', 'FN'], showDet: true };
const FPR = { labelled: true, frames: [
  { index: 0, fp: 0, fps: [] },
  { index: 1, fp: 2, fps: [{ id: 3, cls: 0, score: 0.5, track_id: 1 }, { id: 4, cls: 3, score: 0.9, track_id: 2 }] },
  { index: 2, fp: 0, fps: [] },
  { index: 3, fp: 1, fps: [{ id: 9, cls: 0, score: 0.2, track_id: -1 }] },
] };

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/player_fp_logic.js');
  const HL = await import(base + 'js/tabs/ext/player_health_logic.js');

  describe('player fp: focus geometry', () => {
    it('span is 3x the longer side, at least 15 m', () => {
      expect(L.focusSpan([1.8, 0.7, 1.6])).toBe(15);
      expect(L.focusSpan([12, 2.5, 3])).toBe(36);
      expect(L.focusSpan(null)).toBe(15);
      expect(L.focusSpan([0.7, 6, 1])).toBe(18);
    });
    it('bev view centres the box and fits the span into the shorter side', () => {
      const v = L.bevFocusView({ center: [-20, -6, 0], size: [1.8, 0.7, 1.6] }, 600, 300);
      expect(v.cx).toBe(-20);
      expect(v.cy).toBe(-6);
      expect(v.scale).toBeCloseTo(20, 6);          // 300 px / 15 m
      expect(L.bevFocusView({ center: [0, 0, 0], size: [4, 2, 1] }, 0, 0).scale).toBeGreaterThan(0);
    });
    it('orbit target is the box, distance shows the span', () => {
      const o = L.orbitFocus({ center: [3, 4, 1], size: [1, 1, 1] }, 50);
      expect(o.target).toEqual([3, 4, 1]);
      expect(o.dist).toBeCloseTo(7.5 / Math.tan((25 * Math.PI) / 180), 6);
      expect(L.orbitFocus({ center: [0, 0, 0], size: [40, 3, 3] }).dist).toBeGreaterThan(L.orbitFocus({ center: [0, 0, 0], size: [1, 1, 1] }).dist);
    });
    it('pickFocusBox prefers the detection, falls back to GT, ignores ids not in the frame', () => {
      expect(L.pickFocusBox({ selectedDet: 5, selectedGt: 2 }, fi).kind).toBe('det');
      expect(L.pickFocusBox({ selectedDet: null, selectedGt: 2 }, fi).kind).toBe('gt');
      expect(L.pickFocusBox({ selectedDet: 99, selectedGt: null }, fi)).toBeNull();
      expect(L.pickFocusBox({ selectedDet: null, selectedGt: null }, fi)).toBeNull();
      expect(L.pickFocusBox({ selectedDet: 5, selectedGt: null }, null)).toBeNull();
    });
    it('a click on a TP sets det and GT: the picked kind decides, a link falls back to the detection', () => {
      const both = { selectedDet: 5, selectedGt: 2 };
      expect(L.selectedKind(both, 'gt')).toBe('gt');
      expect(L.selectedKind(both, 'det')).toBe('det');
      expect(L.selectedKind(both, null)).toBe('det');
      expect(L.selectedKind({ selectedDet: null, selectedGt: 2 }, 'det')).toBe('gt');   // stale pick: only the GT is set
      expect(L.selectedKind({ selectedDet: 5, selectedGt: null }, 'gt')).toBe('det');
      expect(L.selectedKind({ selectedDet: null, selectedGt: null }, 'gt')).toBeNull();
      expect(L.pickFocusBox(both, fi, 'gt').kind).toBe('gt');
    });
    it('focus action: follow tracked boxes, never an untracked box in another frame, refocus after a jump', () => {
      const t = { base: 'det|t4', tracked: true, frame: 6 };
      expect(L.focusAction(t, { last: null, focused: null }, true)).toBe('focus');
      expect(L.focusAction(t, { last: null, focused: null }, false)).toBe('none');
      expect(L.focusAction(t, { last: { base: 'det|t4', frame: 5 }, focused: 'det|t4' }, true)).toBe('follow');
      expect(L.focusAction(t, { last: { base: 'det|t4', frame: 5 }, focused: null }, true)).toBe('none');   // the user left the focus
      const u = { base: 'det|i5', tracked: false, frame: 6 };
      expect(L.focusAction(u, { last: { base: 'det|i5', frame: 6 }, focused: 'det|i5' }, true)).toBe('follow');
      expect(L.focusAction(u, { last: { base: 'det|i5', frame: 5 }, focused: 'det|i5' }, true)).toBe('drop');
      expect(L.focusAction(u, { last: null, focused: 'det|i5' }, true)).toBe('focus');                      // FP buttons reset it
    });
  });

  describe('player fp: unlabelled runs', () => {
    it('isLabelled follows the frame analysis', () => {
      expect(L.isLabelled({ frame: { analysis: { labelled: false } } })).toBe(false);
      expect(L.isLabelled({ frame: { analysis: { labelled: true } } })).toBe(true);
      expect(L.isLabelled({ frame: {} })).toBe(true);
    });
    it('table rows get no status and no FP-first rank, only the score order', () => {
      const rows = [row({ id: 5, score: 0.9 }), row({ id: 6, score: 0.2 })];
      const lab = L.tableRows(rows, fi, 'det', true);
      expect(lab[0].status).toBe('FP');
      const un = L.tableRows(rows, fi, 'det', false);
      expect(un.every((/** @type {any} */ r) => r.status === '')).toBe(true);
      expect(un[0].rank < un[1].rank).toBe(true);        // higher score first
      expect(L.tableRows([row({ id: 2 })], fi, 'gt', false)[0].status).toBe('');
    });
  });

  describe('player fp: boxes table', () => {
    it('kind: the choice wins, a selected detection or a GT-less frame gives detections', () => {
      expect(L.tableKind('gt', { selectedDet: 5 }, 3)).toBe('gt');
      expect(L.tableKind(null, { selectedDet: 5 }, 3)).toBe('det');
      expect(L.tableKind(null, { selectedDet: null }, 3)).toBe('gt');
      expect(L.tableKind(null, { selectedDet: null }, 0)).toBe('det');
      // a GT click on a TP also selects its detection: the table stays on GT
      expect(L.tableKind(null, { selectedDet: 5, selectedGt: 2 }, 3, 'gt')).toBe('gt');
      expect(L.tableKind(null, { selectedDet: 5, selectedGt: 2 }, 3, 'det')).toBe('det');
      expect(L.tableKind(null, { selectedDet: null, selectedGt: 2 }, 3, null)).toBe('gt');
    });
    it('rows get the analysis status, FP first then higher score', () => {
      const rows = L.tableRows([row({ id: 6, score: 0.99 }), row({ id: 5, score: 0.5 }), row({ id: 8, score: 0.2 }), row({ id: 7, score: 0.6 })], fi, 'det');
      const sorted = [...rows].sort((a, b) => a.rank - b.rank).map((r) => r.id);
      expect(sorted).toEqual([5, 6, 7, 8]);
      expect(rows.map((r) => r.status)).toEqual(['TP', 'FP', 'BELOW', 'TP']);
      expect(L.tableRows([row({ id: 2, score: undefined })], fi, 'gt')[0].status).toBe('FN');
      expect(L.filterByStatus(rows, 'FP').length).toBe(1);
      expect(L.filterByStatus(rows, 'all').length).toBe(4);
    });
    it('median ignores missing values', () => {
      expect(L.median([1, 3, 2])).toBe(2);
      expect(L.median([1, 2, 3, 4])).toBe(2.5);
      expect(L.median([null, undefined, NaN])).toBeNull();
    });
    it('compare row: the selected FP against the TP median of its class, with low flags', () => {
      const rows = L.tableRows([
        row({ id: 5, radar_points: 1, lidar_points: 6, lidar_observed_ratio: 0.1, rcs_max: -17, doppler_consistent_frac: 0 }),
        row({ id: 6 }), row({ id: 7, radar_points: 12, lidar_points: 60 }), row({ id: 8, class_name: 'car', radar_points: 99 }),
      ], fi, 'det');
      const c = L.compareRow(rows, 5);
      expect(c.n).toBe(2);
      expect(c.class_name).toBe('cyclist');
      const by = Object.fromEntries(c.cells.map((/** @type {any} */ x) => [x.key, x]));
      expect(by.radar_points.median).toBe(11);
      expect(by.radar_points.flag).toBe(true);
      expect(by.lidar_observed_ratio.flag).toBe(true);
      expect(by.doppler_consistent_frac.flag).toBe(true);
      expect(by.rcs_max.flag).toBe(true);
      expect(L.compareRow(rows, 123)).toBeNull();
      expect(L.compareRow(rows.filter((/** @type {any} */ r) => r.id === 5), 5).n).toBe(0);
    });
    it('notes explain empty columns', () => {
      const sensors = [{ kind: 'lidar' }, { kind: 'radar' }];
      const rows = [row({ speed_mps: null, lidar_points_expected: null, doppler_consistent_frac: null })];
      const notes = L.emptyColumnNotes(rows, 'gt', sensors).join(' ');
      expect(notes.includes('no velocity')).toBe(true);
      expect(notes.includes('resolution')).toBe(true);
      expect(L.emptyColumnNotes([row({ speed_mps: 1, lidar_points_expected: 5 })], 'gt', sensors).length).toBe(0);
      expect(L.emptyColumnNotes(rows, 'gt', [{ kind: 'radar' }]).join(' ').includes('no lidar sensor')).toBe(true);
      expect(L.emptyColumnNotes([], 'gt', sensors).length).toBe(0);
    });
  });

  describe('player fp: track history model', () => {
    const resp = { total_frames: 10, truncated: true, window: [2, 5], frames: [
      { index: 2, present: true, status: 'TP', score: 0.9, lidar_points: 50, radar_points: 10, obs_ratio: 1, doppler_ok: 0.9, det_id: 1, range_m: 20 },
      { index: 3, present: true, status: 'FP', score: 0.95, lidar_points: 6, radar_points: 1, obs_ratio: 0.1, doppler_ok: 0, det_id: 2, range_m: 21 },
      { index: 4, present: false },
      { index: 5, present: true, status: 'BELOW', score: 0.2 },
    ] };
    it('columns, current frame, scales and summary', () => {
      const m = L.trackModel(resp, 3);
      expect(m.cols.map((/** @type {any} */ c) => c.current)).toEqual([false, true, false, false]);
      expect(m.cols[2].status).toBe('none');
      expect(m.cols[3].lidar).toBeNull();
      expect(m.maxLidar).toBe(50);
      expect(m.maxObs).toBe(1.2);
      expect(m.fp).toBe(1);
      expect(m.present).toBe(3);
      expect(m.summary.includes('window 2-5 of 10')).toBe(true);
      expect(L.trackModel(null, 0).cols.length).toBe(0);
    });
    it('an unlabelled run has no TP / FP status in the strip', () => {
      const m = L.trackModel({ ...resp, labelled: false, truncated: false, frames: resp.frames.map((/** @type {any} */ r) => (r.present ? { ...r, status: null } : r)) }, 3);
      expect(m.labelled).toBe(false);
      expect(m.cols[1].status).toBe('unlabelled');
      expect(m.fp).toBe(0);
      expect(m.summary.includes('no labels')).toBe(true);
      expect(m.summary.includes('· 0 FP')).toBe(false);
    });
    it('bar heights are clamped', () => {
      expect(L.barHeight(25, 50)).toBe(0.5);
      expect(L.barHeight(80, 50)).toBe(1);
      expect(L.barHeight(null, 50)).toBe(0);
      expect(L.barHeight(NaN, 50)).toBe(0);
      expect(L.barHeight(5, 0)).toBe(0);
    });
  });

  describe('player fp: FP navigation', () => {
    it('visible FPs respect class, score and status filters', () => {
      const fps = FPR.frames[1].fps;
      expect(L.visibleFps(fps, F).length).toBe(2);
      expect(L.visibleFps(fps, { ...F, classes: [3] }).map((/** @type {any} */ d) => d.id)).toEqual([4]);
      expect(L.visibleFps(fps, { ...F, minScore: 0.6 }).map((/** @type {any} */ d) => d.id)).toEqual([4]);
      expect(L.visibleFps(fps, { ...F, statuses: ['TP'] }).length).toBe(0);
      expect(L.visibleFps(fps, { ...F, showDet: false }).length).toBe(0);
    });
    it('visible FPs apply search, max range and slot type like the views', () => {
      const fps = [{ id: 3, cls: 0, score: 0.5, center: [10, 0, 0], query: 2 }, { id: 4, cls: 0, score: 0.9, center: [60, 0, 0], query: 70 }];
      const f = { ...F, classNames: ['car'], layout: { slotGroups: [] } };
      expect(L.visibleFps(fps, { ...f, maxRange: 30 }).map((/** @type {any} */ d) => d.id)).toEqual([3]);
      expect(L.visibleFps(fps, { ...f, search: 'id:4' }).map((/** @type {any} */ d) => d.id)).toEqual([4]);
      expect(L.visibleFps(fps, { ...f, search: 'car' }).length).toBe(2);
      expect(L.visibleFps(fps, { ...f, search: 'truck' }).length).toBe(0);
    });
    it('previous / next frame with a visible FP, highest score selected', () => {
      expect(L.fpNeighbour(FPR, 0, 1, F)).toEqual({ frame: 1, detId: 4 });
      expect(L.fpNeighbour(FPR, 1, 1, F)).toEqual({ frame: 3, detId: 9 });
      expect(L.fpNeighbour(FPR, 3, 1, F)).toBeNull();
      expect(L.fpNeighbour(FPR, 3, -1, F)).toEqual({ frame: 1, detId: 4 });
      expect(L.fpNeighbour(FPR, 1, -1, F)).toBeNull();
      expect(L.fpNeighbour(FPR, 1, 1, { ...F, minScore: 0.5 })).toBeNull();      // frame 3 only has a 0.2 FP
      expect(L.fpNeighbour(null, 1, 1, F)).toBeNull();
    });
    it('edges of a sequence and neighbouring sequences', () => {
      expect(L.fpEdge(FPR, 1, F)).toEqual({ frame: 1, detId: 4 });
      expect(L.fpEdge(FPR, -1, F)).toEqual({ frame: 3, detId: 9 });
      expect(L.fpEdge({ frames: [] }, 1, F)).toBeNull();
      expect(L.neighbourSequences(['a', 'b', 'c'], 'b', 1)).toEqual(['c']);
      expect(L.neighbourSequences(['a', 'b', 'c'], 'c', -1)).toEqual(['b', 'a']);
      expect(L.neighbourSequences(['a'], 'zz', 1)).toEqual([]);
    });
    it('timeline markers: only visible FP frames, taller for more FPs', () => {
      const m = L.fpMarkers(FPR, F, '#f00');
      expect(m.map((/** @type {any} */ x) => x.frame)).toEqual([1, 3]);
      expect(m[0].value).toBe(1);
      expect(m[1].value).toBeLessThan(m[0].value);
      expect(L.fpMarkers(FPR, { ...F, classes: [3] }, '#f00').length).toBe(1);
    });
  });

  describe('player fp: why might this be FP', () => {
    it('merges the analysis hypotheses and the sensor hints, each keeps its source', () => {
      const w = L.whyEntries({ hypotheses: [{ code: 'temporal_carry_over', evidence: { a: 1 } }, { code: 'localization', label: 'localisation' }] },
        [{ id: 'B-DET-WEAK-SUPPORT', title: 'weak' }]);
      expect(w.count).toBe(3);
      expect(w.hyps.map((/** @type {any} */ x) => x.source)).toEqual(['analysis', 'analysis']);
      expect(w.sensor[0].code).toBe('B-DET-WEAK-SUPPORT');
      expect(L.whyEntries(null, null).count).toBe(0);
    });
  });

  describe('player health: known findings', () => {
    // the backend marks a known finding as its own item with `known` (sensors/health.py); the text is never matched
    const f58 = { id: 'fields_f58', title: 'Known finding F-58: lidar delta_t', status: 'warn', value: 'delta_t all-NaN (F-58)', hint: 'F-58: ...', known: 'F-58' };
    const real = { id: 'points', title: 'points', status: 'fail', value: 0, hint: null };
    it('only an item flagged known by the backend is known: never the text, never a fail', () => {
      expect(HL.knownFinding(f58)).toBe('F-58');
      expect(HL.knownFinding(real)).toBeNull();
      expect(HL.knownFinding(null)).toBeNull();
      const combined = { id: 'fields', title: 'NaN / inf / constant fields', status: 'fail', value: 'x 5.0% NaN; delta_t all-NaN (F-58)', hint: 'F-58: ...' };
      expect(HL.knownFinding(combined)).toBeNull();                        // the old substring match hid this real failure
      expect(HL.knownFinding({ ...f58, status: 'fail' })).toBeNull();      // a failing item is never suppressed
    });
    it('a combined lidar item (real fail + F-58 text) keeps the chip red', () => {
      const combined = { id: 'fields', title: 'NaN / inf / constant fields', status: 'fail', value: 'x 5.0% NaN; delta_t all-NaN (F-58)', hint: 'x' };
      const frame = { summary: { status: 'fail', counts: { ok: 1, warn: 0, fail: 1 }, worst: [{ ...combined, row: 'lidar' }] },
        rows: [{ id: 'lidar', status: 'fail', items: [combined, f58] }] };
      const c = HL.chipState(frame);
      expect(c.status).toBe('fail');
      expect(c.text).toBe('1 fail · 1 known');
      expect(HL.rowStatus(frame.rows[0])).toBe('fail');
    });
    it('the sequence line names the known findings next to the counts', () => {
      const seq = { frames: [0, 1, 2], summary: { counts: { fail: 0, warn: 0 }, known: [{ known: 'F-58', row: 'lidar', frames: 3 }] } };
      const c = HL.chipState({ summary: { status: 'ok', counts: { ok: 4, warn: 0, fail: 0 }, worst: [], known: [{ row: 'lidar', title: 'k', status: 'warn', value: 'v', known: 'F-58' }] } }, seq);
      expect(c.title.includes('0 fail / 0 warn cells over 3 frames (known, not counted: F-58 lidar in 3 frames)')).toBe(true);
      expect(c.text).toBe('health ok · 1 known');
    });
    it('the badge ignores known items but they stay counted as known', () => {
      const frame = { summary: { status: 'warn', counts: { ok: 3, warn: 1, fail: 0 }, worst: [f58].map((x) => ({ ...x, row: 'lidar' })) },
        rows: [{ id: 'lidar', status: 'warn', items: [f58, { id: 'n', title: 'n', status: 'ok', value: 1 }] }, { id: 'radar', status: 'ok', items: [{ id: 'n', title: 'n', status: 'ok', value: 1 }] }] };
      const c = HL.chipState(frame);
      expect(c.status).toBe('ok');
      expect(c.text).toBe('health ok · 1 known');
      expect(c.title.includes('KNOWN F-58')).toBe(true);
      expect(HL.rowStatus(frame.rows[0])).toBe('ok');
      expect(HL.frameStatus(frame).counts).toEqual({ ok: 2, warn: 0, fail: 0 });
    });
    it('a real failure next to a known one still lights the badge', () => {
      const frame = { summary: { status: 'fail', counts: { ok: 1, warn: 1, fail: 1 }, worst: [{ ...real, row: 'radar' }, { ...f58, row: 'lidar' }] },
        rows: [{ id: 'lidar', status: 'warn', items: [f58] }, { id: 'radar', status: 'fail', items: [real] }] };
      const c = HL.chipState(frame);
      expect(c.status).toBe('fail');
      expect(c.text).toBe('1 fail · 1 known');
    });
    it('summary-only answers (no rows) use the backend summary, which leaves known items out', () => {
      const s = HL.frameStatus({ summary: { status: 'ok', counts: { ok: 4, warn: 0, fail: 0 }, worst: [], known: [{ row: 'lidar', title: 'k', status: 'warn', value: 'v', known: 'F-58' }] } });
      expect(s.status).toBe('ok');
      expect(s.known.length).toBe(1);
      expect(s.known[0].finding).toBe('F-58');
    });
  });
}
