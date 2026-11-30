// @ts-check
/** Training timeline pure logic (js/tabs/ext/trainprobe_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const T = await import(base + 'js/tabs/ext/trainprobe_logic.js');
  const timeline = {
    steps: [
      { step: 1000, summary: { recall: 0.2, precision: 0.5, fp: 90, fn: 300, per_class: { car: { recall: 0.3 }, pedestrian: { recall: 0 } },
        box: { err_mean: 0.9, err_p90: 2.0, score_mean: 0.4 }, slots: { by_kind: { learned: { tp: 50, fp: 80 }, memory: { tp: 10, fp: 10 } } },
        contrib: { source: 'q.layer.contrib', shares: { camera: 0.64, lidar: 0.36 } } } },
      { step: 2000, summary: { recall: 0.6, precision: 0.8, fp: 40, fn: 120, per_class: { car: { recall: 0.7 } },
        box: { err_mean: 0.5 }, slots: { by_kind: { learned: { tp: 80, fp: 30 } } }, contrib: null } },
      { step: 3000, summary: { recall: 0.9, precision: 0.95, fp: 5, fn: 30, per_class: { car: { recall: 0.95 }, pedestrian: { recall: 0.8 } },
        box: { err_mean: 0.2 }, slots: { by_kind: { learned: { tp: 90, fp: 4 }, memory: { tp: 70, fp: 1 } } },
        contrib: { source: 'q.layer.contrib', shares: { camera: 0.25, lidar: 0.75 } } } },
    ],
  };

  describe('trainprobe.series', () => {
    it('extracts summary paths with nulls for missing values', () => {
      expect(T.seriesOf(timeline.steps, 'recall')).toEqual([0.2, 0.6, 0.9]);
      expect(T.seriesOf(timeline.steps, 'per_class.pedestrian.recall')).toEqual([0, null, 0.8]);
      expect(T.seriesOf(timeline.steps, 'contrib.shares.lidar')).toEqual([0.36, null, 0.75]);
      expect(T.getPath({ a: { b: 1 } }, 'a.c.d')).toBe(null);
    });
    it('builds every metric chart on the probe step axis', () => {
      const charts = T.metricCharts(timeline);
      expect(charts.map((/** @type {any} */ c) => c.id)).toEqual(['pr', 'errors', 'class', 'box', 'slots', 'contrib']);
      for (const c of charts) expect(c.x).toEqual([1000, 2000, 3000]);
      const cls = charts.find((/** @type {any} */ c) => c.id === 'class');
      expect(cls.series.map((/** @type {any} */ s) => s.name)).toEqual(['car', 'pedestrian']);
      const slots = charts.find((/** @type {any} */ c) => c.id === 'slots');
      expect(slots.series.map((/** @type {any} */ s) => s.name)).toEqual(['learned TP', 'learned FP', 'memory TP', 'memory FP']);
      expect(slots.series[2].values).toEqual([10, null, 70]);
      const con = charts.find((/** @type {any} */ c) => c.id === 'contrib');
      expect(con.note.includes('measured')).toBe(true);
      expect(T.contribNote([{ summary: {} }]).includes('no contribution')).toBe(true);
      expect(T.contribNote([{ summary: { contrib: { source: 'q.layer.sensor_norm' } } }]).includes('hypothesis')).toBe(true);
    });
    it('splits loss series into losses and LR', () => {
      const ls = T.lossSeries({ log: 'x', steps: [0, 50], series: { train_total_loss: [3, 2], 'lr-AdamW': [0.1, 0.2] }, lr: ['lr-AdamW'] });
      expect(ls.x).toEqual([0, 50]);
      expect(ls.loss.map((/** @type {any} */ s) => s.name)).toEqual(['total_loss']);
      expect(ls.lr.map((/** @type {any} */ s) => s.name)).toEqual(['lr-AdamW']);
      expect(T.lossSeries({ log: null })).toBe(null);
    });
  });

  describe('trainprobe.scrubber', () => {
    it('finds the nearest probe step', () => {
      expect(T.nearestStepIndex([1000, 2000, 3000], 2400)).toBe(1);
      expect(T.nearestStepIndex([1000, 2000, 3000], 2500)).toBe(1);   // tie -> earlier
      expect(T.nearestStepIndex([1000, 2000, 3000], 99999)).toBe(2);
      expect(T.nearestStepIndex([], 5)).toBe(-1);
    });
    it('maps a step to its bundle', () => {
      const info = { steps: [{ step: 1000, bundles: { sparse_detection: 'r__s000001000' } }, { step: 2000, bundles: { other: 'r__s000002000__other' } }] };
      expect(T.runKeyOf(info, 1000, 'sparse_detection')).toBe('r__s000001000');
      expect(T.runKeyOf(info, 2000, 'sparse_detection')).toBe('r__s000002000__other');
      expect(T.runKeyOf(info, 3000, 'sparse_detection')).toBe(null);
    });
  });

  describe('trainprobe.objects', () => {
    const rows = [
      { key: 's1/t1', cls_name: 'car', category: 'early', learned_step: 1000, crossings: 0, final_recall: 1, frames: 12 },
      { key: 's1/t2', cls_name: 'car', category: 'late', learned_step: 9000, crossings: 1, final_recall: 1, frames: 12 },
      { key: 's2/t3', cls_name: 'pedestrian', category: 'never', learned_step: null, crossings: 0, final_recall: 0, frames: 10 },
      { key: 's1/t4', cls_name: 'pedestrian', category: 'flicker', learned_step: 15000, crossings: 13, final_recall: 1, frames: 12 },
      { key: 's2/t5', cls_name: 'cyclist', category: 'mid', learned_step: 4000, crossings: 1, final_recall: 0.5, frames: 3 },
    ];
    it('sorts: learned late, never, flicker, final recall', () => {
      expect(T.sortTracks(rows, 'learned_late').map((/** @type {any} */ r) => r.key)).toEqual(['s1/t4', 's1/t2', 's2/t5', 's1/t1', 's2/t3']);
      expect(T.sortTracks(rows, 'never')[0].key).toBe('s2/t3');
      expect(T.sortTracks(rows, 'flicker')[0].key).toBe('s1/t4');
      expect(T.sortTracks(rows, 'final_recall').map((/** @type {any} */ r) => r.key).slice(0, 2)).toEqual(['s2/t3', 's2/t5']);
      expect(T.sortTracks(rows, 'bogus')[0].key).toBe('s1/t1');
      expect(rows[0].key).toBe('s1/t1');   // input not mutated
    });
    it('filters by category, class and id text', () => {
      expect(T.filterTracks(rows, { category: 'late' }).length).toBe(1);
      expect(T.filterTracks(rows, { cls: 'pedestrian' }).length).toBe(2);
      expect(T.filterTracks(rows, { category: 'all', cls: 'all', text: 'S2/' }).length).toBe(2);
    });
    it('sparklines for recall and FP presence', () => {
      expect(T.sparkline([0, 0.5, 1, null])).toBe('▁▅█·');
      expect(T.recallValues({ series: [{ recall: 0 }, { recall: null }, { recall: 1 }] })).toEqual([0, null, 1]);
      expect(T.presenceValues({ series: [{ n: 0 }, { n: 3 }] })).toEqual([0, 1]);
    });
  });

  describe('trainprobe.events', () => {
    const ev = [
      { step: 2000, kind: 'learned', late: false }, { step: 9000, kind: 'learned', late: true },
      { step: 6000, kind: 'fp_appeared' }, { step: 11000, kind: 'fp_disappeared' }, { step: 15000, kind: 'never_learned' },
      { step: 15000, kind: 'learned', flicker: true },
    ];
    it('filters kinds, late-only learning and a step bound', () => {
      expect(T.filterEvents(ev, { kinds: new Set(T.EVENT_KINDS), lateOnly: true }).length).toBe(5);
      expect(T.filterEvents(ev, { kinds: new Set(['learned']), lateOnly: false }).length).toBe(3);
      expect(T.filterEvents(ev, { kinds: new Set(T.EVENT_KINDS), lateOnly: false, maxStep: 6000 }).map((/** @type {any} */ e) => e.step)).toEqual([2000, 6000]);
    });
  });

  describe('trainprobe.navigation', () => {
    it('opens a probe bundle with a run switch and selection', () => {
      expect(T.openPatch({ run: 'r__s1' })).toEqual({ run: 'r__s1' });
      expect(T.openPatch({ run: 'r__s1', seq: 'seq_0001', frame: 6, det: 3 })).toEqual({ run: 'r__s1', seq: 'seq_0001', frame: 6, selectedDet: 3, selectedGt: null, selectedQuery: null, selectedTrack: null });
      expect(T.openPatch({ run: 'r', seq: 's', frame: 0, gt: 7 }).selectedGt).toBe(7);
    });
    it('builds the FP Backtrace diff patch (run A = where the object is detected)', () => {
      expect(T.traceDiffPatch({ run_a: 'A', run_b: 'B', seq: 's', frame: 4, det: 9 })).toEqual({ run: 'A', runB: 'B', seq: 's', frame: 4, selectedDet: 9, selectedGt: null, selectedQuery: null, selectedTrack: null });
    });
    it('formats values and deltas', () => {
      expect(T.fmt(0.12345)).toBe('0.123');
      expect(T.fmt(null)).toBe('—');
      expect(T.fmtDelta(0.2, 0.5)).toBe('+0.3');
      expect(T.fmtDelta(5, 2, 0)).toBe('-3');
      expect(T.fmtDelta(null, 1)).toBe('—');
    });
  });
}
