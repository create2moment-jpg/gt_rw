// @ts-check
/** Head in training, the closer looks: class x distance, signal and time rows, pair (js/tabs/ext/head_training_slices_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/head_training_slices_logic.js');
  const row = (/** @type {any} */ over = {}) => ({ kind: 'auto', class: 0, range: 0, labels: 500, obj: 0.4, found: 0.8, dist: 0.5, false: 3, grey: false, ...over });
  const slices = (/** @type {any[]} */ rows, classes = ['car', 'pedestrian']) => ({ classes, bins: { range: [30, 60, 100], length: [1.5, 6] }, rows, length: [], seen: { auto: [30, 10] } });

  describe('head_training_slices.table', () => {
    it('names the columns from the edges of the bins', () => {
      expect(L.binNames([30, 60, 100])).toEqual(['under 30 m', '30 to 60 m', '60 to 100 m', '100 m and more']);
    });
    it('keeps empty cells empty and marks grey ones', () => {
      const t = L.sliceTable(slices([row(), row({ range: 2, labels: 50, grey: true }), row({ class: 1, found: 0.25 })]), 'distance', 'auto');
      expect(t.rows.map((/** @type {any} */ r) => r.name)).toEqual(['car', 'pedestrian']);
      expect([t.rows[0].cells[0].found, t.rows[0].cells[1], t.rows[0].cells[2].grey]).toEqual(['80 %', null, true]);
      expect(t.rows[0].cells[0].note).toContain('3 false boxes');
    });
    it('puts the other training beside, matched by the name of the class', () => {
      const other = slices([row({ class: 1, found: 0.5 })], ['truck', 'car']);
      const t = L.sliceTable(slices([row(), row({ range: 1 })]), 'distance', 'auto', other);
      expect([t.rows[0].cells[0].other, t.rows[0].cells[1].other]).toEqual(['50 %', 'no labels']);
    });
    it('lists kinds and the class mix', () => {
      const s = slices([row(), row({ kind: 'manual' })]);
      expect(L.sliceKinds(s)).toEqual(['manual', 'auto']);
      expect(L.classMix({ ...s, seen: { auto: [30, 10], manual: [5, 0] } })).toEqual({ head: ['Class', 'automatic labels', 'manual labels'], rows: [['car', '75.0 % (30)', '100.0 % (5)'], ['pedestrian', '25.0 % (10)', 'none']] });
    });
  });

  describe('head_training_slices.sentences', () => {
    it('says once why a part is missing', () => {
      expect(L.notRecorded({ start: {} }, 'Class mix')).toBe('Class mix: not recorded (older training).');
      expect(L.notRecorded({ start: { extras: ['time'] } }, 'Class mix')).toBe('Class mix: not recorded (switched off or failed).');
    });
    it('gives shares of the sensor frames and words the time examples', () => {
      expect(L.signalRows({ rows: [{ kind: 'auto', sensor: 'lidar', frames: 200, off: 20, silent: 1 }] })).toEqual([['automatic labels', 'lidar', '200', '10.0 %', '0.5 %']]);
      expect(L.timeExample({ what: 'too_fast', value: 90 })).toEqual(['impossible speed', '90 m/s']);
      expect(L.timeExample({ what: 'bad_step', value: null })).toEqual(['missing, negative or unusual time step', 'none']);
    });
    it('answers with the pair first and names the training of each unseen sentence', () => {
      expect(L.pairSentence({ said: ['A fair pair.'] }, 'x')).toBe('A fair pair.');
      expect(L.pairSentence(null, 'x')).toBe('x');
      expect(L.unseenSentences([['a', { heldout: { sentences: ['s.'] } }], ['b', { heldout: null }]])).toEqual(['a: s.']);
    });
  });
}
