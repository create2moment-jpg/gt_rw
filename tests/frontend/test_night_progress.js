// @ts-check
/** The bar under the log of a running night (js/tabs/ext/night_progress.js). */
import { describe, it, expect } from './runner.js';

const STEPS = [['facts', 'Scene facts'], ['evaluate', 'Inference'], ['again', 'Second try'], ['match', 'Matching']].map(([id, label]) => ({ id, label }));
const doc = (/** @type {any} */ o = {}) => ({ version: 1, steps: STEPS, step: 'evaluate', facts: { done: 340, of: 340 }, total: 340, done: 96, without: 1, again: null, to_go_s: 4800, spent: { start: 50, data: 50, predict: 300 },
  part: { number: 4, of: 11, total: 32, done: 5, phase: 'predict', phases: { start: 48, data: 12, predict: 130 }, second: false }, ...o });

/** @param {string} base */
export async function register(base) {
  const N = await import(base + 'js/tabs/ext/night_progress.js'), L = await import(base + 'js/tabs/ext/launcher_logic.js');
  describe('the progress of a night', () => {
    it('counts the running part too, and says where it is', () => {
      const w = N.progressWords(doc());
      expect([w.head, w.side, w.togo, w.part.label]).toEqual(['101 of 340', ['1 without a result'], 'about 1h 20m to go for this step', 'Part 4 of 11: 5 of 32']);
      expect(w.steps.map((/** @type {any} */ s) => s.state)).toEqual(['done', 'now', 'next', 'next']);
      expect(w.part.phases.map((/** @type {any} */ s) => [s.label, s.time, s.state])).toEqual([['Start-up', '48s', 'done'], ['Read', '12s', 'done'], ['Inference', '2m 10s', 'now'], ['Write', '', 'next']]);
      expect(w.spent).toBe('Time so far: start-up 13 %, read 13 %, inference 75 %');
      expect(Math.round(100 * L.progressFrac({ progress: doc() }))).toBe(30);
    });
    it('a second time is counted for itself; scene facts have their own count', () => {
      const w = N.progressWords(doc({ step: 'again', done: 340, without: 0, again: { done: 32, total: 40 }, part: { number: 0, of: 11, total: 8, done: 3, phase: 'start', phases: {}, second: true } }));
      expect([w.head, w.side, w.part.label]).toEqual(['340 of 340', ['second time: 35 of 40'], 'Second time: 3 of 8']);
      expect(N.progressWords(doc({ step: 'facts', facts: { done: 12, of: 340 }, part: null })).head).toBe('12 of 340');
      expect(N.progressWords(doc({ step: 'facts', facts: null, part: null, done: 0 })).head).toBe('0 of 340');
    });
    it('is hidden when a run says nothing', () => {
      const b = N.createNightProgress();
      b.show(doc());
      expect([b.el.hidden, b.el.querySelector('[role=progressbar]').getAttribute('aria-valuenow')]).toEqual([false, '29']);
      b.show(null);
      expect([b.el.hidden, b.el.childNodes.length]).toEqual([true, 0]);
    });
  });
}
