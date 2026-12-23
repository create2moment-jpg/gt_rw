// @ts-check
/** "Take over an earlier model run" (js/tabs/ext/take_run_logic.js): the values of its form and the next step after it. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const T = await import(base + 'js/tabs/ext/take_run_logic.js');
  const ID = '0a'.repeat(16);
  const run = (/** @type {any} */ o = {}) => ({ name: 't1', command: 'take_run', status: 'ok', exit_code: 0, ...o, facts: { mode: 'take', from: '/s', store: '/s_results/model_b', run: ID, base: '/s', ...(o.facts || {}) } });
  const LOG = `10:00:00 STATUS taking the run over\nTAKE_RUN_USE {"run_id": "${ID}", "run_name": "model b"}\n10:00:01 STATUS finished\n`;
  const steps = (/** @type {any} */ n) => n.steps.map((/** @type {any} */ s) => s.label).join();

  describe('take over a run', () => {
    it('the store gives the run and the scene facts, the folder is beside it with a plain name', () => {
      expect(T.takeValues('/s/', { run_id: ID, name: 'Radar model (v2)' })).toEqual({ TAKE_MODE: 'take', TAKE_FROM: '/s/', TAKE_RUN: ID, TAKE_STORE: '/s_results/Radar_model_v2', TAKE_BASE: '/s/' });
      expect(T.folderName('../..')).toBe('model');
    });
    it('matched: its results open with the scene facts of the base', () => {
      const n = T.takeNext(run(), LOG);
      expect(`${n.status}|${steps(n)}`).toBe('taken over|Show results');
      expect(n.open).toEqual({ store: '/s_results/model_b', base: '/s', data: '', split: '', runs: ['model b'], ids: [ID] });
      expect(T.takeOpen(run()).ids).toEqual([ID]);
    });
    it('exit 1: the boxes are there, the next step is matching on the CPU', () => {
      const n = T.takeNext(run({ status: 'failed', exit_code: 1 }), LOG);
      expect(`${n.status}|${steps(n)}|${n.steps[0].step}|${n.open}`).toBe('taken over, not matched yet|Match again (CPU)|match|null');
      expect(T.takeNext(run({ status: 'failed', exit_code: 1, rerun: false }), LOG).hint).toContain('Match again');
      expect(T.takeOpen(run({ status: 'failed', exit_code: 1 }))).toBe(null);
    });
    it('refused: the reason and where to correct it; stopped: continue; other commands and live runs: nothing', () => {
      const n = T.takeNext(run({ status: 'failed', exit_code: 2 }), 'CHECK FAILED: no results in /x: choose the store that has the run');
      expect(`${n.problem}|${n.hint}|${steps(n)}`).toBe('CHECK FAILED: no results in /x: choose the store that has the run|Correct it in the form, then Start.|');
      expect(steps(T.takeNext(run({ status: 'interrupted', exit_code: 130 }), ''))).toBe('Continue');
      expect(T.takeNext(run({ status: 'running' }), '')).toBe(null);
      expect(T.takeNext({ command: 'overnight', status: 'ok' }, '')).toBe(null);
    });
  });
}
