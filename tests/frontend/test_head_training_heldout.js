// @ts-check
/** Head in training, the check on unseen recordings (js/tabs/ext/head_training_heldout.js and its _logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/head_training_heldout_logic.js');
  const { heldoutCard } = await import(base + 'js/tabs/ext/head_training_heldout.js');
  const group = (/** @type {any} */ over = {}) => ({ found: 60, labels: 100, share: 60, change: 0, low: null, high: null, ...over });
  const row = (/** @type {number} */ step, /** @type {any} */ over = {}) => ({
    step, run: `t_step_${step}`, state: 'ok', why: '', limit: 0.3, false_per_frame: 1, groups: { all: group(), 'class:thing': group(), far: group({ share: null, labels: 0, found: 0 }) }, ...over,
  });
  const doc = (/** @type {any} */ over = {}) => ({
    heldout: {
      status: 'finished', rehearsal: false, split: 'VALIDATION', recordings: 30, frames: 1200, false_per_frame: 1.5, reference_step: 100,
      rows: [row(100), row(300, { groups: { all: group({ share: 66.04, change: 6, low: 2, high: 9 }), 'class:thing': group({ share: 55, change: -5, low: -8, high: -1 }) } })],
      sentences: ['Step 300 finds 6.0 points more than step 100 (range 2.0 to 9.0).'], notes: [], ...over,
    },
  });

  describe('head_training_heldout.logic', () => {
    it('orders the groups: all, classes, far, then by place', () => {
      const rows = [row(1, { groups: { frames_11_on: group(), far: group(), 'class:b': group(), 'class:a': group(), all: group() } })];
      expect(L.groupKeys(rows)).toEqual(['all', 'class:a', 'class:b', 'far', 'frames_11_on']);
      expect(L.groupName('class:a')).toBe('a');
    });
    it('marks a change only when its range excludes zero, and none for the reference', () => {
      expect(L.cell(group({ share: 66.04, change: 6, low: 2, high: 9 }), false)).toEqual({ value: '66.0 %', change: '+6.0 (+2.0 to +9.0)', level: 'up', title: '60 of 100 labels found' });
      expect(L.cell(group({ change: -1, low: -3, high: 2 }), false).level).toBe('');
      expect(L.cell(group(), true).change).toBe('');
      expect(L.cell(group({ share: null }), false).value).toBe('—');
      expect(L.cell(undefined, false).value).toBe('—');
    });
    it('says why a step has no numbers and that a check is not finished', () => {
      expect(L.note(row(1, { state: 'too_few', groups: null }))).toBe('Too few boxes');
      expect(L.note(row(1, { why: 'fewer false boxes' }))).toBe('Lower bound');
      expect(L.warning(doc({ status: 'running' }).heldout)).toContain('goes on where it stopped');
      expect(L.warning(doc({ rehearsal: true }).heldout)).toContain('rehearsal');
      expect(L.warning(doc().heldout)).toBe('');
    });
    it('draws lines only for measured steps and groups with labels', () => {
      const p = L.lines([row(100), row(200, { state: 'failed', groups: null })]);
      expect(p.x).toEqual([100]);
      expect(p.series.map((/** @type {any} */ s) => s.name)).toEqual(['All']);
    });
  });

  describe('head_training_heldout.card', () => {
    it('names the command when nothing was checked', () => {
      const el = heldoutCard({ heldout: null, why: 'This training has not been checked on unseen recordings yet.' });
      expect(el.textContent).toContain('74_check_checkpoints.sh');
      expect(el.textContent).toContain('not been checked');
      el.destroy();
    });
    it('shows the sentences, the table of all steps and the picture', () => {
      const el = heldoutCard(doc());
      expect(el.querySelectorAll('tbody tr').length).toBe(2);
      expect(el.textContent).toContain('Step 300 finds 6.0 points more');
      expect(el.textContent).toContain('100 (reference)');
      expect(!!el.querySelector('canvas')).toBe(true);
      el.destroy();
    });
    it('draws no picture for one step', () => {
      const el = heldoutCard(doc({ rows: [row(100)] }));
      expect(el.querySelector('canvas')).toBe(null);
      el.destroy();
    });
  });
}
