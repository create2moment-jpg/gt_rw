// @ts-check
/** Settings tab layout (js/tabs/settings_logic.js, redesign 2026-12-05). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const SL = await import(base + 'js/tabs/settings_logic.js');
  const R = (/** @type {any} */ o) => ({ label: o.key, group: 'plot', type: 'int', modified: false, ...o });

  describe('settings.layout', () => {
    it('lists only categories that have settings, with changed counts', () => {
      const side = SL.sidebar([R({ key: 'appearance.theme', group: 'appearance', modified: true }), R({ key: 'x.y', group: 'nope' })]);
      expect(side.map((/** @type {any} */ c) => c.id).join()).toBe('appearance,advanced');   // unknown group -> Developer
      expect(side[0].changed).toBe(1);
    });
    it('keeps small categories in one card and folds the rest into Advanced sections', () => {
      const small = SL.layout([R({ key: 'b', label: 'B' }), R({ key: 'a', label: 'A' })]);
      expect(small.main.map((/** @type {any} */ r) => r.key).join()).toBe('a,b');
      expect(small.advanced.length).toBe(0);
      const rows = [R({ key: 'player.point_size' }), R({ key: 'player.lidar.max_points' }), R({ key: 'player.filter.max_range_m', label: 'Max range' }),
        R({ key: 'player.filter.min_height_m', label: 'Min height' }), R({ key: 'player.health.spike_ratio' }), R({ key: 'player.zzz' }), R({ key: 'player.warm.depth' })];
      const lay = SL.layout(rows);
      expect(lay.main.map((/** @type {any} */ r) => r.key).join()).toBe('player.lidar.max_points,player.point_size');   // ESSENTIAL order
      expect(lay.advanced.map((/** @type {any} */ s) => s.title).join()).toBe('Filters,Read-ahead,Sensor health,More');
      expect(lay.advanced[0].rows.map((/** @type {any} */ r) => r.label).join()).toBe('Max range,Min height');
    });
    it('picks the control from the type', () => {
      expect(SL.controlKind({ type: 'bool' })).toBe('switch');
      expect(SL.controlKind({ type: 'enum', key: 'appearance.theme', choices: ['dark', 'light', 'auto'] })).toBe('segmented');
      expect(SL.controlKind({ type: 'enum', key: 'k', choices: ['uniform', 'range-stratified', 'keep-in-boxes'] })).toBe('menu');
      expect(SL.controlKind({ type: 'float' })).toBe('number');
      expect(SL.controlKind({ type: 'list', items: 'str' })).toBe('tags');
      expect(SL.controlKind({ type: 'list', items: 'float', lengths: [0, 4] })).toBe('text');
      expect(SL.controlKind({ type: 'str' })).toBe('text');
    });
    it('reads choices and apply modes in words', () => {
      expect(SL.choiceText('player.play_speed', '0')).toBe('Max');
      expect(SL.choiceText('x', 'range-stratified')).toBe('Range stratified');
      expect(SL.applyNote({ apply: 'restart' })).toBe('Takes effect after the workbench restarts');
      expect(SL.applyNote({ apply: 'live' })).toBe('');
    });
    it('searches every category and filters changed / auto', () => {
      const rows = [R({ key: 'gpu.precision', label: 'Precision', group: 'gpu', auto: true }), R({ key: 'player.point_size', label: 'Point size', modified: true })];
      expect(SL.search(rows, 'point').length).toBe(1);
      expect(SL.search(rows, 'gpu prec').length).toBe(1);
      expect(SL.search(rows, 'changed')[0].key).toBe('player.point_size');
      expect(SL.search(rows, 'auto')[0].key).toBe('gpu.precision');
      expect(SL.search(rows, '').length).toBe(0);
    });
    it('toggles tags without duplicates', () => {
      expect(SL.toggleTag(['a'], ' b ', true).join()).toBe('a,b');
      expect(SL.toggleTag(['a', 'b'], 'a', true).join()).toBe('a,b');
      expect(SL.toggleTag(['a', 'b'], 'a', false).join()).toBe('b');
      expect(SL.toggleTag(['a'], '', true).join()).toBe('a');
    });
  });
}
