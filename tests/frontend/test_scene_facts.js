// @ts-check
/** "Build scene facts": the hand-over to Run Control and "Use this store" (js/tabs/ext/scene_facts_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const F = await import(base + 'js/tabs/ext/scene_facts_logic.js');

  describe('scene_facts.logic', () => {
    it('fills the known folders into the form, chooses the command and keeps the mode on Check', () => {
      const state = /** @type {any} */ ({ values: { scene_facts: { FACTS_SEQUENCES: '5' } } });
      const put = F.applyToLauncher(state, { store: '/s', data: '/d', split: 'train' });
      expect(state.command).toBe('scene_facts');
      expect(state.touched.scene_facts).toBe(true);
      expect(JSON.stringify(state.values.scene_facts)).toBe(JSON.stringify({ FACTS_SEQUENCES: '5', FACTS_MODE: 'check', FACTS_STORE: '/s', FACTS_DATA: '/d', FACTS_SPLIT: 'TRAIN' }));
      expect(Object.keys(put).join()).toBe('FACTS_MODE,FACTS_STORE,FACTS_DATA,FACTS_SPLIT');
    });
    it('empty folders are not written; an unknown split is left to the default', () => {
      const state = /** @type {any} */ ({});
      F.applyToLauncher(state, { store: '', data: '', split: 'weird' });
      expect(JSON.stringify(state.values.scene_facts)).toBe(JSON.stringify({ FACTS_MODE: 'check' }));
      expect(F.formSplit('validation')).toBe('VAL');
      expect(F.formSplit('tiny_val')).toBe('TINY_VAL');
    });
    it('reads the last SCENE_FACTS_USE line of a log and turns it into the settings of the folder form', () => {
      const log = '12:00:01 something\n12:00:02 SCENE_FACTS_USE {"store": "/a", "data": "/d1", "split": "test"}\n12:05:00 SCENE_FACTS_USE {"store": "/b", "data": "/d", "split": "train"}\n';
      const use = F.factsUseOf(log);
      expect(use.store).toBe('/b');
      expect(JSON.stringify(F.useSettings(use))).toBe(JSON.stringify({ 'sensor_state.enabled': true, 'sensor_state.store_folder': '/b', 'sensor_state.dataset_folder': '/d', 'sensor_state.split': 'train' }));
      expect(F.factsUseOf('no such line')).toBe(null);
      expect(F.factsUseOf('SCENE_FACTS_USE {broken')).toBe(null);
    });
  });
}
