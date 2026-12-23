// @ts-check
/** One identity for a model (tabs/ext/identity.js): what the line says, what is left out, two imports of one model, names given in Storage. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const I = await import(base + 'js/tabs/ext/identity.js');
  const sha = '0123456789abcdef0123456789abcdef';
  const model = (/** @type {any} */ o = {}) => ({ id: 'm1', run_id: 'r1', name: 'night', meta: { config_name: 'cfg_a', checkpoint_sha256: sha, created_utc: '2026-01-02T10:00:00Z' }, ...o });
  const facts = { dataset_name: 'set', version: 'fedcba9876543210', sequences: 340 };

  describe('identity', () => {
    it('says model, checkpoint, config, data, sequences and the matching rule', () => {
      const text = I.identityText(model({ name: 'Baseline' }), facts, { kind: 'auto', distance_m: 2, score_limit: 0.3 });
      expect(text).toBe('Baseline · checkpoint 0123456789ab · cfg_a · data set, version fedcba98 · 340 sequences · automatic labels · same class within 2 m, score >= 0.30');
    });
    it('a name that says nothing is replaced by config and checkpoint, each said once', () => {
      expect(I.identityText(model())).toBe('cfg_a · checkpoint 0123456789ab');
      expect(I.modelName(model())).toBe('cfg_a + checkpoint 01234567');
    });
    it('parts that are not known are left out', () => {
      expect(I.identityText({ name: 'B', meta: {} }, { sequences: 1 })).toBe('B · 1 sequence');
      expect(I.identityText({ name: 'night', meta: { created_utc: '2026-01-02T10:00:00Z' } }).startsWith('night · ')).toBe(true);   // never "night" alone
    });
    it('two imports of one model are told apart by their date, and by the time on one day', () => {
      const a = model(), b = model({ id: 'm2', meta: { ...model().meta, created_utc: '2026-03-04T10:00:00Z' } });
      expect(I.modelName(a, [a, b])).toBe(`cfg_a + checkpoint 01234567 · ${I.dateWords(a.meta.created_utc)}`);
      const c = model({ id: 'm3', meta: { ...model().meta, created_utc: '2026-01-02T11:30:00Z' } });
      expect(I.modelName(a, [a, c])).toBe(`cfg_a + checkpoint 01234567 · ${I.dateWords(a.meta.created_utc, true)}`);
    });
    it('match sets get the model names; several sets of one run also their matching; an unknown one keeps its own', () => {
      const catalogue = { dataset_version: 'fedcba9876543210', models: [model()], store: { facts: { dataset_name: 'set' } } };
      const sets = [{ match_set_id: 'm1', run_id: 'r1', run_name: 'night', distances: [2] }, { match_set_id: 'x', run_id: 'r9', run_name: 'other' }];
      I.labelSets(sets, catalogue);
      expect([sets[0].label, sets[1].label].join()).toBe('cfg_a + checkpoint 01234567,');
      expect(sets[0].who).toBe('cfg_a · checkpoint 0123456789ab · data set, version fedcba98');
      const two = [{ match_set_id: 'm1', run_id: 'r1', distances: [2] }, { match_set_id: 'm0', run_id: 'r1', distances: [0.5, 2] }];
      I.labelSets(two, catalogue);
      expect(two[1].label.includes('0.5/2 m')).toBe(true);
    });
  });
}
