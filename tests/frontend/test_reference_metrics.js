// @ts-check
/** Overview "Reference evaluator" card data (js/core/referenceMetrics.js; manifest.reference_metrics, schema 1.5). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const R = await import(base + 'js/core/referenceMetrics.js');
  // the key set DetectionEval.run() returns (all.mAP, all.m<ERR>, <class>.AP, <class>.num_samples; no NDS)
  const rm = {
    evaluator: 'DetectionMetric', forwards: 40, score_threshold: 0.3,
    sectors: {
      'radar-only': { rear: { 'all.mAP': 0.2, 'all.mATE': 0.5, 'car.AP': 0.25, junk: null } },
      all: { rear: { 'all.mAP': 0.5, 'all.mATE': 0.4, 'all.mASE': 0.2, 'all.mAOE': 0.3, 'all.mAVE': 0.6, 'all.mAAE': 0.1,
        'car.AP': 0.6, 'car.num_samples': 1200, 'all.num_samples': 1200 } },
      fc1: { rear: { 'all.mAP': 0.6, 'all.mATE': 0.45 } },
    },
    errors: { fc1: 'update failed: KeyError' },
  };
  describe('reference metrics card', () => {
    it('rows per sector and subset, the full circle first, only numbers kept', () => {
      const t = /** @type {any} */ (R.referenceTable(rm));
      expect(t.rows.map((/** @type {any} */ r) => r.sector).join()).toBe('all,radar-only,fc1');
      expect(t.rows[1].values.junk).toBe(undefined);
      expect(t.forwards).toBe(40);
      expect(t.threshold).toBe(0.3);
      expect(t.errors.length).toBe(1);
    });
    it('columns are the reference headline metrics present (no NDS), one per label', () => {
      const t = /** @type {any} */ (R.referenceTable(rm));
      expect(t.columns.map((/** @type {any} */ c) => c.label).join()).toBe('mAP,mATE,mASE,mAOE,mAVE,mAAE,GT boxes');
    });
    it('invented names are not headline columns', () => {
      const t = /** @type {any} */ (R.referenceTable({ sectors: { all: { s: { mean_ap: 1, nd_score: 2, 'all.mAP': 0.5 } } } }));
      expect(t.columns.map((/** @type {any} */ c) => c.key).join()).toBe('all.mAP');
    });
    it('falls back to the first numeric keys when no headline name is present', () => {
      const t = /** @type {any} */ (R.referenceTable({ sectors: { all: { s: { 'zz.x': 1, 'aa.y': 2 } } } }));
      expect(t.columns.map((/** @type {any} */ c) => c.key).join()).toBe('aa.y,zz.x');
    });
    it('absent or malformed input gives no card', () => {
      expect(R.referenceTable(undefined)).toBe(null);
      expect(R.referenceTable({ sectors: 3 })).toBe(null);
      expect(R.fmtMetric(0.12345)).toBe('0.123');
      expect(R.fmtMetric(null)).toBe('—');
      expect(R.fmtMetric(1200)).toBe('1200');
    });
  });
}
