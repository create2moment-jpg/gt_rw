// @ts-check
/** Query & Cohorts tab (js/tabs/ext/cohorts_*.js): deep links, result shaping, metric tables, predicates, views. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/cohorts_logic.js');
  const V = await import(base + 'js/tabs/ext/cohorts_views.js');
  const tab = await import(base + 'js/tabs/ext/cohorts.js');

  describe('cohorts deep links', () => {
    it('builds #/investigation links from result rows', () => {
      expect(L.linkForRow({ model_id: 'run a', seq_id: 's1', frame_index: 7, det_id: 3 }, { scoreThr: 0.3, distThr: 2 }))
        .toBe('#/investigation?run=run%20a&seq=s1&frame=7&det=3&score=0.3&dist=2');
      expect(L.linkForRow({ seq_id: 's1', frame_index: 2, gt_id: 5 }, { model: 'm' })).toBe('#/investigation?run=m&seq=s1&frame=2&gt=5');
      expect(L.linkForRow({ tp_model: 'a', seq_id: 's', frame_index: 1 })).toBe('#/investigation?run=a&seq=s&frame=1');
      expect(L.linkForRow({ seq_id: 's', frame_index: 1 })).toBeNull();
      expect(L.linkForRow({ model_id: 'a', seq_id: 's' })).toBeNull();
      expect(L.investigationLink({ run: 'a', seq: 's', frame: 3, det: 1, runB: 'b' })).toBe('#/investigation?run=a&seq=s&frame=3&det=1&runB=b');
    });
    it('detects linkable columns and maps rows', () => {
      expect(L.hasLinkColumns(['seq_id', 'frame_index', 'x'])).toBe(true);
      expect(L.hasLinkColumns(['class', 'n'])).toBe(false);
      expect(L.rowsToObjects(['a', 'b'], [[1, 2], [3, null]])).toEqual([{ a: 1, b: 2 }, { a: 3, b: null }]);
    });
  });

  describe('cohorts formatting', () => {
    it('cells, CIs, signed deltas', () => {
      expect(L.fmtCell(null)).toBe('NULL');
      expect(L.fmtCell(3)).toBe('3');
      expect(L.fmtCell(0.123456789)).toBe('0.1235');
      expect(L.fmtCell(0.00001234)).toBe('1.23e-5');
      expect(L.fmtCI([0.29031, 0.70969])).toBe('[0.290, 0.710]');
      expect(L.fmtCI(null)).toBe('—');
      expect(L.fmtSigned(0.5)).toBe('+0.500');
      expect(L.fmtSigned(-2, 0)).toBe('-2');
    });
    it('CSV escapes quotes, commas and newlines', () => {
      expect(L.toCsv(['a', 'b'], [[1, 'x,y'], [null, 'q"']])).toBe('a,b\n1,"x,y"\n,"q"""\n');
    });
  });

  describe('cohorts predicates', () => {
    it('extracts a cohort predicate from an object_state query', () => {
      expect(L.whereFromSql("SELECT * FROM object_state WHERE ignore = 0 AND class = 'car' ORDER BY distance_m")).toBe("class = 'car'");
      expect(L.whereFromSql('select x from object_state where distance_m > 30 limit 5;')).toBe('distance_m > 30');
      expect(L.whereFromSql('SELECT * FROM fp_forensics WHERE score > 0.5')).toBeNull();
      expect(L.cohortSql('')).toContain('WHERE ignore = 0 AND (1)');
    });
    it('cohort ids satisfy the backend rule', () => {
      const re = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
      for (const t of ['Far cars > 30 m', '__x', '', 'Ä ö ü'.repeat(30)]) expect(re.test(L.cohortId(t))).toBe(true);
      expect(L.cohortId('Far cars > 30 m')).toBe('far_cars_30_m');
    });
    it('inserts text at the caret', () => {
      expect(L.insertAt('SELECT  FROM t', 7, 7, 'x')).toEqual({ value: 'SELECT x FROM t', caret: 8 });
      expect(L.insertAt('abc', 1, 2, 'ZZ')).toEqual({ value: 'aZZc', caret: 3 });
    });
    it('groups examples by category in order', () => {
      const g = L.groupExamples([{ id: '1', category: 'fp', title: 'a', sql: 's' }, { id: '2', category: 'metrics', title: 'b', sql: 's' }, { id: '3', category: 'fp', title: 'c', sql: 's' }]);
      expect(g.map((x) => x.category)).toEqual(['fp', 'metrics']);
      expect(g[0].items.length).toBe(2);
    });
  });

  const evalRes = {
    population: { size: 18, frames: 6, tracks: 3, sha256: 'abcdef0123456789' }, match_config: { match_config_id: 'cfg' },
    fp_mode_resolved: 'all', comparisons: [{ baseline: 'a', candidate: 'b', paired_gt: 18, both_tp: 9, baseline_only_tp: 0, candidate_only_tp: 9, both_fn: 0, mcnemar_p: 0.0039 }],
    models: ['a', 'b'].map((id, i) => ({
      model_id: id, n_gt: 18, tp: i ? 18 : 9, fn: i ? 0 : 9, fp: i ? 0 : 16, recall: i ? 1 : 0.5, recall_ci95: [0.29, 0.71],
      precision: i ? 1 : 0.36, precision_ci95: [0.2, 0.55], fp_per_frame: i ? 0 : 2.667,
      loc_err_m: { mean: i ? 0.1 : 0.333, p90: 0.4 }, vel_err_m_s: { mean: 0 }, yaw_err_deg: { mean: 0 }, size_err: { mean: 0 },
      tracking: { mostly_tracked: i ? 3 : 1, partially_tracked: i ? 0 : 1, mostly_lost: i ? 0 : 1, mean_coverage: i ? 1 : 0.5, fragmentations: 0, id_switches: i ? 0 : 1 },
      fp_categories: i ? {} : { duplicate: 6, ghost_track: 6, persistent: 3, instantaneous: 1 },
      by_class: [{ class: 'car', tp: 9, fn: 3, recall: 0.75, recall_ci95: [0.5, 0.9] }],
    })),
  };

  describe('cohort metric table', () => {
    it('values per model, deltas and direction', () => {
      const rows = L.metricRows(evalRes);
      const rec = rows.find((r) => r.metric === 'Recall');
      expect(rec.values[0]).toBe('0.500 [0.290, 0.710]');
      expect(rec.delta).toBe('+0.500');
      expect(rec.better).toBe('up');
      const fp = rows.find((r) => r.metric === 'FP (restricted)');
      expect(fp.delta).toBe('-16');
      expect(fp.better).toBe('up');
      const loc = rows.find((r) => r.metric.startsWith('Loc.'));
      expect(loc.better).toBe('up');
      const ids = rows.find((r) => r.metric === 'ID switches');
      expect(ids.delta).toBe('-1');
      expect(L.metricRows({ models: [evalRes.models[0]] })[0].delta).toBeNull();
    });
    it('category bars sorted with shares', () => {
      const b = L.categoryBars({ persistent: 3, duplicate: 6, ghost_track: 6, instantaneous: 1 });
      expect(b.map((x) => x.key)).toEqual(['duplicate', 'ghost_track', 'persistent', 'instantaneous']);
      expect(b[0].share).toBeCloseTo(6 / 16, 6);
      expect(L.categoryBars({})).toEqual([]);
    });
    it('top concentrations filter by support and lift', () => {
      const conc = { features: [{ feature: 'class', bins: [{ bin: 'car', n: 10, fp: 5, lift: 2 }, { bin: 'ped', n: 4, fp: 1, lift: 5 }, { bin: 'x', n: 9, fp: 4, lift: 0.5 }] },
        { feature: 'score', bins: [{ bin: '[0.4, 0.5)', n: 5, fp: 5, lift: 3 }] }] };
      const t = L.topConcentrations(conc, 3);
      expect(t.map((x) => `${x.feature}:${x.bin}`)).toEqual(['score:[0.4, 0.5)', 'class:car']);
    });
  });

  describe('cohort views (DOM)', () => {
    it('result table renders deep links for frame rows', () => {
      const el = V.resultTable({ columns: ['model_id', 'seq_id', 'frame_index', 'det_id', 'score'], rows: [['a', 's1', 3, 2, 0.91], ['a', 's1', 4, 1, null]], truncated: true }, { scoreThr: 0.3 });
      const links = el.querySelectorAll('a');
      expect(links.length).toBe(2);
      expect(links[0].getAttribute('href')).toBe('#/investigation?run=a&seq=s1&frame=3&det=2&score=0.3');
      expect(el.textContent).toContain('truncated');
      expect(el.querySelectorAll('td.null').length).toBe(1);
      const plain = V.resultTable({ columns: ['class', 'n'], rows: [['car', 3]] });
      expect(plain.querySelectorAll('a').length).toBe(0);
    });
    it('metrics and forensics views render', () => {
      const m = V.metricsView(evalRes);
      expect(m.textContent).toContain('18 GT boxes');
      expect(m.textContent).toContain('McNemar');
      const f = V.forensicsView({
        model_id: 'a', total_fp: 3, match_config: { match_config_id: 'cfg' }, categories: { duplicate: 2, persistent: 1 },
        hypotheses: { duplicate: 2 }, concentrations: { fp_rate: 0.3, min_support: 1, features: [{ feature: 'class', available: true, bins: [{ bin: 'car', n: 4, fp: 3, fp_rate: 0.75, fp_rate_ci95: [0.3, 0.95], fp_share: 1, lift: 2.5 }] }] },
        cases: [{ kind: 'highest_confidence', seq_id: 's1', frame_index: 2, det_id: 4, why: 'score 0.9', link: '#/investigation?run=a&seq=s1&frame=2&det=4' }],
        regression: null,
      });
      expect(f.querySelector('a[href="#/investigation?run=a&seq=s1&frame=2&det=4"]')).toBeTruthy();
      expect(f.textContent).toContain('Highest confidence');
      const sch = V.schemaBrowser({ tables: [{ name: 'object_state', kind: 'table', rows: 3, grain: 'g', description: 'd', columns: [{ name: 'distance_m', type: 'REAL', unit: 'm', description: '' }] }] }, () => {});
      expect(sch.textContent).toContain('distance_m');
    });
    it('the tab module exports mount', () => {
      expect(typeof tab.mount).toBe('function');
    });
  });
}
