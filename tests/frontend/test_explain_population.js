// @ts-check
/** W20 FP population search + W21 trace diff: pure logic (explain_population.js) and the API client URLs. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/explain_population.js');
  const { ExplainApi } = await import(base + 'js/tabs/ext/explain_api.js');

  const similar = {
    threshold: 0.3,
    similar: [
      { key: 'seq_0001/3/7', seq_id: 'seq_0001', index: 3, det_id: 7, distance: 0.05, shared_factors: ['radar_driven'], top_factor: 'radar_driven', kind: 'measured', dominant_sensor: 'radar', slot_group: 'radar', same_frame: false, planted_cause: 'radar_ghost' },
      { key: 'seq_0002/1/2', seq_id: 'seq_0002', index: 1, det_id: 2, distance: 0.6, shared_factors: [], top_factor: 'background', kind: 'hypothesis', dominant_sensor: null, slot_group: 'learned', same_frame: true },
    ],
  };

  describe('population.similar', () => {
    it('builds rows with bars, labels and store patches', () => {
      const rows = P.similarRows(similar);
      expect(rows.length).toBe(2);
      expect(rows[0].label).toBe('seq_0001/3 · det 7');
      expect(rows[0].pct).toBe(95);
      expect(rows[1].pct).toBe(40);
      expect(rows[1].sensor).toBe('—');
      expect(rows[0].patch).toEqual({ seq: 'seq_0001', frame: 3, selectedDet: 7, selectedQuery: null, selectedTrack: null, selectedGt: null });
      expect(rows[0].planted).toBe('radar_ghost');
      expect(P.similarRows(null)).toEqual([]);
    });
  });

  describe('population.cohort', () => {
    it('selects the frames of the FPs and exactly those predictions', () => {
      const c = P.cohortFromFps([{ seq_id: 's2', index: 1, det_id: 4 }, { seq_id: 's1', index: 5, det_id: 2 }, { seq_id: 's1', index: 5, det_id: 3 }, { seq_id: 's1', index: 5, det_id: 2 }], "run 'a'", 'T');
      expect(c.where).toBe("(seq_id || '/' || frame_index) IN ('s1/5', 's2/1')");
      expect(c.fp_where).toBe("model_id = 'run ''a''' AND (seq_id || '/' || frame_index || '/' || det_id) IN ('s1/5/2', 's1/5/3', 's2/1/4')");
      expect(c.fp_mode).toBe('predicate');
      expect(c.models).toEqual(["run 'a'"]);
      expect(c.n).toBe(3);
      expect(c.truncated).toBe(false);
    });
    it('truncates to the predicate budget', () => {
      const many = Array.from({ length: 400 }, (_, i) => ({ seq_id: 'seq_0001', index: i, det_id: i }));
      const c = P.cohortFromFps(many, 'r', 'big');
      expect(c.truncated).toBe(true);
      expect(c.n).toBeLessThan(400);
      expect(c.fp_where.length).toBeLessThan(P.MAX_PREDICATE + 1);
      expect(c.where.length).toBeLessThan(P.MAX_PREDICATE + 1);
      expect(P.cohortFromFps([], 'r', 'none').where).toBe('0');
    });
    it('finds the dataset of a run and makes valid cohort ids', () => {
      const ds = [{ dataset_version: 'a', models: ['x'] }, { dataset_version: 'b', error: 'bad' }, { dataset_version: 'c', models: ['r', 'y'] }];
      expect(P.datasetForRun(ds, 'r')).toBe('c');
      expect(P.datasetForRun(ds, 'zz')).toBe(null);
      const id = P.cohortIdFor('fp', 'similar_seq_0001_3_7/../x');
      expect(/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(id)).toBe(true);
      expect(P.cohortIdFor('fp', 'x'.repeat(200)).length).toBe(64);
    });
  });

  describe('population.clusters', () => {
    it('formats cluster rows with context, examples, members and purity', () => {
      const res = {
        clusters: [{ id: 'c1', rank: 1, label: 'radar_driven · radar-dominant', n: 10, share: 0.25, measured_share: 1, top_factor: 'radar_driven',
          classes: [{ class: 'car', n: 7 }, { class: 'truck', n: 3 }], slot_group: [{ group: 'radar', n: 10 }], distance_m: { median: 41.2 },
          ego: { speed_median_m_s: 10.04, turning_share: 0.2 }, planted: { radar_ghost: 9 },
          examples: [{ why: 'highest score', seq_id: 's', index: 2, det_id: 5 }], members: ['s/2/5', 's/3/1'] }],
        planted: { by_cause: [{ cause: 'radar_ghost', cluster: 'c1', purity: 1 }] },
      };
      const [r] = P.clusterRows(res);
      expect(r.pct).toBe(25);
      expect(r.context).toBe('class car 7, truck 3 · median 41 m · slots radar 10 · ego 10.0 m/s · turning 20%');
      expect(r.examples[0].patch.selectedDet).toBe(5);
      expect(r.members).toEqual([{ seq_id: 's', index: 2, det_id: 5 }, { seq_id: 's', index: 3, det_id: 1 }]);
      expect(r.planted).toBe('radar_ghost 9');
      expect(r.purity).toBe(1);
      expect(P.clusterRows({})).toEqual([]);
    });
  });

  describe('population.diff', () => {
    const d = {
      ranked: [{ id: 'outcome', title: 'Outcome', magnitude: 1, summary: 'Outcome: status FP → TP' }, { id: 'saw', title: 'What it saw', magnitude: 0.2, summary: 'What it saw: …' }],
      links: [{ id: 'outcome', title: 'Outcome' }, { id: 'saw', title: 'What it saw' }, { id: 'memory', title: 'Memory consequence' }],
      what_changed: [{ link_title: 'Outcome', label: 'status', a: 'FP', b: 'TP', delta: null, magnitude: 1 }, { link_title: 'Output stage', label: 'logit margin', a: 0.12, b: -1.5, delta: -1.62, magnitude: 0.81 }],
    };
    it('ranks links and lists the changes', () => {
      const R = P.diffRows(d);
      expect(R.ranked.map((x) => x.pct)).toEqual([100, 20]);
      expect(R.unchanged).toEqual(['Memory consequence']);
      expect(R.changes[1]).toEqual({ link: 'Output stage', label: 'logit margin', a: '0.120', b: '-1.50', delta: '-1.62', magnitude: 0.81, pct: 81 });
      expect(R.changes[0].delta).toBe('');
      expect(P.diffRows(null)).toEqual({ ranked: [], changes: [], unchanged: [] });
    });
    it('formats values', () => {
      expect(P.fmtVal(true)).toBe('yes');
      expect(P.fmtVal(null)).toBe('—');
      expect(P.fmtVal(123.4)).toBe('123');
      expect(P.fmtVal([1.234, 2])).toBe('[1.2, 2.0]');
    });
    it('builds the diff query with the Compare hand-off', () => {
      expect(P.diffQuery({ det: 4, slot: null }, 'B', 7, { score_thr: 0.3 })).toEqual({ run_b: 'B', score_thr: 0.3, det: 4, b_det: 7 });
      expect(P.diffQuery({ det: null, slot: 12 }, 'B', null, {})).toEqual({ run_b: 'B', slot: 12 });
    });
    it('calls the new explain routes', async () => {
      /** @type {string[]} */
      const urls = [];
      const fake = async (/** @type {string} */ u) => { urls.push(u); return { ok: true, status: 200, statusText: 'OK', text: async () => '{}' }; };
      const api = new ExplainApi('', /** @type {any} */ (fake));
      await api.similar('r', 's', 2, { det: 3, n: 12 });
      await api.diff('r', 's', 2, { run_b: 'b c', det: 3 });
      await api.clusters('r', { thr: 0.3 });
      await api.signatures('r', {});
      expect(urls).toEqual(['/api/x/explain/runs/r/frames/s/2/similar?det=3&n=12', '/api/x/explain/runs/r/frames/s/2/diff?run_b=b+c&det=3',
        '/api/x/explain/runs/r/fp-clusters?thr=0.3', '/api/x/explain/runs/r/signatures']);
    });
  });
}
