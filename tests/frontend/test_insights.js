// @ts-check
/** Insights & AI tab: pure logic (study/finding/prompt filtering, placeholder filling, health badge) and the API client. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/insights_logic.js');
  const api = await import(base + 'js/tabs/ext/insights_api.js');

  const studies = [
    { id: 'tt.end_reasons', title: 'How tracks end', category: 'temporal', description: 'evictions F-32', requires: ['temporal'], template: null },
    { id: 'bd.recall.by_range', title: 'Recall by range', category: 'breakdowns', description: 'recall', requires: ['gt'], template: 'breakdown:recall' },
    { id: 'du.rate', title: 'Duplicate rate', category: 'duplicates', description: 'pairs', requires: [], template: null },
  ];

  describe('insights.filterStudies', () => {
    it('filters by category, requirement, kind and text', () => {
      expect(L.filterStudies(studies, { category: 'temporal' }).map((s) => s.id)).toEqual(['tt.end_reasons']);
      expect(L.filterStudies(studies, { requirement: 'gt' }).map((s) => s.id)).toEqual(['bd.recall.by_range']);
      expect(L.filterStudies(studies, { requirement: 'none' }).map((s) => s.id)).toEqual(['du.rate']);
      expect(L.filterStudies(studies, { kind: 'template' }).length).toBe(1);
      expect(L.filterStudies(studies, { text: 'F-32 evictions' }).map((s) => s.id)).toEqual(['tt.end_reasons']);
    });
    it('hides non-applicable studies on request', () => {
      const app = { 'tt.end_reasons': { applicable: false, reason: 'no memory' } };
      expect(L.filterStudies(studies, { onlyApplicable: true, applicability: app }).length).toBe(2);
      expect(L.filterStudies(studies, { onlyApplicable: false, applicability: app }).length).toBe(3);
    });
  });

  describe('insights.findings', () => {
    const fs = [
      { study_id: 'a', title: 'x', severity: 'info', level: 'observation', category: 'errors', score: 0 },
      { study_id: 'b', title: 'y', severity: 'high', level: 'correlation', category: 'temporal', score: 0.2 },
      { study_id: 'c', title: 'z', severity: 'high', level: 'hypothesis', category: 'temporal', score: 0.9 },
      { study_id: 'd', title: 'w', severity: 'medium', level: 'observation', category: 'errors', score: 1 },
    ];
    it('ranks by severity then score', () => {
      expect(L.rankFindings(fs).map((f) => f.study_id)).toEqual(['c', 'b', 'd', 'a']);
      expect(L.severityRank('high')).toBe(0);
      expect(L.severityRank('bogus')).toBe(4);
    });
    it('filters by severity set, category and text', () => {
      expect(L.filterFindings(fs, { severities: new Set(['high']) }).length).toBe(2);
      expect(L.filterFindings(fs, { category: 'errors', hideInfo: true }).map((f) => f.study_id)).toEqual(['d']);
      expect(L.filterFindings(fs, { text: 'z' }).map((f) => f.study_id)).toEqual(['c']);
      expect(L.severityCounts(fs)).toEqual({ high: 2, medium: 1, low: 0, info: 1 });
    });
  });

  describe('insights.placeholders', () => {
    it('extracts and fills placeholders, reporting missing ones', () => {
      expect(L.extractPlaceholders('a {run} b {det_id} {run}')).toEqual(['det_id', 'run']);
      const r = L.fillTemplate('run {run} det {det_id} slot {slot}', { run: 'r1', det_id: 0, slot: null });
      expect(r.text).toBe('run r1 det 0 slot {slot}');
      expect(r.missing).toEqual(['slot']);
    });
    it('derives values from state, frame and profile', () => {
      const s = { run: 'r1', runB: null, seq: 'seq_0001', frame: 7, selectedDet: 3, selectedQuery: null, selectedTrack: 12, selectedGt: null, layer: 2, filters: { scoreThr: 0.3, distThr: 2 } };
      const frame = { detections: [{ id: 3, query: 900, cls: 1 }], gt: [] };
      const profile = { config_name: 'cfg', slot_groups: [{ kind: 'learned', start: 0, count: 896 }, { kind: 'memory', start: 896, count: 256 }] };
      const v = L.placeholderValues(s, { frame, profile, classes: ['car', 'truck'] });
      expect(v.slot).toBe(900);
      expect(v.slot_kind).toBe('memory');
      expect(v.cls).toBe('truck');
      expect(v.config_name).toBe('cfg');
      expect(v.track_id).toBe(12);
      expect(v.gt_id).toBeNull();
      expect(L.selectionFromState(s)).toEqual({ seq: 'seq_0001', frame: 7, det: 3, trk: 12, layer: 2 });
      expect(L.selectionFromState({ ...s, seq: null })).toBeNull();
    });
  });

  describe('insights.prompts and health', () => {
    const lib = { categories: [{ category: 'tracking', prompts: [{ id: 'tracking.a', title: 'Evictions', template: 'F-32 {run}', refs: ['F-32'] }] }, { category: 'sensors', prompts: [{ id: 'sensors.b', title: 'NaN', template: 'x', refs: [] }] }] };
    it('filters prompts by category and text', () => {
      expect(L.filterPrompts(lib, { category: 'sensors' }).map((p) => p.id)).toEqual(['sensors.b']);
      expect(L.filterPrompts(lib, { text: 'f-32' }).map((p) => p.id)).toEqual(['tracking.a']);
    });
    it('maps health to a badge', () => {
      expect(L.healthStatus(null).kind).toBe('neutral');
      expect(L.healthStatus({ ok: true, models: ['m'] }).kind).toBe('tp');
      expect(L.healthStatus({ ok: false, kind: 'ai_unavailable', error: 'down' }).text).toBe('AI: offline');
      expect(L.healthStatus({ ok: false, kind: 'refused' }).kind).toBe('fp');
      expect(L.isDeepLink('#/detections?run=a&frame=1')).toBe(true);
      expect(L.isDeepLink('https://example.com')).toBe(false);
    });
  });

  describe('insights_api', () => {
    it('raises ApiError with the backend envelope', async () => {
      const fake = async () => /** @type {any} */ ({ ok: false, status: 503, statusText: 'x', text: async () => JSON.stringify({ error: { status: 503, code: 'ai_unavailable', message: 'down', details: null } }) });
      const c = new api.InsightsApi('', /** @type {any} */ (fake));
      /** @type {any} */ let err = null;
      try { await c.health(); } catch (e) { err = e; }
      expect(err && err.status).toBe(503);
      expect(err && err.code).toBe('ai_unavailable');
      expect(err && err.message).toBe('down');
    });
    it('builds query strings and posts JSON', async () => {
      /** @type {any[]} */ const calls = [];
      const fake = async (/** @type {string} */ u, /** @type {any} */ o) => { calls.push([u, o]); return /** @type {any} */ ({ ok: true, status: 200, text: async () => '{"ok":1}' }); };
      const c = new api.InsightsApi('http://h:1/', /** @type {any} */ (fake));
      await c.results('r 1', 'r2', { score_thr: 0.3 });
      await c.run({ run: 'r' });
      expect(calls[0][0]).toBe('http://h:1/api/x/insights/results/r%201?run_b=r2&score_thr=0.3');
      expect(calls[1][1].method).toBe('POST');
      expect(JSON.parse(calls[1][1].body)).toEqual({ run: 'r' });
    });
    it('requests the label review without a row limit', async () => {
      /** @type {any[]} */ const calls = [];
      const fake = async (/** @type {string} */ u, /** @type {any} */ o) => { calls.push([u, o]); return /** @type {any} */ ({ ok: true, status: 200, text: async () => '{"rows":[]}' }); };
      const c = new api.InsightsApi('', /** @type {any} */ (fake));
      await c.labels('r 1', { min_score: 2 });
      expect(calls[0][0]).toBe('/api/x/insights/labels/r%201?limit=0&min_score=2');
      expect(calls[0][1].method).toBe('GET');
    });
  });

  describe('insights.labels', () => {
    const rr = (/** @type {number} */ score, /** @type {string[]} */ codes, /** @type {any} */ extra = {}) => ({
      score, seq: 'seq_0001', index: 3, gt_id: 7, track_id: 12, cls: 0, cls_name: 'car', range_m: 21.5,
      reasons: codes.map((c) => ({ code: c, detail: 'd', weight: 1 })), link: '#/investigation?run=r&seq=seq_0001&frame=3&gt=7', ...extra,
    });
    const rows = [rr(5, ['duplicate_gt', 'size_outlier']), rr(3, ['no_sensor_evidence']), rr(2, ['class_flip']), rr(1, ['size_outlier'])];

    it('filters by any chosen reason and the minimum score, keeping the order', () => {
      expect(L.filterLabelRows(rows, {}).length).toBe(4);
      expect(L.filterLabelRows(rows, { reasons: ['size_outlier'] }).map((r) => r.score)).toEqual([5, 1]);
      expect(L.filterLabelRows(rows, { reasons: new Set(['class_flip', 'no_sensor_evidence']) }).map((r) => r.score)).toEqual([3, 2]);
      expect(L.filterLabelRows(rows, { minScore: 3 }).map((r) => r.score)).toEqual([5, 3]);
      expect(L.filterLabelRows(rows, { reasons: ['size_outlier'], minScore: 2 }).map((r) => r.score)).toEqual([5]);
      expect(L.filterLabelRows(rows, { minScore: null }).length).toBe(4);
      expect(L.filterLabelRows(null, {})).toEqual([]);
    });

    it('guards text cells that start like a spreadsheet formula, not numbers', () => {
      for (const t of ['=1+1', '+1', '-1+2', '@SUM(A1)', '\tx', '\rx']) expect(L.csvField(t).includes(`'${t}`)).toBe(true);
      expect(L.csvField('=HYPERLINK("http://x","y")')).toBe('"\'=HYPERLINK(""http://x"",""y"")"');
      expect(L.csvField('car')).toBe('car');
      expect(L.csvField(-1)).toBe('-1');
      expect(L.csvField(null)).toBe('');
      const csv = L.labelsCsv([{ score: 3, seq: 's', index: 0, gt_id: 1, track_id: -1, cls_name: '=cmd', range_m: 1.5, reasons: [{ code: 'duplicate_gt' }] }]);
      expect(csv.split('\r\n')[1]).toBe("3,s,0,1,-1,'=cmd,1.5,duplicate_gt");
    });

    it('writes the CSV of the backend export, quoting commas, quotes and line breaks', () => {
      const csv = L.labelsCsv([rr(5, ['duplicate_gt', 'size_outlier']), rr(2, ['class_flip'], { cls_name: 'class 3, "big"\nrig', range_m: 9 })]);
      const lines = csv.split('\r\n');
      expect(lines[0]).toBe('score,seq,index,gt_id,track_id,cls,range_m,reasons');
      expect(lines[1]).toBe('5,seq_0001,3,7,12,car,21.5,duplicate_gt;size_outlier');
      expect(lines[2]).toBe('2,seq_0001,3,7,12,"class 3, ""big""\nrig",9,class_flip');
      expect(lines[3]).toBe('');
      expect(L.labelsCsv([])).toBe('score,seq,index,gt_id,track_id,cls,range_m,reasons\r\n');
    });

    it('builds the reason chips and the summary line', () => {
      expect(L.reasonChips({ duplicate_gt: 4, size_outlier: 45 })).toEqual([{ value: 'duplicate_gt', label: 'duplicate_gt (4)' }, { value: 'size_outlier', label: 'size_outlier (45)' }]);
      expect(L.reasonChips(null)).toEqual([]);
      expect(L.labelSummary({ n_flagged: 53, n_gt: 349, frames_affected: 16 })).toBe('53 of 349 GT boxes (15.2%) in 16 frames fail a label check');
      expect(L.labelSummary({ n_flagged: 0, n_gt: 0, frames_affected: 0 })).toBe('0 of 0 GT boxes in 0 frames fail a label check');
      expect(L.labelSummary(null)).toBe('');
    });
  });
}
