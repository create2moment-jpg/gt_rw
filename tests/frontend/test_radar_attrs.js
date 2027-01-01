// @ts-check
/** Radar attributes tab (js/tabs/ext/radar_attrs*.js): pure logic, the API client and the mounted tab with a stubbed backend. */
import { describe, it, expect } from './runner.js';

/** A small summary as the backend sends it. */
export function doc() {
  const grp = (id, n) => ({ id, label: id.replace(':', ' '), n_boxes: n, n_points: n * 5, n_rows: n, n_sequences: 6 });
  const rk = (attr, sep, kind, model, ci) => ({ attr, sep, auroc: 1 - sep, ks: sep, ci, direction: 'B higher', stable: true, integer: false, n_a: 10, n_b: 20, best_bin: '0-20', best_bin_sep: sep, kind, model_input: model });
  return {
    version: 1, run: 'r', sensor: 'radar', mode: 'gt', label: 'hypothesis',
    params: { a: 'FP:pedestrian', b: 'TP:pedestrian', where: '', dist_thr: 2, score_thr: 0.3, unit: 'boxes', selection: [] },
    sequences: ['s1', 's2'], errors: [{ seq: 's3', error: 'RuntimeError: boom' }],
    notes: ['no capture-only radar debug fields in this run', 'radar debug disabled by common_transforms: lidar only'],
    snr_field: 'signal_to_noise_ratio',
    groups: [grp('FP:pedestrian', 10), grp('TP:pedestrian', 20)],
    separability: {
      ci: { available: true, sequences: 6, reason: null, skipped_cells: 0 },
      ranking: [rk('signal_to_noise_ratio', 0.98, 'debug', false, [0.01, 0.05]), rk('x<b>', 0.7, 'debug', false, [0.2, 0.3]), rk('rcs', 0.6, 'raw', true, null)],
      rows: [{ attr: 'signal_to_noise_ratio', bin: 'all', auroc: 0.02, sep: 0.98, ks: 0.9, ci: [0.01, 0.05], direction: 'B higher', n_a: 10, n_b: 20 }],
    },
    dataset_candidates: ['signal_to_noise_ratio'],
    dist: { boxes: { signal_to_noise_ratio: { integer: false, edges: [0, 5, 10], values: null,
      groups: { 'FP:pedestrian': { n: 10, hist: [8, 2], cdf: [0, 0.8, 1] }, 'TP:pedestrian': { n: 20, hist: [1, 19], cdf: [0, 0.05, 1] } } },
    flag: { integer: true, edges: null, values: [0, 1], groups: { 'FP:pedestrian': { n: 4, hist: [3, 1], cdf: [0.75, 1] } } } }, points: {} },
    presets: [{ id: 'vegetation_like', label: 'Vegetation-like', target: 'FP:pedestrian', control: 'TP:pedestrian', where: 'n_pts:3:', hypothesis: 'h', notes: ['n'], applicable: true,
      hits: { 'FP:pedestrian': { n: 10, hit: 9, rate: 0.9 }, 'TP:pedestrian': { n: 20, hit: 1, rate: 0.05 } },
      headline: { target: { group: 'FP:pedestrian', n: 10, hit: 9, rate: 0.9 }, control: { group: 'TP:pedestrian', n: 20, hit: 1, rate: 0.05 } } }],
    scatter: { box_cols: ['seq', 'frame', 'track', 'id', 'range_m', 'signal_to_noise_ratio'], point_cols: [] },
  };
}

/** @param {any} body @param {number} [status] */
export function jsonRes(body, status = 200) {
  return { ok: status < 400, status, statusText: 'x', headers: { get: () => 'application/json' }, text: async () => JSON.stringify(body) };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/radar_attrs_logic.js');
  const A = await import(base + 'js/tabs/ext/radar_attrs_api.js');
  const tab = await import(base + 'js/tabs/ext/radar_attrs.js');
  const R = await import(base + 'js/tabs/registry.js');

  describe('radar attributes registration', () => {
    it('the tab is registered after the Sensor Player and mounts a function', () => {
      expect(R.TAB_IDS.includes('radar_attrs')).toBe(true);
      expect(typeof tab.mount).toBe('function');
      expect(R.tabDef('radar_attrs').section).toBe('data');
      const data = R.navSections().find((/** @type {any} */ g) => g.section.id === 'data').tabs.map((/** @type {any} */ t) => t.id);
      expect(data.indexOf('radar_attrs') > data.indexOf('player')).toBe(true);
    });
  });

  describe('radar attributes logic', () => {
    it('ranks best first and marks debug fields and model inputs', () => {
      const rows = L.rankingRows(doc());
      expect(rows.map((/** @type {any} */ r) => r.rank)).toEqual([1, 2, 3]);
      expect(rows[2].model_input).toBe(true);
      expect(rows[0].ci).toBe('0.01 .. 0.05');
      expect(rows[2].ci).toBe('n/a');
      expect(L.rankingRows(doc(), { debugOnly: true }).length).toBe(2);
      expect(L.rankingRows(doc(), { search: 'snr' }).length).toBe(0);
      expect(L.rankingRows(doc(), { search: 'SIGNAL' }).length).toBe(1);
    });
    it('only a stable debug field is a dataset candidate', () => {
      const rows = L.rankingRows(doc());
      expect(rows.map((/** @type {any} */ r) => r.candidate)).toEqual([true, true, false]);
      expect(L.candidateLines(doc())[0]).toContain('signal_to_noise_ratio: separation 0.98');
    });
    it('chart specs: CDF over the edges, histogram as shares, integer flags one bin per value', () => {
      const cdf = L.distSpec(doc(), 'boxes', 'signal_to_noise_ratio', 'cdf');
      expect(cdf.labels).toEqual(['0', '5', '10']);
      expect(cdf.series[0].values).toEqual([0, 0.8, 1]);
      const hist = L.distSpec(doc(), 'boxes', 'signal_to_noise_ratio', 'hist');
      expect(hist.labels).toEqual(['0', '5']);
      expect(hist.series[1].values).toEqual([0.05, 0.95]);
      const flag = L.distSpec(doc(), 'boxes', 'flag', 'hist');
      expect(flag.integer).toBe(true);
      expect(flag.labels).toEqual(['0', '1']);
      expect(L.distSpec(doc(), 'points', 'nope', 'cdf')).toBeNull();
      expect(L.distAttrs(doc(), 'boxes')).toEqual(['signal_to_noise_ratio', 'flag']);
    });
    it('presets show the control hit rate next to the target', () => {
      const p = L.presetRows(doc())[0];
      expect(p.verdict).toBe('catches 90 % of FP:pedestrian (9 / 10), and 5 % of TP:pedestrian (1 / 20)');
      expect(L.presetVerdict(null)).toBe('no target group in this run');
    });
    it('notes flag the common_transforms switch-off and skipped sequences as warnings', () => {
      const notes = L.noteItems(doc(), { notes: ['radar debug disabled by common_transforms: lidar only'] });
      expect(notes.filter((/** @type {any} */ n) => n.kind === 'warn').length).toBe(3);
      expect(notes.length).toBe(3);                                        // the repeated note is shown once
      expect(L.lacksDebug({ has_debug: false })).toBe(true);
    });
    it('scatter data keeps the sequence and frame of every point and skips non-finite values', () => {
      const res = { x: 'range_m', y: 'snr', seqs: ['s1', 's2'], groups: { A: [[1, 2, 0, 5, 7], [NaN, 1, 0, 6, 8]], B: [[3, 4, 1, 9, 2]] } };
      const sc = L.scatterData(res, 4);
      expect(sc.data.n).toBe(2);
      expect(sc.meta[1]).toEqual({ seq: 's2', frame: 9, id: 2, group: 'B' });
      expect(sc.data.points[1][3]).toBe(1);
      expect(sc.data.counts.reduce((/** @type {number} */ a, /** @type {number} */ b) => a + b, 0)).toBe(2);
      expect(L.scatterData({ groups: {} }).data).toBeNull();
    });
    it('track series and the player hand-over', () => {
      const tr = { frames: [3, 4], features: { n_pts: [2, null] }, fields: { rcs: [1, 2] }, groups: ['FP:pedestrian'] };
      expect(L.trackNames(tr)).toEqual(['n_pts', 'rcs']);
      expect(L.trackSpec(tr, 'n_pts').series[0].values).toEqual([2, null]);
      expect(L.trackSpec(tr, 'rcs').xLabels).toEqual(['3', '4']);
      expect(L.trackSpec(tr, 'zz')).toBeNull();
      expect(L.playerPatch('s1', 12.7)).toEqual({ seq: 's1', frame: 12 });
    });
    it('summary key changes with the question only', () => {
      expect(L.summaryKey('r', { a: 'x' })).toBe(L.summaryKey('r', { a: 'x', view: 'scatter' }));
      expect(L.summaryKey('r', { a: 'x' }) === L.summaryKey('r', { a: 'y' })).toBe(false);
      expect(L.summaryBody({ where: '  n_pts:3:  ' }).where).toBe('n_pts:3:');
    });
    it('the scatter request repeats the summary question exactly (M1): unresolved a / b, trimmed where, the selection as JSON', () => {
      const ts = { sensor: 'radar', a: '', b: '', where: '  n_pts:3:  ', selection: [{ seq: 's1', start_index: 0, end_index: 9, track_id: 4 }], distThr: '', scoreThr: '' };
      const body = L.summaryBody(ts);
      const q = L.pointsQuery(ts, { x: 'range_m', y: 'rcs', unit: 'boxes' });
      expect(q.a).toBe(body.a);
      expect(q.b).toBe(body.b);
      expect(q.where).toBe('n_pts:3:');
      expect(JSON.parse(q.selection)).toEqual(body.selection);
      expect(q.x).toBe('range_m');
      expect(L.pointsQuery({ ...ts, selection: [] }, {}).selection).toBe('');
    });
    it('parses the selection text and reports lines it does not understand', () => {
      const p = L.parseSelection('s1:0-39:10, s2:5-6:3\nnonsense\ns3:9-2:1');
      expect(p.items).toEqual([{ seq: 's1', start_index: 0, end_index: 39, track_id: 10 }, { seq: 's2', start_index: 5, end_index: 6, track_id: 3 }]);
      expect(p.bad).toEqual(['nonsense', 's3:9-2:1']);
    });
    it('the markdown export escapes nothing it does not own and names the hypothesis label', () => {
      const md = L.rankingMarkdown(doc());
      expect(md).toContain('hypothesis (provisional thresholds, not a classifier)');
      expect(md).toContain('| 1 | signal_to_noise_ratio | debug | 0.98 |');
    });
  });

  describe('radar attributes api', () => {
    it('builds the query string without empty values', () => {
      expect(A.qs({ a: 'x y', b: '', c: null, d: 0 })).toBe('?a=x+y&d=0');
    });
    it('POSTs the summary with a JSON body and turns an error envelope into an ApiError', async () => {
      /** @type {any[]} */ const calls = [];
      const ok = new A.RadarAttrsApi('http://h/', async (/** @type {string} */ u, /** @type {any} */ o) => { calls.push([u, o]); return jsonRes({ run: 'r' }); });
      const r = await ok.summary('r 1', { a: 'x' });
      expect(r.run).toBe('r');
      expect(calls[0][0]).toBe('http://h/api/x/radar_attrs/runs/r%201/summary');
      expect(calls[0][1].method).toBe('POST');
      expect(calls[0][1].body).toBe('{"a":"x"}');
      const bad = new A.RadarAttrsApi('', async () => jsonRes({ error: { code: 'bad_request', message: 'no radar sensor' } }, 400));
      let err = null;
      try { await bad.catalogue('r'); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).message).toBe('no radar sensor');
      expect(/** @type {any} */ (err).code).toBe('bad_request');
    });
  });

  describe('radar attributes tab', () => {
    it('mounts with a stubbed backend, shows the ranking and the warnings as text, and unmounts cleanly', async () => {
      const state = { run: 'r', frame: 0, seq: null };
      const data = doc();
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u) => {
        if (u.includes('/catalogue')) return jsonRes({ run: 'r', sensors: [{ id: 'radar' }], has_debug: true, notes: [] });
        if (u.includes('/summary')) return jsonRes(data);
        return jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      });
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: (/** @type {string} */ _id) => ctx._ts || (ctx._ts = {}), navigate() {},
        store: { getState: () => state, subscribe: () => () => {} } };
      try {
        const inst = tab.mount(root, ctx);
        for (let k = 0; k < 50 && !root.querySelector('.dt-row, .dt-body'); k++) await new Promise((r) => setTimeout(r, 40));
        const text = root.textContent || '';
        expect(text).toContain('Ranking by separability');
        expect(text).toContain('radar debug disabled by common_transforms');
        expect(text).toContain('sequence s3 skipped: RuntimeError: boom');
        expect(text).toContain('x<b>');                                   // an attribute name is text, never markup
        expect(root.querySelector('script')).toBeNull();
        inst.unmount();
        expect(root.childNodes.length).toBe(0);
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    });
  });
}
