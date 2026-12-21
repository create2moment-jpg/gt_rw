// @ts-check
/** Ref points tab (js/tabs/ext/refpoints*.js): pure logic, the API client, the canvas size and the mounted tab with a stubbed backend. */
import { describe, it, expect } from './runner.js';

const GRID = { x: [-96, 192], y: [-48, 48], z: [-5, 5], bin_m: 1, nx: 288, ny: 96,
  hists: { x: { lo: -96, hi: 192, n: 288, w: 1 }, y: { lo: -48, hi: 48, n: 96, w: 1 }, range: { lo: 0, hi: 198, n: 198, w: 1 }, az: { lo: -180, hi: 180, n: 180, w: 2 }, z: { lo: -5, hi: 5, n: 40, w: 0.25 } } };

/** @param {number} n @param {Record<number, number>} at */
function hist(n, at) {
  const counts = new Array(n).fill(0);
  for (const [k, v] of Object.entries(at)) counts[Number(k)] = v;
  return { counts, under: 0, over: 0 };
}
/** @param {number} p50 @param {number} n */
function stat(p50, n = 10) {
  const s = (/** @type {number} */ v) => ({ mean: v, std: 1, p5: v - 5, p50: v, p95: v + 5 });
  return n ? { x: s(p50), y: s(0), range: s(p50), z: s(0.5) } : { x: null, y: null, range: null, z: null };
}
/** @param {number} n @param {number} p50 @param {boolean} [bev] */
function group(n, p50, bev = true) {
  return { n, outside: 0, stats: stat(p50, n), fov: { fc1: { n, share: n ? 1 : null }, 'radar-only': { n: 0, share: n ? 0 : null } },
    hist: { x: hist(288, { 120: n }), y: hist(96, { 50: n }), range: hist(198, { 20: n }), az: hist(180, { 90: n }), z: hist(40, { 22: n }) },
    ...(bev ? { bev: { i: [120 * 96 + 50, 121 * 96 + 50], c: [n - 2, 2] } } : {}) };
}
export function doc(seq = null) {
  const ids = [['all', 'All queries'], ['learned', 'Learned queries'], ['tracked', 'Tracked queries'], ['radar', 'Radar queries']];
  const detail = Object.fromEntries(ids.map(([id], k) => [id, group(10 * (k + 1), 20 + k)]));
  const brief = (/** @type {number} */ p50) => ({ n: 100, stats: stat(p50), fov: { fc1: 0.9, 'radar-only': 0.1 } });
  return { run: 'r1', scope: seq, label: 'x', no_tensors: false, notes: ['1 frame(s) have no q.track_id'],
    params: { score_min: null, include_parked: false, bin_m: 1, stride: 1 }, grid: GRID, sectors: { fc1: [-55.8, 55.8], 'radar-only': [55.8, -55.8] },
    groups: ids.map(([id, label]) => ({ id, label, hint: '' })), frames: { total: 10, used: 10, with_ref: 10, no_ref: 0 },
    run_overview: { frames: 10, groups: { all: brief(20), learned: brief(20), tracked: brief(20), radar: brief(20) } },
    overview: ['s1', 's2', 's3', 's4', 's5'].map((s, i) => ({ seq: s, frames: 2, groups: { all: brief(i === 4 ? 90 : 20 + i), learned: brief(20), tracked: brief(20), radar: brief(20) } })),
    detail, ...(seq ? { reference: Object.fromEntries(ids.map(([id], k) => [id, group(100, 20 + k, false)])) } : {}) };
}

/** @param {any} body @param {number} [status] */
function jsonRes(body, status = 200) {
  return { ok: status < 400, status, statusText: 'x', headers: { get: () => 'application/json' }, text: async () => JSON.stringify(body) };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/refpoints_logic.js');
  const A = await import(base + 'js/tabs/ext/refpoints_api.js');
  const B = await import(base + 'js/tabs/ext/refpoints_bev.js');
  const tab = await import(base + 'js/tabs/ext/refpoints.js');
  const R = await import(base + 'js/tabs/registry.js');

  describe('ref points registration', () => {
    it('the tab is registered in the model section and mounts a function', () => {
      expect(R.TAB_IDS.includes('refpoints')).toBe(true);
      expect(typeof tab.mount).toBe('function');
      expect(R.tabDef('refpoints').section).toBe('model');
    });
  });

  describe('ref points logic', () => {
    it('the score filter is null for all queries, the header value or the custom value, clamped', () => {
      expect(L.scoreMin('all', 0.3, 0.5)).toBe(null);
      expect(L.scoreMin('run', 0.3, 0.5)).toBe(0.3);
      expect(L.scoreMin('custom', 0.3, 0.55)).toBe(0.55);
      expect(L.scoreMin('custom', 0.3, 7)).toBe(1);
      expect(L.scoreMin('custom', 0.3, NaN)).toBe(null);
    });
    it('request parameters and keys cover run, scope, score and the parked switch', () => {
      const p = L.dataParams({ run: 'r', seq: 's1', scoreMode: 'run', runThr: 0.4, customScore: 0, includeParked: true });
      expect(p).toEqual({ run: 'r', seq: 's1', score_min: 0.4, include_parked: 1 });
      expect(L.dataParams({ run: 'r', seq: null, scoreMode: 'all', runThr: 0.4, customScore: 0, includeParked: false })).toEqual({ run: 'r', seq: '', score_min: '', include_parked: '' });
      const keys = new Set([p, { ...p, seq: '' }, { ...p, score_min: 0.5 }, { ...p, include_parked: '' }, { ...p, run: 'q' }].map(L.dataKey));
      expect(keys.size).toBe(5);
    });
    it('the sequence scope follows the global selection and falls back to the first sequence', () => {
      expect(L.scopeSeq('run', 's2', ['s1', 's2'])).toBe(null);
      expect(L.scopeSeq('seq', 's2', ['s1', 's2'])).toBe('s2');
      expect(L.scopeSeq('seq', 'zz', ['s1', 's2'])).toBe('s1');
      expect(L.scopeSeq('seq', null, [])).toBe(null);
      expect(L.pickGroup('radar', [{ id: 'all' }, { id: 'learned' }])).toBe('all');
      expect(L.pickGroup('learned', [{ id: 'all' }, { id: 'learned' }])).toBe('learned');
    });
    it('sparse counts become cells in metres (x forward, y left)', () => {
      const cells = L.sparseCells({ i: [120 * 96 + 50, 0], c: [7, 1] }, GRID);
      expect(cells).toEqual([{ x: 24, y: 2, c: 7 }, { x: -96, y: -48, c: 1 }]);
      expect(L.sparseCells(null, GRID)).toEqual([]);
      expect(L.maxCount(cells)).toBe(7);
    });
    it('the fitted view contains the cells and the ego car, has a minimum span and stays inside the grid', () => {
      const v = L.fitView([[{ x: 20, y: 2, c: 1 }, { x: 40, y: -6, c: 1 }]], GRID);
      expect(v.x0 <= 0 && v.x1 >= 41 && v.y0 <= -6 && v.y1 >= 3).toBe(true);
      const tiny = L.fitView([[{ x: 0, y: 0, c: 1 }]], GRID);
      expect(tiny.x1 - tiny.x0 >= 30 && tiny.y1 - tiny.y0 >= 30).toBe(true);
      const edge = L.fitView([[{ x: 191, y: 47, c: 1 }]], GRID);
      expect(edge.x1).toBe(192);
      expect(edge.y1).toBe(48);
      expect(L.fitView([[]], GRID)).toEqual(L.fullView(GRID));
    });
    it('the colour position keeps empty cells at zero and a rare cell visible on the log scale', () => {
      expect(L.intensity(0, 100, 'log')).toBe(0);
      expect(L.intensity(100, 100, 'log')).toBe(1);
      expect(L.intensity(1, 1000, 'log')).toBeGreaterThan(0.05);
      expect(L.intensity(1, 1000, 'linear') < 0.01).toBe(true);
      expect(L.intensity(5, 0, 'log')).toBe(0);
    });
    it('a shared scale compares groups by their share of points', () => {
      const a = { cells: [{ x: 0, y: 0, c: 50 }], n: 100 };
      const b = { cells: [{ x: 0, y: 0, c: 5 }], n: 10 };
      expect(L.scaleMaxima([a, b], 'group')).toEqual([50, 5]);
      expect(L.scaleMaxima([a, b], 'shared')).toEqual([0.5, 0.5]);
      expect(L.scaled(a.cells, 100, 'shared')[0].c).toBe(0.5);
      expect(L.scaled(a.cells, 100, 'group')[0].c).toBe(50);
    });
    it('sector edges become one ray per distinct angle, named by the sectors that use it', () => {
      const rays = L.sectorRays({ fc1: [-55.8, 55.8], 'radar-only': [55.8, -55.8] });
      expect(rays.map((r) => r.angle)).toEqual([-55.8, 55.8]);
      expect(rays[0].names.sort()).toEqual(['fc1', 'radar-only']);
    });
    it('the cell tooltip names the cell and its count', () => {
      const cells = [{ x: 24, y: 2, c: 7 }];
      expect(L.cellTip(cells, 24.4, 2.9, 1, 14)).toContain('7 point(s) (50.00 % of the group)');
      expect(L.cellTip(cells, 30, 2, 1, 14)).toContain('no point');
    });
    it('histogram bars merge bins to at most the maximum, keep totals and give shares of all points', () => {
      const spec = GRID.hists.x;
      const h = hist(288, { 10: 30, 11: 10 });
      h.under = 10; h.over = 50;
      const b = L.histBars(h, spec, 72);
      expect(b.factor).toBe(4);
      expect(b.counts.length).toBe(72);
      expect(b.counts[2]).toBe(40);
      expect(b.total).toBe(100);
      expect(b.share[2]).toBe(40);
      expect(b.labels[0]).toBe('-96');
      expect(b.labels[1]).toBe('-92');
      expect(L.histBars(hist(40, {}), GRID.hists.z).labels[1]).toBe('-4.8');
      expect(L.histBars({ counts: [0, 0], under: 0, over: 0 }, { lo: 0, hi: 2, n: 2, w: 1 }).share).toEqual([0, 0]);
    });
    it('the overlay puts a sequence and the run on one axis, and the distance ranks how different they are', () => {
      const spec = { lo: 0, hi: 4, n: 4, w: 1 };
      const o = L.overlayBars({ counts: [10, 0, 0, 0], under: 0, over: 0 }, { counts: [5, 5, 0, 0], under: 0, over: 0 }, spec);
      expect(o.seq).toEqual([100, 0, 0, 0]);
      expect(o.run).toEqual([50, 50, 0, 0]);
      expect(L.shareDistance(o.seq, o.run)).toBeCloseTo(0.5);
      expect(L.shareDistance(o.run, o.run)).toBe(0);
      expect(L.shareDistance([100, 0], [0, 100])).toBe(1);
    });
    it('stats rows list x, y, range and z per group, and export as CSV', () => {
      const d = doc();
      const rows = L.statsRows(d.detail, d.groups.slice(0, 2));
      expect(rows.length).toBe(8);
      expect(rows[0]).toEqual({ id: 'all/range', group: 'All queries', groupId: 'all', metric: 'range (m)', n: 10, mean: 20, std: 1, p5: 15, p50: 20, p95: 25 });
      const csv = L.statsCsv(rows);
      expect(csv.split('\n')[0]).toBe('group,metric,n,mean,std,p5,p50,p95');
      expect(csv).toContain('"All queries","range (m)",10,20,1,15,20,25');
      expect(L.num(null)).toBe('—');
      expect(L.pct(0.1234)).toBe('12.3 %');
    });
    it('FOV rows give the share per sector, empty groups none', () => {
      const d = doc();
      d.detail.radar = group(0, 0);
      const rows = L.fovRows(d.detail, d.groups, ['fc1', 'radar-only']);
      expect(rows[0].shares).toEqual([1, 0]);
      expect(rows[3].shares).toEqual([null, null]);
    });
    it('robust outliers flag a far sequence, not a normal spread, and nothing for few sequences', () => {
      expect(L.robustOutliers([20, 21, 22, 23, 90])).toEqual([false, false, false, false, true]);
      expect(L.robustOutliers([20, 21, 22, 23, 24])).toEqual([false, false, false, false, false]);
      expect(L.robustOutliers([1, 2, 90])).toEqual([false, false, false]);
      expect(L.robustOutliers([5, 5, 5, 5, 9])).toEqual([false, false, false, false, true]);
      expect(L.robustOutliers([5, 5, 5, 5, 5])).toEqual([false, false, false, false, false]);
      expect(L.robustOutliers([20, null, 22, 23, 21, 90])).toEqual([false, false, false, false, false, true]);
    });
    it('the overview puts the run first and flags the outlier sequence', () => {
      const d = doc();
      const rows = L.overviewRows(d.overview, d.run_overview, 'all', 'range');
      expect(rows[0].isRun && rows[0].seq === 'whole run').toBe(true);
      expect(rows.filter((r) => r.outlier).map((r) => r.seq)).toEqual(['s5']);
      const [lo, hi] = L.stripAxis(rows);
      expect(lo < 15 && hi > 95).toBe(true);
      const pos = L.stripPos(rows[1], lo, hi);
      expect(pos && pos.left >= 0 && pos.left + pos.width <= 100.5 && pos.mid >= pos.left).toBe(true);
      expect(L.stripPos({ p5: null, p50: null, p95: null }, 0, 1)).toBe(null);
      expect(L.stripAxis([])).toEqual([0, 1]);
    });
    it('the view states: no run, off, error, no tensors (status or data), loading, ready', () => {
      const base = { run: 'r', enabled: true, status: { tensors: true }, data: null, error: null, busy: false };
      expect(L.viewState({ ...base, run: null }).kind).toBe('no_run');
      expect(L.viewState({ ...base, enabled: false }).kind).toBe('off');
      expect(L.viewState({ ...base, error: new Error('boom') })).toEqual({ kind: 'error', text: 'boom' });
      expect(L.viewState({ ...base, status: { tensors: false } }).kind).toBe('no_tensors');
      expect(L.viewState({ ...base, data: { no_tensors: true } }).kind).toBe('no_tensors');
      expect(L.viewState({ ...base, busy: true }).kind).toBe('loading');
      expect(L.viewState({ ...base, data: doc() }).kind).toBe('ready');
    });
    it('the info lines tell the stride, the filter, parked slots and the backend notes', () => {
      const d = doc();
      d.params = { score_min: 0.3, include_parked: true, bin_m: 1, stride: 3 };
      const lines = L.dataLines(d);
      expect(lines[0]).toContain('10 of 10 frames');
      expect(lines[0]).toContain('every 3. frame');
      expect(lines.join(' ')).toContain('score of at least 0.30');
      expect(lines.join(' ')).toContain('Parked radar slots are included');
      expect(lines.join(' ')).toContain('no q.track_id');
    });
  });

  describe('ref points api and canvas', () => {
    it('builds the query without empty values and turns an error envelope into an ApiError', async () => {
      expect(A.qs({ run: 'a b', seq: '', score_min: 0.3, include_parked: 0 })).toBe('?run=a+b&score_min=0.3&include_parked=0');
      /** @type {string[]} */ const urls = [];
      const ok = new A.RefPointsApi('http://h/', async (/** @type {string} */ u) => { urls.push(u); return jsonRes({ ok: 1 }); });
      await ok.info();
      await ok.status('r 1');
      await ok.data({ run: 'r', seq: 's1', score_min: '' });
      expect(urls).toEqual(['http://h/api/x/refpoints', 'http://h/api/x/refpoints/status?run=r+1', 'http://h/api/x/refpoints/data?run=r&seq=s1']);
      const bad = new A.RefPointsApi('', async () => jsonRes({ error: { code: 'not_found', message: 'no such run' } }, 404));
      let err = null;
      try { await bad.status('x'); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).message).toBe('no such run');
      expect(/** @type {any} */ (err).code).toBe('not_found');
    });
    it('the canvas has equal pixels per metre on both axes and fits the box', () => {
      const s = B.canvasSize(288, 96, 560, 620);
      expect(s.h <= 620 && s.w <= 560).toBe(true);
      expect(Math.abs((s.h - 24) / 288 - s.ppm) < 0.01).toBe(true);
      expect(B.niceStep(96)).toBe(20);
      expect(B.niceStep(24)).toBe(5);
    });
    it('paints a known cell on the pixel rectangle that spans its metres (x forward up, y left)', () => {
      const orig = HTMLCanvasElement.prototype.getContext;
      /** @type {Array<[number, number, number, number]>} */ const rects = [];
      /** @type {any} */ const stub = new Proxy({}, { get: (_t, k) => (k === 'fillRect' ? (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ w, /** @type {number} */ hh) => rects.push([x, y, w, hh]) : () => {}), set: () => true });
      HTMLCanvasElement.prototype.getContext = /** @type {any} */ (() => stub);
      try {
        const view = { x0: 0, x1: 40, y0: -20, y1: 20 };
        B.bevCanvas({ cells: [{ x: 10, y: 2, c: 5 }], n: 5, bin: 2, view, vmax: 5, mode: 'linear', sectors: {}, title: 't', maxW: 300, maxH: 400 });
        const sz = B.canvasSize(40, 40, 300, 400);
        // the cell covers x 10..12 forward and y 2..4 left: left edge at y = 4, top edge at x = 12
        const want = [34 + (20 - 4) * sz.ppm, 8 + (40 - 12) * sz.ppm];
        const hit = rects.find((r) => Math.abs(r[0] - want[0]) < 0.01 && Math.abs(r[1] - want[1]) < 0.01);
        expect(!!hit).toBe(true);
        expect(hit && hit[2]).toBe(Math.ceil(2 * sz.ppm));
      } finally {
        HTMLCanvasElement.prototype.getContext = orig;
      }
    });
    it('draws a canvas element per call and no markup', () => {
      const el = B.bevCanvas({ cells: [{ x: 20, y: 2, c: 5 }], n: 5, bin: 1, view: { x0: -4, x1: 40, y0: -20, y1: 20 }, vmax: 5, mode: 'log', sectors: { fc1: [-55.8, 55.8] }, title: 't', maxW: 300, maxH: 300 });
      expect(el.querySelector('canvas')).toBeTruthy();
      expect(el.querySelector('script')).toBeNull();
    });
  });

  describe('ref points tab', () => {
    const wait = async (/** @type {() => boolean} */ cond) => { for (let k = 0; k < 60 && !cond(); k++) await new Promise((r) => setTimeout(r, 40)); };
    /** @param {any} state @param {(u: string) => any} responder @param {(root: HTMLElement, ctx: any) => Promise<void>} body */
    async function withTab(state, responder, body) {
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u) => responder(u));
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {Array<() => void>} */ const subs = [];
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: () => ctx._ts || (ctx._ts = {}), navigate() {},
        store: { getState: () => state, set: (/** @type {any} */ p) => { Object.assign(state, p); for (const f of subs) f(); }, subscribe: (/** @type {any} */ f) => { subs.push(f); return () => {}; } } };
      try {
        const inst = tab.mount(root, ctx);
        await body(root, ctx);
        inst.unmount();
        expect(root.childNodes.length).toBe(0);
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    }
    const status = { tensors: true, has_radar: true, sequences: ['s1', 's2'], groups: [] };

    it('shows the plots, tables and notes as text for a run, and requests the whole run first', async () => {
      /** @type {string[]} */ const urls = [];
      await withTab({ run: 'r1', seq: 's1', filters: { scoreThr: 0.3 } }, (u) => {
        urls.push(u);
        if (u.endsWith('/refpoints')) return jsonRes({ enabled: true });
        if (u.includes('/status')) return jsonRes(status);
        return jsonRes(doc());
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        const text = root.textContent || '';
        expect(text).toContain('Where the queries are: All queries');
        expect(text).toContain('Histograms: All queries');
        expect(text).toContain('Per sequence');
        expect(text).toContain('outlier');
        expect(text).toContain('1 frame(s) have no q.track_id');
        expect(root.querySelectorAll('canvas').length).toBeGreaterThan(4);
        expect(root.querySelector('script')).toBeNull();
        expect(urls.some((u) => u.includes('/data?run=r1') && !u.includes('seq='))).toBe(true);
      });
    });

    it('the sequence scope requests the global sequence and overlays it on the run', async () => {
      /** @type {string[]} */ const urls = [];
      await withTab({ run: 'r1', seq: 's2', filters: { scoreThr: 0.3 } }, (u) => {
        urls.push(u);
        if (u.endsWith('/refpoints')) return jsonRes({ enabled: true });
        if (u.includes('/status')) return jsonRes(status);
        return jsonRes(doc(u.includes('seq=s2') ? 's2' : null));
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        const seqBtn = /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((b) => b.textContent === 'One sequence'));
        seqBtn.click();
        await wait(() => (root.textContent || '').includes('against the whole run'));
        expect(urls.some((u) => u.includes('seq=s2'))).toBe(true);
        expect(root.textContent).toContain('sequence s2');
        expect(root.textContent).toContain('Distance between the two distributions');
      });
    });

    it('sends the header score threshold for the run-threshold filter', async () => {
      /** @type {string[]} */ const urls = [];
      await withTab({ run: 'r1', seq: null, filters: { scoreThr: 0.4 } }, (u) => {
        urls.push(u);
        if (u.endsWith('/refpoints')) return jsonRes({ enabled: true });
        if (u.includes('/status')) return jsonRes(status);
        return jsonRes(doc());
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        const b = /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((x) => (x.textContent || '').startsWith('>=')));
        b.click();
        await wait(() => urls.some((u) => u.includes('score_min=0.4')));
        expect(urls.some((u) => u.includes('score_min=0.4'))).toBe(true);
      });
    });

    it('says so for a run without tensors, a switched-off feature and a failed job', async () => {
      await withTab({ run: 'r1', seq: null, filters: {} }, (u) => (u.endsWith('/refpoints') ? jsonRes({ enabled: true }) : jsonRes({ ...status, tensors: false })), async (root) => {
        await wait(() => (root.textContent || '').includes('No tensors in this run'));
        expect(root.textContent).toContain('q.ref_point is stored with the tensors');
        expect(root.querySelectorAll('canvas').length).toBe(0);
      });
      await withTab({ run: 'r1', seq: null, filters: {} }, () => jsonRes({ enabled: false }), async (root) => {
        await wait(() => (root.textContent || '').includes('switched off'));
        expect(root.textContent).toContain('refpoints.enabled');
      });
      await withTab({ run: 'r1', seq: null, filters: {} }, (u) => {
        if (u.endsWith('/refpoints')) return jsonRes({ enabled: true });
        if (u.includes('/status')) return jsonRes(status);
        return jsonRes({ error: { code: 'internal', message: 'job exploded' } }, 500);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('job exploded'));
        expect(root.textContent).toContain('job exploded');
      });
      await withTab({ run: null, seq: null, filters: {} }, () => jsonRes({ enabled: true }), async (root) => {
        await wait(() => (root.textContent || '').includes('Choose a run'));
        expect(root.textContent).toContain('Choose a run');
      });
    });

    /** @param {any} state @param {boolean[]} pendingFor one flag per data request: answer 202 (a running job) or the document */
    async function withJobTab(state, pendingFor, body, ts0 = { scope: 'seq' }) {
      const orig = globalThis.fetch;
      /** @type {string[]} */ const posts = [];
      /** @type {string[]} */ const datas = [];
      const job = { id: 'j1', kind: 'refpoints', run: 'r1', state: 'running', progress: { done: 1, total: 3, unit: 'chunks' }, status_url: '/api/x/jobs/j1', cancel_url: '/api/x/jobs/j1/cancel' };
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => {
        if (o && o.method === 'POST') { posts.push(u); return jsonRes({ ok: 1 }); }
        if (u.endsWith('/refpoints')) return jsonRes({ enabled: true });
        if (u.includes('/status')) return jsonRes(status);
        if (u.includes('/api/x/jobs/')) return jsonRes(job);
        datas.push(u);
        const pend = pendingFor[datas.length - 1];
        return pend ? jsonRes({ status: 'pending', job }, 202) : jsonRes(doc(u.includes('seq=') ? 's2' : null));
      });
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {Array<{f: () => void, sel: (s: any) => any, last: string}>} */ const subs = [];
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: () => ctx._ts || (ctx._ts = { ...ts0 }), navigate() {},
        // like the real store: a listener fires only when its selected slice changed
        store: { getState: () => state, set: (/** @type {any} */ p) => { Object.assign(state, p); for (const u of subs) { const k = JSON.stringify(u.sel(state)); if (k !== u.last) { u.last = k; u.f(); } } },
          subscribe: (/** @type {any} */ f, /** @type {any} */ sel) => { subs.push({ f, sel, last: JSON.stringify(sel(state)) }); return () => {}; } } };
      try {
        const inst = tab.mount(root, ctx);
        await body(root, ctx, posts, datas);
        inst.unmount();
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    }

    it('changing the sequence while the job runs cancels nothing and shows no error (the job key has no sequence)', async () => {
      await withJobTab({ run: 'r1', seq: 's1', filters: { scoreThr: 0.3 } }, [true, false], async (root, ctx, posts, datas) => {
        await wait(() => datas.length === 1);
        await new Promise((r) => setTimeout(r, 100));
        ctx.store.set({ seq: 's2' });
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        expect(datas.length).toBe(2);
        expect(datas[1].includes('seq=s2')).toBe(true);
        expect(posts.length).toBe(0);
        expect((root.textContent || '').includes('cancelled')).toBe(false);
      });
    });

    it('changing the score while the job runs cancels that job exactly once', async () => {
      await withJobTab({ run: 'r1', seq: 's1', filters: { scoreThr: 0.3 } }, [true, false], async (root, ctx, posts, datas) => {
        await wait(() => datas.length === 1);
        await new Promise((r) => setTimeout(r, 100));
        const b = /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((x) => (x.textContent || '').startsWith('>=')));
        b.click();
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        expect(posts).toEqual(['/api/x/jobs/j1/cancel']);
        expect(datas.length).toBe(2);
        expect((root.textContent || '').includes('cancelled')).toBe(false);
      });
    });

    it('going back to a cached score while another one is loading shows the cached result and stops the other job', async () => {
      await withJobTab({ run: 'r1', seq: 's1', filters: { scoreThr: 0.3 } }, [false, true], async (root, ctx, posts, datas) => {
        await wait(() => (root.textContent || '').includes('Groups side by side'));   // 'all queries' answered and cached
        const btn = (/** @type {string} */ p) => /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((x) => (x.textContent || '').startsWith(p)));
        btn('>=').click();
        await wait(() => datas.length === 2);
        await new Promise((r) => setTimeout(r, 100));                                 // its job is running
        btn('all queries').click();
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        await new Promise((r) => setTimeout(r, 300));
        expect(datas.length).toBe(2);                                                  // no new request: from the cache
        expect(posts).toEqual(['/api/x/jobs/j1/cancel']);                              // the other job is no longer wanted
        expect((root.textContent || '').includes('cancelled')).toBe(false);
      });
    });

    it('score-threshold changes are debounced into one request, and none is sent after unmount', async () => {
      /** @type {string[]} */ let all = [];
      await withJobTab({ run: 'r1', seq: 's1', filters: { scoreThr: 0.3 } }, [false, false, false, false], async (root, ctx, _posts, datas) => {
        all = datas;
        await wait(() => datas.length === 1);
        ctx.store.set({ filters: { scoreThr: 0.4 } });
        ctx.store.set({ filters: { scoreThr: 0.5 } });
        await new Promise((r) => setTimeout(r, 150));
        expect(datas.length).toBe(1);                              // still waiting
        await wait(() => datas.length === 2);
        expect(datas[1].includes('score_min=0.5')).toBe(true);
        await new Promise((r) => setTimeout(r, 100));
        expect(datas.length).toBe(2);                              // one request for two changes
        ctx.store.set({ filters: { scoreThr: 0.6 } });             // unmount happens before the 400 ms are over
      }, { scope: 'run', scoreMode: 'run' });
      await new Promise((r) => setTimeout(r, 600));
      expect(all.length).toBe(2);
    });

    it('a run without a radar group offers no parked switch and no radar chip', async () => {
      const d = doc();
      d.groups = d.groups.filter((g) => g.id !== 'radar');
      delete (/** @type {any} */ (d.detail)).radar;
      await withTab({ run: 'r1', seq: null, filters: {} }, (u) => {
        if (u.endsWith('/refpoints')) return jsonRes({ enabled: true });
        if (u.includes('/status')) return jsonRes({ ...status, has_radar: false });
        return jsonRes(d);
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Groups side by side'));
        expect((root.textContent || '').includes('include parked radar slots')).toBe(false);
        expect((root.textContent || '').includes('Radar queries')).toBe(false);
      });
    });
  });
}
