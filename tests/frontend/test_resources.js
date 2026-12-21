// @ts-check
/** Resources tab pure logic (js/tabs/ext/resources_logic.js) and the API client contract (W24). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const R = await import(base + 'js/tabs/ext/resources_logic.js');
  const { ResourcesApi } = await import(base + 'js/tabs/ext/resources_api.js');
  const GB = 1024 ** 3;
  const status = {
    cache: { state: 'ok', root: '/home/u/.cache/gt_workbench', problems: [] },
    l1: {
      total_bytes: 46 * GB, max_bytes: 50 * GB, min_free_bytes: 20 * GB, partial_bytes: 0,
      namespaces: {
        raw: { bytes: 34 * GB, items: 900, quota_bytes: 35 * GB, hit_rate: 0.75, hits: 3, misses: 1, evictions: 2 },
        bundles: { bytes: 12 * GB, items: 3, quota_bytes: 25 * GB, hit_rate: null, hits: 0, misses: 0 },
        derived: { bytes: 0, items: 0, quota_bytes: 8 * GB }, thumbs: { bytes: 0, items: 0, quota_bytes: 2 * GB },
      },
      runs: [
        { run_id: 'exp', bytes: 2 * GB, object_bytes: GB, regenerable: true, source_kind: 'dataset_export', pinned: false, live: { protected: false } },
        { run_id: 'cap_live', bytes: 9 * GB, object_bytes: 0, regenerable: false, source_kind: 'gt_capture', pinned: false, live: { protected: true, stale: false } },
        { run_id: 'cap_pin', bytes: GB, object_bytes: 0, regenerable: false, pinned: true, live: { protected: false } },
      ],
      disk: { total: 500 * GB, used: 400 * GB, free: 100 * GB },
    },
    l2: { available: true, budget_bytes: 4 * GB, used_bytes: 3.9 * GB, caches: [{}, {}] },
    l3: { budget_bytes: 512 * 1024 ** 2, clients: [{ client_id: 'a', stale: false, frame_buffer: { bytes: 100 * 1024 ** 2 } }, { client_id: 'old', stale: true, frame_buffer: { bytes: 999 } }] },
    system: { ram: { total_bytes: 32 * GB, available_bytes: 8 * GB }, disk: { total: 500 * GB, used: 400 * GB, free: 100 * GB } },
  };

  describe('resources.format', () => {
    it('bytes and rates', () => {
      expect(R.fmtBytes(512)).toBe('512 B');
      expect(R.fmtBytes(1536)).toBe('1.50 KB');
      expect(R.fmtBytes(50 * GB)).toBe('50.0 GB');
      expect(R.fmtBytes(null)).toBe('—');
      expect(R.fmtRate(0.756)).toBe('76 %');
      expect(R.fmtRate(null)).toBe('—');
    });
    it('fractions and levels', () => {
      expect(R.frac(5, 10)).toBe(0.5);
      expect(R.frac(20, 10)).toBe(1);
      expect(R.frac(1, 0)).toBe(null);
      expect(R.level(0.5)).toBe('ok');
      expect(R.level(0.92)).toBe('warn');
      expect(R.level(1)).toBe('crit');
      expect(R.level(null)).toBe('ok');
    });
  });

  describe('resources.bars', () => {
    it('one bar per layer / namespace / system resource with warning levels', () => {
      const bars = R.layerBars(status);
      const by = Object.fromEntries(bars.map((/** @type {any} */ b) => [b.id, b]));
      expect(by.l1.level).toBe('warn');                  // 46 / 50 GB = 92 %
      expect(by['l1.raw'].level).toBe('warn');           // 34 / 35
      expect(by['l1.bundles'].level).toBe('ok');
      expect(by.l2.level).toBe('warn');                  // 3.9 / 4 GB
      expect(by.l3.used).toBe(100 * 1024 ** 2);          // stale client ignored
      expect(by['sys.ram'].used).toBe(24 * GB);
      expect(by['sys.disk'].max).toBe(480 * GB);         // usable = total - floor
    });
    it('degrades without registry / l1', () => {
      const bars = R.layerBars({ cache: { state: 'refused' }, l1: null, l2: { available: false }, l3: { clients: [] }, system: {} });
      expect(bars.length).toBe(0);
    });
  });

  describe('resources.gpu_guard', () => {
    it('GPU rows and the guard summary (W29)', () => {
      const st = { l2: { gpu: { available: true, gpus: [{ index: 0, name: 'RTX A6000', memory_total_mb: 49140, memory_used_mb: 44226, utilization_pct: 37 }] },
        guard: { level: 'high', mode: 'auto', counts: { evictions: 3, evicted_bytes: 3 * 2 ** 20, sheds: 1 }, rejections: { memory: 2 }, queue_depth: 0,
          thresholds_mb: { soft: 3000, high: 12000 }, watchdog: true } } };
      const g = R.gpuRows(st);
      expect(g.length).toBe(1);
      expect([g[0].name, g[0].level, g[0].util].join()).toBe('RTX A6000,warn,37');   // 90 % used
      expect(R.gpuRows({ l2: { gpu: { available: false, gpus: [] } } }).length).toBe(0);
      const s = /** @type {any} */ (R.guardSummary(st));
      expect([s.level, s.kind].join()).toBe('high,warn');
      expect(s.counters.find((/** @type {any} */ c) => c[0] === 'evicted MB')[1]).toBe(3);
      expect(s.counters.find((/** @type {any} */ c) => c[0] === 'refused (memory)')[1]).toBe(2);
      expect(R.guardSummary({ l2: {} })).toBe(null);
    });
  });

  describe('resources.rows', () => {
    it('runs: largest first, protection and auto-pin for running captures', () => {
      const rows = R.runRows(status);
      expect(rows.map((/** @type {any} */ r) => r.run_id)).toEqual(['cap_live', 'exp', 'cap_pin']);
      expect(rows[0].protectedBy).toBe('running');
      expect(rows[0].autoPinned).toBe(true);
      expect(rows[1].bytes).toBe(3 * GB);
      expect(rows[2].protectedBy).toBe('pinned');
    });
    it('namespaces with hit rates', () => {
      const ns = R.namespaceRows(status);
      expect(ns.map((/** @type {any} */ n) => n.ns)).toEqual(['raw', 'bundles', 'derived', 'thumbs']);
      expect(ns[0].hitRate).toBe(0.75);
      expect(ns[0].evictions).toBe(2);
    });
  });

  describe('resources.clear', () => {
    it('scope labels', () => {
      expect(R.scopeLabel('ram')).toContain('RAM');
      expect(R.scopeLabel('run:abc')).toContain('abc');
      expect(R.scopeLabel('namespace:raw')).toContain('raw');
    });
    it('dry-run summary lists what is freed and what is kept', () => {
      const s = R.clearSummary({
        dry_run: true, total_bytes: 3 * GB,
        ram: { available: true, freed_bytes: GB, caches: [{ freed_bytes: GB }, { freed_bytes: 0 }] },
        prefetch: { queued: 4 },
        disk: { selected: { bytes: 2 * GB, items: 5, by_namespace: { bundles: { bytes: 2 * GB, items: 1 } }, runs: ['exp'] },
          skipped: [{ reason: 'running' }, { reason: 'pinned' }, { reason: 'running' }] },
      });
      expect(s.total).toBe(3 * GB);
      expect(s.lines[0]).toBe('RAM: 1.00 GB in 1 cache(s)');
      expect(s.lines.some((/** @type {string} */ l) => l.includes('exp'))).toBe(true);
      expect(s.skipped).toEqual(['2 kept: running', '1 kept: pinned']);
      expect(s.nothing).toBe(false);
    });
    it('real result uses freed bytes; registry absent is explained', () => {
      const s = R.clearSummary({ dry_run: false, total_bytes: 0, ram: { available: false, reason: 'RAM registry not available' },
        disk: { selected: { bytes: 10, items: 1, by_namespace: {}, runs: [] }, result: { freed_bytes: 0, busy: ['k'] }, skipped: [] } });
      expect(s.lines[0]).toContain('not available');
      expect(s.lines.some((/** @type {string} */ l) => l.includes('busy'))).toBe(true);
      expect(s.nothing).toBe(true);
    });
  });

  describe('resources.limits', () => {
    it('patch contains only changed numbers', () => {
      expect(R.limitsPatch({ 'disk.max_gb': 50, 'ram.max_mb': 4096 }, { 'disk.max_gb': 40, 'ram.max_mb': 4096, x: NaN })).toEqual({ 'disk.max_gb': 40 });
    });
    it('problems: ranges and quota > max', () => {
      const p = R.limitsProblems({ 'disk.max_gb': 10, 'disk.quota_gb.raw': 20, 'ram.max_mb': 1 }, { 'ram.max_mb': [64, 1048576], 'disk.max_gb': [0.1, 100000] });
      expect(p.length).toBe(2);
      expect(R.limitsProblems({ 'disk.max_gb': 10 }, {})).toEqual([]);
    });
  });

  describe('resources.client', () => {
    it('frame buffer discovery and the L3 report', () => {
      expect(R.resolveFrameBuffer({})).toBe(null);
      const fb = { stats: () => ({ bytes: 5, items: 1 }), clear() {} };
      expect(R.resolveFrameBuffer({ frameBuffer: fb })).toBe(fb);
      expect(R.resolveFrameBuffer({ data: { frameBuffer: fb } })).toBe(fb);
      expect(R.clientReport('c1', fb, { memory: { usedJSHeapSize: 7 } })).toEqual({ client_id: 'c1', frame_buffer: { bytes: 5, items: 1 }, js_heap_bytes: 7 });
      expect(R.clientReport('c1', { stats: () => { throw new Error('x'); } }).frame_buffer).toBe(null);
    });
    it('api client sends dry-run clears and surfaces error envelopes', async () => {
      /** @type {any[]} */ const calls = [];
      const fake = async (/** @type {string} */ url, /** @type {any} */ init) => {
        calls.push({ url, init });
        if (url.endsWith('/limits') && init.method === 'PUT') {
          return { ok: false, status: 400, statusText: 'Bad Request', text: async () => JSON.stringify({ error: { message: 'disk.max_gb: -1 outside', code: 'bad_request' } }) };
        }
        return { ok: true, status: 200, statusText: 'OK', text: async () => '{"dry_run":true}' };
      };
      const api = new ResourcesApi('http://x/', /** @type {any} */ (fake));
      const r = await api.clear('run:a', true);
      expect(r.dry_run).toBe(true);
      expect(calls[0].url).toBe('http://x/api/x/resources/clear');
      expect(JSON.parse(calls[0].init.body)).toEqual({ scope: 'run:a', dry_run: true });
      let err = null;
      try { await api.putLimits({ 'disk.max_gb': -1 }); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).code).toBe('bad_request');
      expect(/** @type {any} */ (err).message).toContain('outside');
    });
  });
}
