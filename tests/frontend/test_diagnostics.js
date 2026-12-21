// @ts-check
/** W26 diagnostics in the browser: client timeouts / cancellation / 503 retry with backoff / 504, route classes,
 * load progress aggregation (bytes, MB/s, ETA, threshold, tiers), the browser monitor (fake PerformanceObserver for
 * long tasks, frame-switch timing, heap trend), health polling backoff, the advisory tray (merge, badge, resolve,
 * history, confirmations), adjustment rendering, client predictors and the local auto-adjust / restore / pin / undo,
 * check grouping and the long-operation Cancel button. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const C = await import(base + 'js/api/client.js');
  const P = await import(base + 'js/core/progress.js');
  const M = await import(base + 'js/core/monitor.js');
  const H = await import(base + 'js/core/health.js');
  const { longOp } = await import(base + 'js/components/LongOp.js');
  const DG = await import(base + 'js/tabs/diagnostics.js');
  const GD = await import(base + 'js/tabs/diagnostics_guard.js');
  const ST = await import(base + 'js/core/stages.js');
  const { ProgressBar } = await import(base + 'js/components/ProgressBar.js');
  const { createEmitter } = await import(base + 'js/core/events.js');
  const { createStore } = await import(base + 'js/core/store.js');

  /** @param {number} status @param {any} body @param {Record<string, string>} [headers] */
  const resp = (status, body, headers = {}) => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status, headers });

  describe('client.timeouts', () => {
    it('route classes', () => {
      expect(C.routeClass('/api/health')).toBe('light');
      expect(C.routeClass('/api/settings')).toBe('light');
      expect(C.routeClass('/api/plugins')).toBe('light');
      expect(C.routeClass('/api/diagnostics/status')).toBe('light');
      expect(C.routeClass('/api/runs/r/frames/s/1')).toBe('data');
      expect(C.routeClass('/api/x/insights/run', 'POST')).toBe('job');
      expect(C.routeClass('/api/x/evidence/materialize', 'POST')).toBe('job');
      expect(C.routeClass('/api/diagnostics')).toBe('job');
    });
    it('a hanging request times out with code client_timeout', async () => {
      const fetchImpl = /** @type {any} */ ((/** @type {string} */ _u, /** @type {any} */ init) => new Promise((_res, rej) => {
        init.signal.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')));
      }));
      const c = new C.ApiClient({ base: 'http://x', fetchImpl });
      c.requestTimeoutS = 0.06;
      /** @type {any[]} */ const done = [];
      const off = C.netEvents.on('done', (/** @type {any} */ e) => done.push(e));
      let err = null;
      try { await c.get('/api/runs/r/frames/s/1', undefined, { cache: false }); } catch (e) { err = e; }
      off();
      expect(err && /** @type {any} */ (err).code).toBe('client_timeout');
      expect(done.some((e) => e.timeout)).toBe(true);
    });
    it('the caller can cancel; cancellation is an AbortError, not a timeout', async () => {
      const fetchImpl = /** @type {any} */ ((/** @type {string} */ _u, /** @type {any} */ init) => new Promise((_res, rej) => {
        init.signal.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')));
      }));
      const c = new C.ApiClient({ base: 'http://x', fetchImpl });
      const ctl = new AbortController();
      const p = c._send('GET', '/api/runs', undefined, undefined, 'json', ctl.signal);
      ctl.abort();
      await expect(p).toReject('AbortError');
    });
    it('503 with Retry-After is retried (bounded), then succeeds', async () => {
      let n = 0;
      const fetchImpl = /** @type {any} */ (async () => (++n < 3 ? resp(503, { error: { status: 503, code: 'memory_pressure', message: 'RAM high' } }, { 'Retry-After': '0' }) : resp(200, { ok: 1 })));
      const c = new C.ApiClient({ base: 'http://x', fetchImpl });
      /** @type {any[]} */ const retries = [];
      const off = C.netEvents.on('retry', (/** @type {any} */ e) => retries.push(e));
      const r = await c._send('GET', '/api/runs', undefined, undefined, 'json');
      off();
      expect(r).toEqual({ ok: 1 });
      expect(n).toBe(3);
      expect(retries.length).toBe(2);
      expect(retries[0].code).toBe('memory_pressure');
    });
    it('503 gives up after MAX_503_RETRIES; POST is never retried; 504 carries deadline_exceeded', async () => {
      let n = 0;
      const always = /** @type {any} */ (async () => { n++; return resp(503, 'busy', { 'Retry-After': '0' }); });
      const c = new C.ApiClient({ base: 'http://x', fetchImpl: always });
      let err = null;
      try { await c._send('GET', '/api/runs', undefined, undefined, 'json'); } catch (e) { err = e; }
      expect(n).toBe(1 + C.MAX_503_RETRIES);
      expect(/** @type {any} */ (err).status).toBe(503);
      n = 0;
      try { await c._send('POST', '/api/x/insights/run', undefined, {}, 'json'); } catch { /* expected */ }
      expect(n).toBe(1);
      const c2 = new C.ApiClient({ base: 'http://x', fetchImpl: /** @type {any} */ (async () => resp(504, 'slow')) });
      try { await c2._send('GET', '/api/runs', undefined, undefined, 'json'); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).code).toBe('deadline_exceeded');
    });
    it('retry budget prevents storms; Retry-After is capped', () => {
      let t = 0;
      const b = new C.RetryBudget(2, 1000, () => t);
      expect([b.take(), b.take(), b.take()]).toEqual([true, true, false]);
      t = 1500;
      expect(b.take()).toBe(true);
      expect(C.retryDelayMs(60, 0)).toBe(10000);
      expect(C.retryDelayMs(null, 1)).toBe(2000);
    });
    it('error envelopes keep code and details', async () => {
      const c = new C.ApiClient({ base: 'http://x', fetchImpl: /** @type {any} */ (async () => resp(400, { error: { status: 400, code: 'bad_request', message: 'invalid settings', details: { problems: { k: 'too big' } } } })) });
      let err = null;
      try { await c._send('PUT', '/api/settings', undefined, { values: {} }, 'json'); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).details.problems.k).toBe('too big');
    });
  });

  describe('progress', () => {
    it('aggregates the requests of one load: bytes, total, rate, ETA, threshold, tiers', () => {
      let now = 0;
      const t = new P.LoadTracker({ now: () => now });
      t.onStart({ id: 1, cls: 'data' });
      t.onStart({ id: 2, cls: 'data' });
      t.onStart({ id: 3, cls: 'light' });        // health polling never counts
      now = 100;
      t.onProgress({ id: 1, loaded: 1e6, total: 4e6 });
      t.onProgress({ id: 2, loaded: 1e6, total: 4e6 });
      let s = t.state();
      expect(s.requests).toBe(2);
      expect(s.visible).toBe(false);              // under 150 ms: no flicker
      now = 200;
      s = t.state();
      expect(s.visible).toBe(true);
      expect(s.frac).toBeCloseTo(0.25, 1e-9);
      expect(s.rate).toBeCloseTo(1e7, 1e-3);      // 2 MB in 0.2 s
      expect(s.eta).toBeCloseTo(0.6, 1e-9);       // 6 MB left at 10 MB/s
      expect(P.progressText(s)).toContain('ETA 0.6 s');
      t.onDone({ id: 1, bytes: 4e6, tier: 'disk', disk: 'nvme' });
      t.onDone({ id: 2, bytes: 4e6, tier: 'ram' });
      s = t.state();
      expect(s.active).toBe(false);
      expect(t.last.loaded).toBe(8e6);
      expect(t.last.tiers.map((/** @type {any} */ x) => x.id).sort()).toEqual(['nvme', 'ram']);
    });
    it('unknown sizes are indeterminate; tiers map', () => {
      const t = new P.LoadTracker({ now: () => 0 });
      t.onStart({ id: 9, cls: 'data' });
      t.onProgress({ id: 9, loaded: 10, total: 0 });
      expect(t.state().frac).toBeNull();
      expect(P.tierOf({ tier: 'disk', disk: 'hdd' })).toBe('hdd');
      expect(P.tierOf({ tier: 'disk', disk: 'unknown' })).toBe('disk');
      expect(P.tierOf({ tier: 'compute' })).toBe('compute');
      expect(P.tierOf({})).toBeNull();
      expect(P.TIERS.nvme.typical).toContain('GB/s');
      expect(P.fmtBytes(1536)).toBe('2 KB');
    });
  });

  describe('monitor', () => {
    it('long tasks through a fake PerformanceObserver', () => {
      /** @type {any} */ let cb = null;
      class FakePO { constructor(/** @type {any} */ f) { cb = f; } observe() { /* noop */ } }
      let now = 0;
      const m = new M.ClientMonitor({ PerformanceObserver: FakePO, now: () => now });
      expect(m.observeLongTasks()).toBe(true);
      cb({ getEntries: () => [{ duration: 80 }, { duration: 200 }] });
      expect(m.longtasks.count).toBe(2);
      expect(m.longtasks.max_ms).toBe(200);
      now = 120000;
      cb({ getEntries: () => [{ duration: 60 }] });
      expect(m.longtasksRecent(60000)).toBe(1);
      const r = m.report();
      expect(r.longtasks.count).toBe(3);
      expect(r.longtasks.last_min).toBe(1);
    });
    it('frame switch timing, requests, rejections, heap trend', () => {
      let now = 0;
      const m = new M.ClientMonitor({ PerformanceObserver: null, now: () => now });
      expect(m.observeLongTasks()).toBe(false);
      m.frameRequested('r/s/1');
      now = 250;
      expect(m.frameRendered('r/s/2')).toBeNull();
      expect(m.frameRendered('r/s/1')).toBe(250);
      m.onRequestDone({ ok: false, status: 0, path: '/api/x?y', timeout: true, error: 'client_timeout' });
      m.onRequestDone({ ok: false, error: 'AbortError', path: '/a' });
      expect(m.timeouts).toBe(1);
      expect(m.failed.length).toBe(1);
      m.onRejection(new DOMException('Aborted', 'AbortError'));
      m.onRejection(new Error('boom'));
      expect(m.rejections.length).toBe(1);
      for (let i = 0; i < 6; i++) { now = i * 10000; m.sampleHeap(100e6 + i * 20e6); }
      expect(/** @type {number} */ (m.heapTrend())).toBeCloseTo(120e6, 1);
      expect(M.p50p95([1, 2, 3, 4, 5]).p50).toBe(3);
    });
  });

  describe('health.poller', () => {
    it('backs off on failures, unreachable after 3, recovers', () => {
      const p = new H.HealthPoller({ baseMs: 2000, maxMs: 30000 });
      expect(p.record(true, { ok: true })).toBe(2000);
      expect(p.record(false)).toBe(4000);
      expect(p.record(false)).toBe(8000);
      expect(p.unreachable).toBe(false);
      expect(p.record(false)).toBe(16000);
      expect(p.unreachable).toBe(true);
      expect(p.record(false)).toBe(30000);
      expect(p.record(true, { ok: true })).toBe(2000);
      expect(p.unreachable).toBe(false);
      expect(p.wantAdvisories({ ok: true, level: 'ok' })).toBe(false);
      expect(p.wantAdvisories({ ok: true, level: 'high' })).toBe(true);
      expect(p.wantAdvisories({ ok: true, level: 'ok', top_advisory: { id: 'a' } })).toBe(true);
      expect(p.wantAdvisories({ ok: true, guard: { level: 'ok', top_advisory: null, advisories: 0 } })).toBe(false);
      expect(p.wantAdvisories({ ok: true, guard: { level: 'soft', advisories: 1 } })).toBe(true);
    });
  });

  describe('health.tray', () => {
    it('merges, sorts by severity, counts, resolves into the history', () => {
      const t = new H.TrayModel();
      let r = t.update([{ id: 'ram', severity: 'warn', title: 'RAM high' }, { id: 'adj1', kind: 'adjustment', severity: 'info', what: 'lidar points', from: 400000, to: 150000 }],
        [{ id: 'client:backend-unreachable', severity: 'critical', title: 'Backend not responding' }]);
      expect(r.added.length).toBe(3);
      expect(t.list()[0].id).toBe('client:backend-unreachable');
      expect(t.badge()).toEqual({ count: 2, adjustments: 1, severity: 'critical' });
      expect(t.critical().length).toBe(1);
      r = t.update([{ id: 'ram', severity: 'warn' }], []);
      expect(r.resolved.sort()).toEqual(['adj1', 'client:backend-unreachable']);
      expect(t.history.some((h) => h.id === 'adj1' && h.resolved_at)).toBe(true);
      expect(t.badge().severity).toBe('warn');
    });
    it('adjustment text in plain words and its actions', () => {
      const a = { id: 'x', kind: 'adjustment', what: 'points.max', from: 400000, to: 150000, why: 'RAM high', revert_condition: 'RAM < 70 %' };
      expect(H.adjustmentText(a)).toBe('Points.max reduced 400k → 150k — RAM high; restores automatically');
      expect(H.adjustmentText({ ...a, state: 'pinned' })).toContain('pinned');
      const acts = H.adjustmentActions({ ...a, key: 'player.lidar.max_points' });
      // the backend's POST /api/guard/pin reads {knob, pinned}; there is no undo action on the server
      expect(acts.map((x) => x.id)).toEqual(['pin']);
      expect(acts[0].payload).toEqual({ knob: 'points.max', pinned: true });
      expect(acts[0].effect).toContain('restore the configured value');
      expect(H.adjustmentActions({ ...a, actions: [{ id: 'x' }] }).length).toBe(1);
      expect(H.actionPath({ endpoint: 'POST /api/guard/actions/pause' })).toBe('/api/guard/actions/pause');
      expect(H.actionPath({ endpoint: '/api/guard/pin' })).toBe('/api/guard/pin');
      expect(H.actionPath({ id: 'a b' })).toBe('/api/guard/actions/a%20b');
      expect(H.fmtCompact(1500000)).toBe('1.5M');
    });
    it('destructive actions need a confirmation', () => {
      expect(H.needsConfirm({ id: 'cancel-job', label: 'Cancel job' })).toBe(true);
      expect(H.needsConfirm({ id: 'clear', label: 'Clear RAM caches' })).toBe(true);
      expect(H.needsConfirm({ id: 'x', label: 'Lower prefetch', destructive: true })).toBe(true);
      expect(H.needsConfirm({ id: 'pin', label: 'Pin' })).toBe(false);
      expect(H.needsConfirm({ id: 'drop-framebuffer', label: 'Drop frame buffer', local: true })).toBe(false);
    });
  });

  describe('diagnostics.guard', () => {
    it('guardView sorts, caps and tolerates missing fields', () => {
      const adj = Array.from({ length: 30 }, (_, i) => ({ kind: 'adjustment', what: 'k', when: 1000 + i }));
      const v = GD.guardView({ level: 'soft', mode: 'auto', adjustments: adj, advisories: [{ id: 'a', severity: 'info' }, { id: 'b', severity: 'critical' }], resolved: [{ id: 1 }, { id: 2 }] });
      expect(v.adjustments.length).toBe(20);
      expect(v.adjustments[0].when).toBe(1029);
      expect(v.advisories[0].id).toBe('b');
      expect(v.resolved[0].id).toBe(2);
      const e = GD.guardView(null);
      expect(e.level).toBe('ok');
      expect(e.knobs).toEqual([]);
    });
    it('pin, mode and action requests use the backend keys and dry_run', () => {
      expect(GD.pinRequest('points.max', true)).toEqual({ path: '/api/guard/pin', body: { knob: 'points.max', pinned: true, dry_run: false } });
      expect(GD.pinRequest('points.max', false, true).body.pinned).toBe(false);
      expect(GD.modeRequest('advise', true)).toEqual({ path: '/api/guard/actions/set_mode', body: { mode: 'advise', dry_run: true } });
      const r = GD.actionRequest({ id: 'pause', endpoint: 'POST /api/guard/actions/pause', payload: { feature: 'background' } }, true);
      expect(r).toEqual({ path: '/api/guard/actions/pause', body: { feature: 'background', dry_run: true } });
      expect(GD.actionRequest({ id: 'reset' }, false)).toEqual({ path: '/api/guard/actions/reset', body: { dry_run: false } });
    });
    it('backendTrayItems merges only knob adjustments still in force', () => {
      const doc = { advisories: [{ id: 'ram.level' }], knobs: [{ id: 'points.max', adjusted: true }, { id: 'prefetch.depth', adjusted: false }],
        adjustments: [{ kind: 'adjustment', action: 'escalate', what: 'points.max', when: 5, from: 'a', to: 'b' }, { kind: 'adjustment', action: 'escalate', what: 'prefetch.depth', when: 6 },
          { kind: 'adjustment', action: 'escalate', what: 'points.max', when: 9 }, { kind: 'action', what: 'pin' }] };
      const items = H.backendTrayItems(doc);
      expect(items.map((i) => i.id)).toEqual(['ram.level', 'adj:points.max:9']);
      expect(H.backendTrayItems({ ...doc, knobs: [{ id: 'points.max', adjusted: false }] }).map((i) => i.id)).toEqual(['ram.level']);   // fully restored: no item
      expect(H.adjustmentActions(items[1])[0].payload.knob).toBe('points.max');
      expect(H.backendTrayItems([{ id: 'x' }]).length).toBe(1);
      expect(H.backendTrayItems(null)).toEqual([]);
    });
    it('after a partial restore the tray item is the newest event, so it shows the current step', () => {
      const doc = { knobs: [{ id: 'points.max', adjusted: true, value: '150k' }], adjustments: [
        { kind: 'adjustment', action: 'escalate', what: 'points.max', when: 1, from: 'configured', to: '150k' },
        { kind: 'adjustment', action: 'escalate', what: 'points.max', when: 2, from: '150k', to: '50k' },
        { kind: 'adjustment', action: 'restore', what: 'points.max', when: 3, from: '50k', to: '150k' }] };
      const items = H.backendTrayItems(doc);
      expect(items.length).toBe(1);
      expect([items[0].id, items[0].from, items[0].to]).toEqual(['adj:points.max:3', '50k', '150k']);
    });
    it('dryRunText in plain words', () => {
      expect(GD.dryRunText({ action: 'clear_caches', dry_run: true, result: { freed_bytes: 3 * 2 ** 20 } })).toBe('Would: free 3 MB of regenerable RAM caches');
      expect(GD.dryRunText({ action: 'set_mode', dry_run: false, mode: 'advise' })).toContain('mode is now advise');
      expect(GD.dryRunText(null)).toBe('no answer');
      expect(GD.dryRunText({ action: 'cancel_job', dry_run: true, job: { class: 'study', label: 'GET x' } })).toContain('cancel study GET x');
      expect(GD.dryRunText({ action: 'set_points_cap', dry_run: true, manual_caps: {} }, { value: 150000 })).toBe('Would: set_points_cap to 150000');
      const adjusted = { action: 'pin', dry_run: true, knob: { id: 'points.max', adjusted: true, pinned: false, value: '150k' } };
      expect(GD.dryRunText(adjusted, { knob: 'points.max', pinned: true })).toContain('restore it from 150k to the configured value');
      expect(GD.dryRunText(adjusted, { knob: 'points.max', pinned: false }).includes('restore')).toBe(false);
    });
  });

  describe('diagnostics.guard.panel', () => {
    const DOC = { level: 'soft', mode: 'auto', advisories: [{ id: 'a1', severity: 'info', title: 'Info one', actions: [{ id: 'pause', label: 'Pause it', endpoint: 'POST /api/guard/actions/pause', payload: { feature: 'background' } }] }],
      knobs: [{ id: 'points.max', label: 'Points', value: '150k', position: 1, steps: 2, adjusted: true, pinned: false, min_level: 'high' }], adjustments: [], events: [], resolved: [] };
    /** @param {any} [o] */
    const fake = (o = {}) => {
      /** @type {any[]} */ const sent = [];
      const client = { mode: 'api', async _send(/** @type {string} */ method, /** @type {string} */ path, /** @type {any} */ _q, /** @type {any} */ body) {
        sent.push({ method, path, body });
        if (method === 'GET') { if (o.getFails) throw Object.assign(new Error('nope'), { status: 404 }); return DOC; }
        if (o.previewFails && body.dry_run) throw new Error('boom');
        return { action: path.split('/').pop(), dry_run: body.dry_run, mode: body.mode, knob: { id: body.knob, adjusted: true, pinned: false, value: '150k' }, paused: {} };
      } };
      return { sent, ctx: { client, bus: { emit() {} } } };
    };
    const tick = () => new Promise((r) => setTimeout(r, 10));
    /** @param {HTMLElement} host @param {string} t */
    const btn = (host, t) => /** @type {HTMLElement} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === t));
    it('renders without any POST; preview sends dry_run true, Confirm false, Cancel nothing', async () => {
      const { sent, ctx } = fake();
      const host = document.createElement('div');
      const p = GD.createGuardPanel(host, /** @type {any} */ (ctx));
      await p.load();
      expect(sent.filter((s) => s.method === 'POST').length).toBe(0);
      expect(host.querySelector('.diag-row.st-warn')).toBe(null);   // info advisory is neutral
      btn(host, 'Pin').click();
      await tick();
      expect(sent.filter((s) => s.method === 'POST').map((s) => [s.path, s.body.knob, s.body.pinned, s.body.dry_run])).toEqual([['/api/guard/pin', 'points.max', true, true]]);
      expect(host.textContent).toContain('restore it from 150k');
      btn(host, 'Cancel').click();
      expect(sent.filter((s) => s.method === 'POST').length).toBe(1);
      btn(host, 'Pause it').click();
      await tick();
      const last = sent[sent.length - 1];
      expect([last.path, last.body.feature, last.body.dry_run]).toEqual(['/api/guard/actions/pause', 'background', true]);
      btn(host, 'Confirm: Pause it').click();
      await tick();
      const posts = sent.filter((s) => s.method === 'POST');
      expect(posts[posts.length - 1].body.dry_run).toBe(false);
      expect(posts.length).toBe(3);
    });
    it('failed GET hides the section; failed mode preview shows its text; same mode clears', async () => {
      const bad = fake({ getFails: true });
      const host = document.createElement('div');
      await GD.createGuardPanel(host, /** @type {any} */ (bad.ctx)).load();
      expect(host.children.length).toBe(0);
      const { ctx } = fake({ previewFails: true });
      const host2 = document.createElement('div');
      const p = GD.createGuardPanel(host2, /** @type {any} */ (ctx));
      await p.load();
      const sel = /** @type {HTMLSelectElement} */ (host2.querySelector('select'));
      sel.value = 'advise';
      sel.onchange?.(new Event('change'));
      await tick();
      expect(host2.textContent).toContain('preview failed: boom');
      expect(btn(host2, 'Confirm: mode advise')).toBe(undefined);
      const sel2 = /** @type {HTMLSelectElement} */ (host2.querySelector('select'));
      sel2.value = 'auto';
      sel2.onchange?.(new Event('change'));
      expect(host2.textContent.includes('preview failed')).toBe(false);
    });
    it('only the latest guard response is applied', async () => {
      /** @type {any[]} */ const waiting = [];
      const client = { mode: 'api', _send: () => new Promise((res) => waiting.push(res)) };
      const host = document.createElement('div');
      const p = GD.createGuardPanel(host, /** @type {any} */ ({ client, bus: { emit() {} } }));
      const a = p.load(); const b = p.load();
      waiting[1]({ ...DOC, level: 'shed' });
      waiting[0]({ ...DOC, level: 'ok' });
      await Promise.all([a, b]);
      expect(host.textContent).toContain('SHED');
    });
  });

  describe('health.predictors', () => {
    it('client advisories from monitor state', () => {
      const m = new M.ClientMonitor({ PerformanceObserver: null, now: () => 1000 });
      for (let i = 0; i < 12; i++) m.onLongTask(120);
      m.timeouts = 3;
      const p = new H.HealthPoller();
      p.record(false); p.record(false); p.record(false);
      const ids = H.predictClient({ monitor: m, poller: p, glLost: true, drawnPoints: 400000 }).map((a) => a.id);
      expect(ids).toEqual(['client:backend-unreachable', 'client:longtasks', 'client:timeouts', 'client:webgl-lost']);
      const un = H.predictClient({ monitor: m, poller: p })[0];
      expect(un.severity).toBe('critical');
      expect(un.actions.map((/** @type {any} */ a) => a.id)).toEqual(['retry-health', 'open-diagnostics', 'show-restart']);
      const lt = H.predictClient({ monitor: m, drawnPoints: 400000 }).find((a) => a.id === 'client:longtasks');
      expect(lt.actions[0].effect).toContain('160k');
    });
  });

  describe('health.local adjustments', () => {
    it('auto applies, keeps under pressure, restores later; advise only suggests', () => {
      let now = 0;
      const a = new H.LocalAdjuster({ now: () => now, restoreAfterMs: 60000 });
      const req = { key: 'player.lidar.max_points', what: 'lidar points drawn', from: 400000, to: 160000, why: 'janky', revert_condition: 'calm 60 s' };
      a.configure('advise');
      expect(a.propose(req)).toBeNull();
      expect(a.value('player.lidar.max_points', 400000)).toBe(400000);
      expect(a.propose(req, true).to).toBe(160000);          // the user clicked "Lower drawn points"
      a.restore('player.lidar.max_points', 'test');
      a.configure('auto');
      const ev = a.propose(req);
      expect(ev.state).toBe('active');
      expect(a.value('player.lidar.max_points', 400000)).toBe(160000);
      expect(a.trayItems()[0].actions.map((/** @type {any} */ x) => x.id)).toEqual(['local-pin', 'local-never', 'local-undo']);
      now = 30000; a.pressure('player.lidar.max_points');
      now = 80000;
      expect(a.tick()).toEqual([]);
      now = 95000;
      expect(a.tick()).toEqual(['player.lidar.max_points']);
      expect(a.value('player.lidar.max_points', 400000)).toBe(400000);
      expect(a.events.map((e) => e.state)).toEqual(['active', 'restored', 'active', 'restored']);
    });
    it('pin, never and undo', () => {
      let now = 0;
      const a = new H.LocalAdjuster({ now: () => now, restoreAfterMs: 1000 });
      const req = { key: 'k', what: 'w', from: 10, to: 5, why: 'y', revert_condition: 'r' };
      a.propose(req);
      a.pin('k');
      now = 5000;
      expect(a.tick()).toEqual([]);                           // pinned: kept
      expect(a.value('k', 10)).toBe(5);
      a.undo('k', 60000);
      expect(a.value('k', 10)).toBe(10);
      expect(a.propose(req)).toBeNull();                       // suppressed after undo
      now = 70000;
      expect(a.propose(req).to).toBe(5);
      a.never('k');
      expect(a.value('k', 10)).toBe(10);
      expect(a.propose(req)).toBeNull();
      a.configure('auto', []);
      expect(a.propose(req).to).toBe(5);
      a.configure('advise');
      expect(a.active.size).toBe(0);                           // switching to advise restores everything
    });
  });

  describe('diagnostics.tab', () => {
    it('groups checks in order, failures first', () => {
      const g = DG.groupChecks([{ group: 'runs', status: 'ok', id: 'a' }, { group: 'backend', status: 'ok', id: 'b' }, { group: 'runs', status: 'fail', id: 'c' }, { group: 'zzz', status: 'warn', id: 'd' }]);
      expect(g.map((x) => x.id)).toEqual(['backend', 'runs', 'zzz']);
      expect(g[1].status).toBe('fail');
      expect(g[1].rows[0].id).toBe('c');
    });
    it('long operation: progress and Cancel aborts', async () => {
      const host = document.createElement('div');
      let sawAbort = false;
      const op = longOp(host, 'test', (signal, progress) => new Promise((_res, rej) => {
        progress(1, 4, 'step');
        signal.addEventListener('abort', () => { sawAbort = true; rej(new DOMException('Aborted', 'AbortError')); });
      }));
      expect(host.querySelector('.longop')).toBeTruthy();
      expect(/** @type {HTMLElement} */ (host.querySelector('.longop .mono')).textContent).toContain('1 / 4');
      /** @type {HTMLButtonElement} */ (host.querySelector('.longop button')).click();
      await expect(op.done).toReject('AbortError');
      expect(sawAbort).toBe(true);
      expect(host.querySelector('.longop')).toBeNull();
    });
  });

  describe('stages', () => {
    it('parses Server-Timing: several metrics, quoted desc with commas / semicolons, missing dur', () => {
      const m = ST.parseServerTiming('ssd_read;dur=12.4;desc="3 files, 41 MB; cold", derive;dur=38.0, queue_wait;dur=0, gpu_h2d;desc=x, bad name;dur=1');
      expect(m.map((x) => x.name)).toEqual(['ssd_read', 'derive', 'queue_wait', 'gpu_h2d']);
      expect(m[0].dur).toBe(12.4);
      expect(m[0].desc).toBe('3 files, 41 MB; cold');
      expect(m[3].dur).toBe(0);
      expect(m[3].desc).toBe('x');
      expect(ST.parseServerTiming(null)).toEqual([]);
      expect(ST.parseServerTiming('')).toEqual([]);
    });
    it('client network / transfer; missing header leaves the client stages only', () => {
      const r = ST.requestStages(ST.parseServerTiming('nvme_read;dur=10, derive;dur=30'), 55, 7);
      expect(ST.sumStages(r)).toEqual({ nvme_read: 10, derive: 30, network: 15, transfer: 7 });
      expect(ST.sumStages(ST.requestStages([], 20, 5))).toEqual({ network: 20, transfer: 5 });
    });
    it('aggregates the requests of a frame; bottleneck; families; text', () => {
      let now = 0;
      const t = new P.LoadTracker({ now: () => now });
      t.onStart({ id: 1, cls: 'data' }); t.onStart({ id: 2, cls: 'data' });
      now = 80;
      t.onDone({ id: 1, bytes: 10, stages: ST.requestStages(ST.parseServerTiming('nvme_read;dur=12, derive;dur=38'), 60, 4) });
      t.onDone({ id: 2, bytes: 10, stages: ST.requestStages([], 9, 1) });
      t.addStage('render', 14);
      expect(t.stages).toEqual({ nvme_read: 12, derive: 38, network: 10, transfer: 4, render: 14 });   // concurrent: longest
      const b = ST.bottleneck(t.stages);
      expect(b.name).toBe('derive');
      expect(b.family).toBe('cpu');
      expect(t.last.bottleneck.name).toBe('derive');
      expect(ST.familyTotals(t.stages)).toEqual({ storage: 12, cpu: 38, network: 14, render: 14 });
      expect(ST.stageText(t.stages, { max: 3 })).toBe('derive 38 ms · render 14 ms · NVMe 12 ms');
      t.addStage('render', 6);
      t.addStage('client_decode', 5); t.addStage('client_decode', 9);
      expect([t.stages.render, t.stages.client_decode]).toEqual([20, 9]);
      expect(ST.stageText({ nvme_read: 12 }, { emoji: true })).toBe('💾 NVMe 12 ms');
      expect(ST.bottleneck({})).toBeNull();
      expect(t.last.detail.length).toBe(2);
    });
    it('per frame: the Sensor Player requests of the current frame add up, read-ahead stays apart', () => {
      expect(P.frameKeyOf('/api/x/player/runs/real%20run/frames/seq_1/7/points')).toBe('real run/seq_1/7');
      expect(P.frameKeyOf('/api/runs/r/frames/s/12')).toBe('r/s/12');
      expect(P.frameKeyOf('/api/runs/r/frames/s/12/tensors')).toBe('r/s/12');
      expect(P.frameKeyOf('/api/x/player/runs/r/frames/s/3/stats/hist')).toBe('r/s/3');
      expect(P.frameKeyOf('/api/x/player/runs/r/sensors')).toBeNull();
      expect(P.frameKeyOf('/api/runs/r/frames/s/12x')).toBeNull();
      expect(P.frameKeyOf('/artifacts/r/images/s/000007/tv_front.jpeg')).toBe('r/s/7');   // camera image of frame 7
      expect(P.frameKeyOf('/artifacts/r/other/s/000007/x.png')).toBeNull();
      let now = 0;
      const t = new P.LoadTracker({ now: () => now });
      const srv = (/** @type {string} */ h, /** @type {number} */ head, /** @type {number} */ body) => ST.requestStages(ST.parseServerTiming(h), head, body);
      const pts = (/** @type {number} */ i) => `/api/x/player/runs/r/frames/s/${i}/points`;
      t.setFrame(P.frameKey('r', 's', 7));
      // burst 1: the core frame load (frame JSON)
      t.onStart({ id: 1, cls: 'data', path: '/api/runs/r/frames/s/7' });
      now = 20;
      t.onDone({ id: 1, path: '/api/runs/r/frames/s/7', bytes: 10, stages: srv('ram_hit;dur=2', 5, 1) });
      // burst 2: the player's lidar + radar points of frame 7 (concurrent) and the read-ahead of frame 8
      t.onStart({ id: 2, cls: 'data', path: pts(7) });
      t.onStart({ id: 3, cls: 'data', path: pts(7) });
      t.onStart({ id: 4, cls: 'data', path: pts(8) });
      now = 400;
      t.onDone({ id: 2, path: pts(7), bytes: 10, stages: srv('ssd_read;dur=120, derive;dur=385', 520, 10) });
      t.onDone({ id: 3, path: pts(7), bytes: 10, stages: srv('ssd_read;dur=40, derive;dur=60', 110, 2) });
      expect(t.currentActive()).toBe(false);                  // only the read-ahead is still running
      expect(t.active()).toBe(true);
      t.onDone({ id: 4, path: pts(8), bytes: 10, stages: srv('ssd_read;dur=90, derive;dur=300', 400, 3) });
      // burst 3: stats / boxes of frame 7 after the first draw
      t.onStart({ id: 5, cls: 'data', path: '/api/x/player/runs/r/frames/s/7/stats/hist' });
      t.onDone({ id: 5, path: '/api/x/player/runs/r/frames/s/7/stats/hist', bytes: 1, stages: srv('derive;dur=15', 20, 1) });
      const f = t.frameStages();
      expect(f).toEqual({ ram_hit: 2, network: 3 + 15 + 5, transfer: 1 + 10 + 1, ssd_read: 120, derive: 385 + 15 });
      expect(ST.bottleneck(f).name).toBe('derive');
      expect(t.aheadStages).toEqual({ ssd_read: 90, derive: 300, network: 10, transfer: 3 });   // labelled apart
      expect(t.aheadCount).toBe(1);
      expect(t.state().frameBottleneck.name).toBe('derive');
      expect(t.state().detail.length).toBe(4);                // every request of the frame, not only the last burst
      // a request of frame 7 that finishes after the switch to frame 8 counts nowhere
      t.onStart({ id: 6, cls: 'data', path: '/api/x/player/runs/r/frames/s/7/boxes' });
      t.setFrame(P.frameKey('r', 's', 8));
      t.onDone({ id: 6, path: '/api/x/player/runs/r/frames/s/7/boxes', bytes: 1, stages: srv('derive;dur=999', 1000, 1) });
      expect(t.frameStages()).toEqual({});
      expect(t.aheadStages).toEqual({});
    });
    it('the bar records a frame once its own player requests are done, read-ahead apart', () => {
      const bus = createEmitter();
      const store = createStore({});
      store.set({ run: 'rr', seq: 's', frame: 3 });
      const host = document.createElement('div');
      const pb = new ProgressBar(host, { bus, store, enabled: () => false });
      const n0 = ST.stageHistory.items.length;
      const srv = (/** @type {string} */ h) => ST.requestStages(ST.parseServerTiming(h), 50, 1);
      const p = (/** @type {number} */ i, /** @type {string} */ what) => `/api/x/player/runs/rr/frames/s/${i}/${what}`;
      try {
        C.netEvents.emit('start', { id: 9001, cls: 'data', path: p(3, 'points') });
        C.netEvents.emit('done', { id: 9001, path: p(3, 'points'), bytes: 5, stages: srv('ssd_read;dur=30') });
        C.netEvents.emit('start', { id: 9002, cls: 'data', path: p(3, 'stats') });
        C.netEvents.emit('start', { id: 9003, cls: 'data', path: p(4, 'points') });
        bus.emit('frame-rendered', { tab: 'player', run: 'rr', seq: 's', index: 3 });
        expect(ST.stageHistory.items.length).toBe(n0);          // stats of frame 3 still running: not yet
        C.netEvents.emit('done', { id: 9002, path: p(3, 'stats'), bytes: 5, stages: srv('derive;dur=40') });
        expect(ST.stageHistory.items.length).toBe(n0 + 1);      // read-ahead (frame 4) does not hold it back
        const it0 = ST.stageHistory.items[ST.stageHistory.items.length - 1];
        expect(it0.run).toBe('rr');
        expect([it0.stages.ssd_read, it0.stages.derive, it0.bottleneck]).toEqual([30, 40, 'derive']);
        C.netEvents.emit('done', { id: 9003, path: p(4, 'points'), bytes: 5, stages: srv('derive;dur=70') });
        expect(pb.tracker.aheadStages.derive).toBe(70);
        expect(pb.tracker.frameStages().derive).toBe(40);
        expect(ST.stageHistory.summary().rr.stages.derive.p50).toBe(40);
      } finally {
        pb.destroy();
        ST.stageHistory.items = ST.stageHistory.items.filter((/** @type {any} */ x) => x.run !== 'rr');
      }
    });
    it('history per run: p50 / p95 and the most frequent bottleneck', () => {
      const h = new ST.StageHistory(10);
      for (let i = 0; i < 4; i++) h.push('real', { ssd_read: 100 + i, render: 10 });
      h.push('real', { ssd_read: 5, render: 50 });
      h.push('synth', { derive: 3 }, { ssd_read: 7 });
      const s = h.summary();
      expect(s.synth.ahead.ssd_read.p50).toBe(7);
      expect("ssd_read" in s.synth.stages).toBe(false);        // read-ahead never in the frame's stages
      expect(s.real.ahead).toEqual({});
      expect(s.real.frames).toBe(5);
      expect(s.real.bottleneck).toBe('ssd_read');
      expect(s.real.bottleneck_share).toBeCloseTo(0.8, 1e-9);
      expect(s.real.stages.ssd_read.p50).toBe(101);
      expect(s.synth.bottleneck).toBe('derive');
      for (let i = 0; i < 20; i++) h.push('x', {});
      expect(h.items.length).toBe(10);
    });
    it('the API client attaches stages to each request', async () => {
      const c = new C.ApiClient({ base: 'http://x', fetchImpl: /** @type {any} */ (async () => resp(200, { ok: 1 }, { 'Server-Timing': 'ram_hit;dur=1.5, compute;dur=4' })) });
      /** @type {any[]} */ const done = [];
      const off = C.netEvents.on('done', (/** @type {any} */ e) => done.push(e));
      await c._send('GET', '/api/runs', undefined, undefined, 'json');
      off();
      const names = done[0].stages.map((/** @type {any} */ x) => x.name);
      expect(names).toEqual(['ram_hit', 'compute', 'network', 'transfer']);
    });
  });
}
