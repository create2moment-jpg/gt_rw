// @ts-check
/** Background jobs (W32, api/jobs.js): 202 detection, progress text, polling until done, failure / cancel / abort,
 * repeat of the original request, and the ApiClient / extension-client integration (a 202 is never cached). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const J = await import(base + 'js/api/jobs.js');
  const { ApiClient, routeClass } = await import(base + 'js/api/client.js');
  const { ExplainApi } = await import(base + 'js/tabs/ext/explain_api.js');

  const noSleep = async () => {};
  /** @param {string} state @param {number} done @param {Record<string, any>} [extra] */
  const job = (state, done, extra = {}) => ({ id: 'j1', kind: 'summary', run: 'r', state, error: null, eta_s: 3,
    progress: { done, total: 4, sequences_done: done >= 2 ? 1 : 0, sequences_total: 2, resumed: 0, paused: null },
    status_url: '/api/x/jobs/j1', cancel_url: '/api/x/jobs/j1/cancel', ...extra });
  /** @param {number} status @param {any} body */
  const resp = (status, body) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  /** @param {any} j */
  const pending = (j) => ({ status: 'pending', job: j });

  describe('jobs: helpers', () => {
    it('detects a pending 202 only', () => {
      expect(J.isJobPending(202, pending(job('running', 0)))).toBe(true);
      expect(J.isJobPending(200, pending(job('running', 0)))).toBe(false);
      expect(J.isJobPending(202, { accepted: true })).toBe(false);
      expect(J.isJobPending(202, null)).toBe(false);
    });
    it('progress text, fraction and label', () => {
      expect(J.jobProgressText(job('running', 2))).toBe('2 / 4 chunks · 1 / 2 sequences · ~3 s left');
      expect(J.jobProgressText(job('queued', 0))).toContain('queued');
      expect(J.jobFraction(job('running', 1))).toBe(0.25);
      expect(J.jobFraction({ progress: { done: 0, total: 0 } })).toBeNull();
      expect(J.jobLabel(job('running', 0))).toBe('Run summary · r');
    });
    it('job status polls are light requests', () => {
      expect(routeClass('/api/x/jobs/j1')).toBe('light');
      expect(routeClass('/api/x/jobs/j1/cancel', 'POST')).toBe('light');
      expect(routeClass('/api/runs/r/summary')).toBe('data');
    });
  });

  describe('jobs: awaitJob / withJobs', () => {
    it('polls until done, reports progress and publishes updates', async () => {
      const states = [job('running', 1), job('running', 3), job('done', 4)];
      /** @type {string[]} */ const urls = [];
      /** @type {number[]} */ const seen = [];
      /** @type {string[]} */ const published = [];
      const off = J.onJobUpdate((j) => { published.push(j.state); });
      const fin = await J.awaitJob(job('queued', 0), {
        getStatus: async (u) => { urls.push(u); return /** @type {any} */ (states.shift()); },
        sleep: noSleep, onProgress: (j) => { seen.push(j.progress.done); },
      });
      off();
      expect(fin.state).toBe('done');
      expect(urls).toEqual(['/api/x/jobs/j1', '/api/x/jobs/j1', '/api/x/jobs/j1']);
      expect(seen).toEqual([0, 1, 3, 4]);
      expect(published).toEqual(['queued', 'running', 'running', 'done']);
    });
    it('backs off the poll interval up to the maximum', async () => {
      /** @type {number[]} */ const waits = [];
      const states = [job('running', 1), job('running', 2), job('running', 3), job('done', 4)];
      await J.awaitJob(job('running', 0), {
        getStatus: async () => states.shift(), sleep: async (ms) => { waits.push(ms); }, intervalMs: 500, maxIntervalMs: 1000,
      });
      expect(waits).toEqual([500, 750, 1000, 1000]);
    });
    it('failed and cancelled jobs reject with JobError', async () => {
      /** @type {any} */ let err = null;
      try { await J.awaitJob(job('running', 0), { getStatus: async () => job('failed', 1, { error: 'boom' }), sleep: noSleep }); } catch (e) { err = e; }
      expect(err.code).toBe('job_failed');
      expect(err.message).toContain('boom');
      err = null;
      try { await J.awaitJob(job('running', 0), { getStatus: async () => job('cancelled', 1), sleep: noSleep }); } catch (e) { err = e; }
      expect(err.code).toBe('job_cancelled');
    });
    it('abort stops polling; cancelOnAbort also cancels the job on the server', async () => {
      const ctl = new AbortController();
      /** @type {string[]} */ const cancelled = [];
      /** @type {any[]} */ const infos = [];
      const off = J.onJobUpdate((_j, info) => { infos.push(info); });
      const p = J.awaitJob(job('running', 0), {
        getStatus: async () => { ctl.abort(); return job('running', 1); },
        cancel: async (u) => { cancelled.push(u); }, signal: ctl.signal, cancelOnAbort: true,
        sleep: (_ms, s) => (s && s.aborted ? Promise.reject(new DOMException('Aborted', 'AbortError')) : Promise.resolve()),
      });
      await expect(p).toReject('AbortError');
      off();
      expect(cancelled).toEqual(['/api/x/jobs/j1/cancel']);
      expect(infos[infos.length - 1].detached).toBe(true);
    });
    it('withJobs repeats the request after the job is done', async () => {
      const answers = [{ status: 202, body: pending(job('running', 0)) }, { status: 200, body: { ok: 1 } }];
      let sends = 0;
      const v = await J.withJobs(async () => { sends++; return /** @type {any} */ (answers.shift()); },
        { getStatus: async () => job('done', 4), sleep: noSleep });
      expect(v).toEqual({ ok: 1 });
      expect(sends).toBe(2);
    });
    it('withJobs gives up after maxRounds', async () => {
      const r = { status: 202, body: pending(job('running', 0)) };
      await expect(J.withJobs(async () => r, { getStatus: async () => job('done', 4), sleep: noSleep, maxRounds: 2 })).toReject('JobError');
    });
  });

  describe('jobs: client integration', () => {
    it('ApiClient: 202 -> polls the job -> repeats -> caches only the result', async () => {
      /** @type {string[]} */ const calls = [];
      let summaryCalls = 0;
      const fetchImpl = /** @type {any} */ (async (/** @type {string} */ u) => {
        calls.push(String(u));
        if (String(u).includes('/api/x/jobs/j1')) return resp(200, job('done', 4));
        summaryCalls++;
        return summaryCalls === 1 ? resp(202, pending(job('running', 0))) : resp(200, { run_id: 'r', totals: { frames: 32 } });
      });
      const c = new ApiClient({ base: 'http://x', fetchImpl });
      c.jobPollMs = 1;
      /** @type {number[]} */ const prog = [];
      const s = await c.summary('r', { score_thr: 0.3 }, { onJob: (j) => { prog.push(j.progress.done); } });
      expect(s.totals.frames).toBe(32);
      expect(prog).toEqual([0, 4]);
      expect(calls.filter((u) => u.includes('/summary')).length).toBe(2);
      expect(calls.includes('http://x/api/x/jobs/j1')).toBe(true);
      const again = await c.summary('r', { score_thr: 0.3 });
      expect(again).toBe(s);                                         // cached result, no new request
      expect(calls.filter((u) => u.includes('/summary')).length).toBe(2);
    });
    it('ApiClient: a failed job rejects the request', async () => {
      const fetchImpl = /** @type {any} */ (async (/** @type {string} */ u) => (String(u).includes('/api/x/jobs/')
        ? resp(200, job('failed', 1, { error: 'broken bundle' })) : resp(202, pending(job('running', 0)))));
      const c = new ApiClient({ base: 'http://x', fetchImpl });
      c.jobPollMs = 1;
      /** @type {any} */ let err = null;
      try { await c.tracks('r', 's', {}); } catch (e) { err = e; }
      expect(err.code).toBe('job_failed');
      expect(err.message).toContain('broken bundle');
    });
    it('ExplainApi: signatures through a 202', async () => {
      let n = 0;
      const fetchImpl = /** @type {any} */ (async (/** @type {string} */ u) => {
        if (String(u).includes('/api/x/jobs/')) return resp(200, job('done', 4, { kind: 'signatures' }));
        n++;
        return n === 1 ? resp(202, pending(job('running', 0, { kind: 'signatures' }))) : resp(200, { n: 7, signatures: [] });
      });
      const api = new ExplainApi('http://x', fetchImpl);
      const r = await api.signatures('r', {}, { onJob: () => {} });
      expect(r.n).toBe(7);
      expect(n).toBe(2);
    });
  });
}
