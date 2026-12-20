// @ts-check
/**
 * Background jobs of sequence-wide results (W32; backend gtdebug_backend/jobs, contract in jobs/http.py).
 *
 * A job-backed route (run summary, tracks, FP signatures / clusters, POST insights/run) answers 200 with the result
 * when it is ready, else 202 `{status: 'pending', job: {id, kind, state, progress: {done, total, sequences_done,
 * sequences_total, ...}, eta_s, status_url, cancel_url}}`. `withJobs(send, o)` hides that from callers: on a 202 it
 * polls `GET status_url` (0.5 s, backing off to 2 s) until the job is final, then repeats the original request
 * (served from RAM now). Every status is published to `onJobUpdate` listeners (the page-wide jobs tray,
 * components/JobsTray.js) and to the caller's `onProgress`. Aborting the caller's signal stops the polling; the job
 * keeps running on the server unless `cancelOnAbort` (an explicit Cancel) asks to cancel it.
 * Pure logic with injectable fetch / sleep / clock: tests/frontend/test_jobs.js.
 */

export const JOB_FINAL = ['done', 'failed', 'cancelled'];
/** Original request repeated at most this often per call (a fresh 202 after a finished job, e.g. signatures then clusters). */
export const MAX_ROUNDS = 6;

export class JobError extends Error {
  /** @param {string} message @param {any} job @param {string} code */
  constructor(message, job, code) {
    super(message);
    this.name = 'JobError';
    this.job = job;
    this.code = code;
    this.status = code === 'job_cancelled' ? 409 : 500;
  }
}

/** @param {number} status @param {any} body */
export function isJobPending(status, body) {
  return status === 202 && !!body && body.status === 'pending' && !!body.job && typeof body.job.id === 'string';
}

/** Fraction done in [0, 1], or null when the total is unknown. @param {any} job */
export function jobFraction(job) {
  const p = job && job.progress;
  if (!p || !p.total) return null;
  return Math.max(0, Math.min(1, p.done / p.total));
}

const KIND_LABEL = /** @type {Record<string, string>} */ ({
  summary: 'Run summary', tracks: 'Tracks', signatures: 'FP signatures', fp_clusters: 'FP clusters', studies: 'Studies',
  aeb: 'AEB surrogate report', aeb_screen: 'AEB surrogate screening', radar_attrs: 'Radar attribute analysis',
  negative_effects: 'Regression check',
  refpoints: 'Reference points',
});

/** Short label of a job ("FP signatures · run_x"). @param {any} job */
export function jobLabel(job) {
  const k = KIND_LABEL[job && job.kind] || (job && job.kind) || 'job';
  return job && job.run ? `${k} · ${job.run}` : k;
}

/** One line of progress text. @param {any} job */
export function jobProgressText(job) {
  if (!job) return '';
  const p = job.progress || {};
  if (job.state === 'queued') return 'queued (waiting for a free job slot)';
  const parts = [];
  if (p.total) parts.push(`${p.done} / ${p.total} chunks`);
  if (p.sequences_total > 1) parts.push(`${p.sequences_done} / ${p.sequences_total} sequences`);
  if (p.resumed) parts.push(`${p.resumed} resumed`);
  if (p.paused) parts.push(`paused (${p.paused})`);
  if (job.eta_s !== null && job.eta_s !== undefined && job.state === 'running') parts.push(`~${Math.ceil(job.eta_s)} s left`);
  if (job.state !== 'running') parts.push(job.state);
  return parts.join(' · ');
}

// ------------------------------------------------------------------ page-wide job updates (jobs tray)

/** @typedef {{cancel?: () => Promise<any>, detached?: boolean}} JobUpdateInfo */
/** @type {Set<(job: any, info: JobUpdateInfo) => void>} */
const listeners = new Set();

/** Subscribe to every job status the page sees. @param {(job: any, info: JobUpdateInfo) => void} fn @returns {() => void} */
export function onJobUpdate(fn) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

/** @param {any} job @param {JobUpdateInfo} info */
export function emitJob(job, info) {
  for (const fn of Array.from(listeners)) {
    try { fn(job, info); } catch (e) { console.error('job listener', e); }
  }
}

/** @param {number} ms @param {AbortSignal} [signal] */
function sleepAbortable(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(new DOMException('Aborted', 'AbortError')); return; }
    const t = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => { clearTimeout(t); reject(new DOMException('Aborted', 'AbortError')); }, { once: true });
  });
}

/**
 * @typedef {Object} JobOpts
 * @property {(url: string, signal?: AbortSignal) => Promise<any>} getStatus GET a job status (url = status_url)
 * @property {(url: string) => Promise<any>} [cancel] POST the cancel_url
 * @property {AbortSignal} [signal]
 * @property {(job: any) => void} [onProgress]
 * @property {boolean} [cancelOnAbort] abort = cancel the job on the server too
 * @property {(ms: number, signal?: AbortSignal) => Promise<void>} [sleep]
 * @property {number} [intervalMs] first poll interval (default 500)
 * @property {number} [maxIntervalMs] (default 2000)
 * @property {number} [timeoutMs] give up polling after this long (default 6 h; the job keeps running)
 * @property {() => number} [now]
 */

/**
 * Poll a job until it is final. Resolves with the final status when done; rejects with JobError when it failed or
 * was cancelled, with AbortError when the signal aborts.
 * @param {any} job the `job` of a 202 answer @param {JobOpts} o
 */
export async function awaitJob(job, o) {
  const sleep = o.sleep || sleepAbortable;
  const now = o.now || (() => Date.now());
  const t0 = now();
  let interval = o.intervalMs ?? 500;
  const maxInterval = o.maxIntervalMs ?? 2000;
  const timeout = o.timeoutMs ?? 6 * 3600 * 1000;
  const info = { cancel: o.cancel && job.cancel_url ? () => /** @type {any} */ (o.cancel)(job.cancel_url) : undefined };
  let cur = job;
  const publish = (/** @type {any} */ j, /** @type {boolean} */ detached = false) => {
    emitJob(j, { ...info, detached });
    if (!detached) o.onProgress?.(j);
  };
  publish(cur);
  try {
    while (!JOB_FINAL.includes(cur.state)) {
      if (now() - t0 > timeout) throw new JobError(`gave up waiting for ${jobLabel(cur)} after ${Math.round(timeout / 1000)} s`, cur, 'job_timeout');
      await sleep(interval, o.signal);
      interval = Math.min(maxInterval, Math.round(interval * 1.5));
      cur = await o.getStatus(cur.status_url || job.status_url, o.signal);
      publish(cur);
    }
  } catch (err) {
    const e = /** @type {any} */ (err);
    if (e && e.name === 'AbortError') {
      if (o.cancelOnAbort && info.cancel) info.cancel().catch(() => {});
      publish(cur, true);
    }
    throw err;
  }
  if (cur.state === 'failed') throw new JobError(`${jobLabel(cur)} failed: ${cur.error || 'unknown error'}`, cur, 'job_failed');
  if (cur.state === 'cancelled') throw new JobError(`${jobLabel(cur)} was cancelled${cur.cancel_reason ? ` (${cur.cancel_reason})` : ''}`, cur, 'job_cancelled');
  return cur;
}

/**
 * Send a request; while it answers 202 + a pending job, wait for the job and send it again.
 * @param {() => Promise<{status: number, body: any}>} send one attempt of the original request
 * @param {JobOpts & {maxRounds?: number}} o
 * @returns {Promise<any>} the body of the final (non-202) answer
 */
export async function withJobs(send, o) {
  const max = o.maxRounds ?? MAX_ROUNDS;
  for (let round = 0; ; round++) {
    const r = await send();
    if (!isJobPending(r.status, r.body)) return r.body;
    if (round >= max) throw new JobError(`still pending after ${max} rounds: ${jobLabel(r.body.job)}`, r.body.job, 'job_rounds');
    await awaitJob(r.body.job, o);
  }
}

/**
 * getStatus / cancel over a plain fetch (used by the extension clients; ApiClient uses its own request path).
 * @param {(url: string, init?: any) => Promise<any>} fetchImpl @param {string} base backend origin ('' = same origin)
 */
export function fetchJobOps(fetchImpl, base) {
  const b = (base || '').replace(/\/+$/, '');
  /** @param {string} method @param {string} url @param {AbortSignal} [signal] */
  const call = async (method, url, signal) => {
    const res = await fetchImpl(`${b}${url}`, { method, signal });
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) {
      const msg = data && data.error ? data.error.message : `${res.status} ${res.statusText || ''}`.trim();
      const err = new JobError(`job status: ${msg}`, null, data && data.error ? data.error.code : 'job_status');
      err.status = res.status;
      throw err;
    }
    return data;
  };
  return {
    getStatus: (/** @type {string} */ url, /** @type {AbortSignal | undefined} */ signal) => call('GET', url, signal),
    cancel: (/** @type {string} */ url) => call('POST', url),
  };
}
