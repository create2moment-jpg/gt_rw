// @ts-check
/**
 * Workbench API client (schemas/README.md, "Workbench HTTP API").
 *  - JSON and binary GETs with an LRU response cache and in-flight de-duplication.
 *  - Request cancellation: pass an AbortSignal, or use `channel(name)` which aborts the previous
 *    request on the same channel (e.g. the frame being scrubbed). A shared in-flight request is
 *    only aborted when every waiter has gone.
 *  - Mock mode (`?mock=1`, file:// pages, or a page not served over http whose backend is unreachable):
 *    requests are answered by js/api/mock.js through the same cache/cancellation path. A page served by the
 *    backend (also through an SSH tunnel on any local port) never falls back to mock or to another origin.
 */
import { LRU } from '../core/util.js';
import { parseServerTiming, requestStages } from '../core/stages.js';
import { awaitJob, isJobPending, JobError, MAX_ROUNDS } from './jobs.js';

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/** Tiny emitter of request lifecycle events (progress bar, page watchdog, diagnostics): start, progress, done, retry. */
class NetEvents {
  constructor() { /** @type {Map<string, Set<Function>>} */ this.map = new Map(); }
  /** @param {string} ev @param {Function} fn */
  on(ev, fn) {
    if (!this.map.has(ev)) this.map.set(ev, new Set());
    /** @type {Set<Function>} */ (this.map.get(ev)).add(fn);
    return () => { this.map.get(ev)?.delete(fn); };
  }
  /** @param {string} ev @param {any} payload */
  emit(ev, payload) {
    for (const fn of Array.from(this.map.get(ev) || [])) {
      try { fn(payload); } catch (e) { console.error('net listener', e); }
    }
  }
}
export const netEvents = new NetEvents();
let reqSeq = 0;
export const MAX_503_RETRIES = 2;

/**
 * Route class for timeouts: light (health, settings, status), job (studies, materialise, exports, self-test, deep
 * diagnostics), data (everything else: frames, points, blobs).
 * @param {string} path @param {string} [method]
 */
export function routeClass(path, method = 'GET') {
  const p = path.split('?')[0];
  if (/^\/api\/(health|settings|guard|hardware|plugins)(\/|$)|^\/api\/diagnostics\/(status|client)$|^\/api\/x\/resources\/status$|^\/api\/x\/jobs(\/|$)/.test(p)) return 'light';
  if (/\/(run|materialize|export|selftest|cohort-eval|forensics|replay)(\/|$)/.test(p) || /^\/api\/diagnostics$/.test(p)) return 'job';
  return method === 'GET' ? 'data' : 'data';
}

/** Delay before a 503 retry: Retry-After seconds (capped at 10 s) or 1 s, 2 s. @param {number | null | undefined} retryAfter @param {number} attempt */
export function retryDelayMs(retryAfter, attempt) {
  if (retryAfter !== null && retryAfter !== undefined && Number.isFinite(retryAfter)) return Math.min(10000, Math.max(250, retryAfter * 1000));
  return 1000 * 2 ** attempt;
}

/** At most `max` 503 retries per `windowMs` across the whole page (no retry storms). */
export class RetryBudget {
  /** @param {number} max @param {number} windowMs @param {() => number} [clock] */
  constructor(max, windowMs, clock) {
    this.max = max; this.windowMs = windowMs; this.clock = clock || (() => Date.now());
    /** @type {number[]} */ this.stamps = [];
  }
  take() {
    const t = this.clock();
    this.stamps = this.stamps.filter((x) => t - x < this.windowMs);
    if (this.stamps.length >= this.max) return false;
    this.stamps.push(t);
    return true;
  }
}

/** @param {number} ms @param {AbortSignal} [signal] */
function sleepAbortable(ms, signal) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => { clearTimeout(t); reject(new DOMException('Aborted', 'AbortError')); }, { once: true });
  });
}

/**
 * Read a response body with byte progress (ReadableStream); falls back to arrayBuffer() / text().
 * @param {any} res @param {(loaded: number) => void} onProgress @returns {Promise<ArrayBuffer>}
 */
export async function readBody(res, onProgress) {
  if (!res.body || typeof res.body.getReader !== 'function') {
    const b = typeof res.arrayBuffer === 'function' ? await res.arrayBuffer()
      : typeof res.text === 'function' ? new TextEncoder().encode(await res.text()).buffer
        : new TextEncoder().encode(JSON.stringify(await res.json())).buffer;
    onProgress(b.byteLength);
    return b;
  }
  const reader = res.body.getReader();
  /** @type {Uint8Array[]} */
  const parts = [];
  let loaded = 0;
  let lastEmit = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.byteLength;
    if (loaded - lastEmit > 65536) { lastEmit = loaded; onProgress(loaded); }
  }
  onProgress(loaded);
  if (parts.length === 1 && parts[0].byteOffset === 0 && parts[0].buffer.byteLength === loaded) return parts[0].buffer;
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.byteLength; }
  return out.buffer;
}

/**
 * fetch() of a static file (camera images) that reports to the progress bar like the API requests.
 * @param {string} url @param {{signal?: AbortSignal, timeoutMs?: number}} [o] @returns {Promise<Blob>}
 */
export async function trackedFetchBlob(url, o = {}) {
  const id = ++reqSeq;
  const t0 = now();
  netEvents.emit('start', { id, path: url, cls: 'data', method: 'GET', t: t0 });
  /** @type {any} */
  const done = { id, path: url, cls: 'data', method: 'GET', ok: false, status: 0, bytes: 0, tier: null, disk: null, timeout: false };
  const ctl = new AbortController();
  const timer = setTimeout(() => { done.timeout = true; ctl.abort(); }, o.timeoutMs ?? 30000);
  o.signal?.addEventListener('abort', () => ctl.abort(), { once: true });
  try {
    const res = await fetch(url, { signal: ctl.signal });
    done.status = res.status;
    done.tier = res.headers.get('X-Source-Tier');
    done.disk = res.headers.get('X-Disk-Class');
    const tHead = now();
    done.serverTiming = parseServerTiming(res.headers.get('Server-Timing'));
    if (!res.ok) throw new ApiError(`${res.status} ${res.statusText}`, res.status, url);
    const total = Number(res.headers.get('Content-Length')) || 0;
    const buf = await readBody(res, (loaded) => netEvents.emit('progress', { id, loaded, total }));
    done.bytes = buf.byteLength;
    done.ok = true;
    done.stages = requestStages(done.serverTiming, tHead - t0, now() - tHead);
    return new Blob([buf], { type: res.headers.get('Content-Type') || 'application/octet-stream' });
  } finally {
    clearTimeout(timer);
    done.ms = now() - t0;
    netEvents.emit('done', done);
  }
}


/** A 202 answer of a job-backed route (api/jobs.js): `_send` waits for the job and repeats the request. */
class JobPending {
  /** @param {any} job */
  constructor(job) { this.job = job; }
}

export class ApiError extends Error {
  /** @param {string} message @param {number} status @param {string} url */
  constructor(message, status, url) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.url = url;
    /** @type {string | null} */
    this.code = null;
  }
}

/**
 * @typedef {Object} RequestOpts
 * @property {AbortSignal} [signal]
 * @property {boolean} [cache] default true for GET
 * @property {'json' | 'binary'} [as]
 * @property {(job: any) => void} [onJob] progress of a background job while a job-backed route computes (api/jobs.js)
 */

/** @param {Record<string, any> | undefined} params */
function toQuery(params) {
  const p = new URLSearchParams();
  if (params) {
    for (const k of Object.keys(params).sort()) {
      const v = params[k];
      if (v === undefined || v === null || v === '') continue;
      p.set(k, String(v));
    }
  }
  return p;
}

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

export class ApiClient {
  /**
   * @param {{base?: string, mock?: import('./mock.js').MockBackend | null, cacheSize?: number, fetchImpl?: typeof fetch}} [opts]
   */
  constructor(opts = {}) {
    this.base = (opts.base ?? '').replace(/\/+$/, '');
    /** @type {import('./mock.js').MockBackend | null} */
    this.mock = opts.mock ?? null;
    /** @type {'api' | 'mock'} */
    this.mode = this.mock ? 'mock' : 'api';
    /** @type {LRU<string, any>} */
    this.cache = new LRU(opts.cacheSize ?? 300);
    /** @type {Map<string, {promise: Promise<any>, controller: AbortController, waiters: number, onJob: Set<(job: any) => void>}>} */
    this.inflight = new Map();
    /** @type {Map<string, AbortController>} */
    this.channels = new Map();
    this.fetchImpl = opts.fetchImpl ?? (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
    /** @type {any} */
    this.health = null;
    /** true when the backend that served this page did not answer /api/health (api mode kept, no mock) */
    this.unreachable = false;
    /** base client timeout in seconds (setting advanced.request_timeout_s; light routes 1/4, jobs x10) */
    this.requestTimeoutS = 30;
    /** page-wide budget of 503 retries */
    this.retryBudget = new RetryBudget(6, 10000);
    /** first poll interval (ms) of a background job a request waits for (api/jobs.js; backs off to 2 s) */
    this.jobPollMs = 500;
  }

  /**
   * Decide api vs mock. `forceMock` -> mock. Otherwise probe /api/health on the configured base (same origin by
   * default). A page served over http(s) or with an explicit `?api=` never falls back to mock or to another origin:
   * over an SSH tunnel / LAN the first answer can be slow, and silently showing synthetic data (or a different local
   * backend on 127.0.0.1:8765) instead of the real one would be wrong. It retries with backoff and then stays in api
   * mode with `unreachable = true`, so failures surface as request errors. Only pages not served over http (tests)
   * try http://127.0.0.1:8765 and then the mock.
   * @param {{forceMock?: boolean, createMock: () => Promise<import('./mock.js').MockBackend>, timeoutMs?: number,
   *   retries?: number, served?: boolean, sleep?: (ms: number) => Promise<void>}} opts
   */
  async init(opts) {
    if (opts.forceMock) {
      this.mock = await opts.createMock();
      this.mode = 'mock';
      return this.mode;
    }
    const served = opts.served ?? (typeof location !== 'undefined' && /^https?:$/.test(location.protocol));
    const pinned = served || Boolean(this.base);
    const candidates = [this.base];
    if (!pinned) candidates.push('http://127.0.0.1:8765');
    const attempts = pinned ? Math.max(1, opts.retries ?? 6) : 1;
    const sleep = opts.sleep ?? ((/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms)));
    for (const base of candidates) for (let attempt = 0; attempt < attempts; attempt++) {
      if (attempt > 0) await sleep(Math.min(500 * 2 ** (attempt - 1), 4000));
      try {
        const ctl = new AbortController();
        const timer = setTimeout(() => ctl.abort(), opts.timeoutMs ?? (pinned ? 5000 : 1500));
        if (!this.fetchImpl) throw new Error('fetch unavailable');
        const res = await this.fetchImpl(`${base}/api/health`, { signal: ctl.signal });
        clearTimeout(timer);
        if (res.ok) {
          const body = await res.json();
          if (body && body.ok) {
            this.base = base;
            this.mode = 'api';
            this.health = body;
            return this.mode;
          }
        }
      } catch {
        /* try next */
      }
    }
    if (pinned) {
      // never substitute synthetic data for the real backend (see above)
      this.mode = 'api';
      this.health = null;
      this.unreachable = true;
      return this.mode;
    }
    this.mock = await opts.createMock();
    this.mode = 'mock';
    return this.mode;
  }

  /**
   * AbortSignal for a named channel; aborts the previous one on the same channel.
   * @param {string} name
   */
  channel(name) {
    const prev = this.channels.get(name);
    if (prev) prev.abort();
    const ctl = new AbortController();
    this.channels.set(name, ctl);
    return ctl.signal;
  }

  /** Drop cached responses whose key starts with `prefix` (all when omitted). @param {string} [prefix] */
  invalidate(prefix) {
    if (!prefix) {
      this.cache.clear();
      return;
    }
    for (const k of Array.from(this.cache.keys())) if (k.includes(prefix)) this.cache.delete(k);
  }

  /**
   * @param {string} path
   * @param {Record<string, any>} [params]
   */
  url(path, params) {
    const q = toQuery(params).toString();
    return `${this.base}${path}${q ? '?' + q : ''}`;
  }

  /**
   * GET with cache, de-duplication and cancellation.
   * @param {string} path
   * @param {Record<string, any>} [params]
   * @param {RequestOpts} [opts]
   * @returns {Promise<any>}
   */
  get(path, params, opts = {}) {
    const as = opts.as ?? 'json';
    const key = `${this.mode}|${as}|${this.url(path, params)}`;
    const useCache = opts.cache !== false;
    if (useCache && this.cache.has(key)) return Promise.resolve(this.cache.get(key));
    let entry = this.inflight.get(key);
    if (!entry) {
      const controller = new AbortController();
      /** @type {Set<(job: any) => void>} */
      const onJob = new Set();
      const promise = this._send('GET', path, params, undefined, as, controller.signal, (job) => { for (const fn of onJob) fn(job); })
        .then((v) => {
          if (useCache) this.cache.set(key, v);
          return v;
        })
        .finally(() => {
          if (this.inflight.get(key) === newEntry) this.inflight.delete(key);
        });
      const newEntry = { promise, controller, waiters: 0, onJob };
      entry = newEntry;
      this.inflight.set(key, entry);
      // Avoid unhandled rejections when every waiter left.
      promise.catch(() => {});
    }
    const e = entry;
    e.waiters++;
    const signal = opts.signal;
    const myJob = opts.onJob;
    if (myJob) e.onJob.add(myJob);
    return new Promise((resolve, reject) => {
      let done = false;
      const onAbort = () => {
        if (done) return;
        done = true;
        e.waiters--;
        if (myJob) e.onJob.delete(myJob);
        if (e.waiters <= 0) {
          e.controller.abort();
          if (this.inflight.get(key) === e) this.inflight.delete(key);
        }
        reject(new DOMException('Aborted', 'AbortError'));
      };
      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener('abort', onAbort, { once: true });
      }
      e.promise.then(
        (v) => {
          if (done) return;
          done = true;
          e.waiters--;
          signal?.removeEventListener('abort', onAbort);
          resolve(v);
        },
        (err) => {
          if (done) return;
          done = true;
          e.waiters--;
          signal?.removeEventListener('abort', onAbort);
          reject(err);
        },
      );
    });
  }

  /**
   * @param {string} method
   * @param {string} path
   * @param {Record<string, any> | undefined} params
   * @param {any} body
   * @param {'json' | 'binary'} as
   * @param {AbortSignal} [signal]
   * @param {(job: any) => void} [onJob]
   */
  async _send(method, path, params, body, as, signal, onJob) {
    if (this.mode === 'mock' && this.mock) {
      try {
        return await this.mock.handle(method, path, toQuery(params), body, signal);
      } catch (err) {
        const e = /** @type {any} */ (err);
        if (e && e.name === 'AbortError') throw e;
        throw new ApiError(e && e.message ? e.message : String(e), e && e.status ? e.status : 500, path);
      }
    }
    if (!this.fetchImpl) throw new ApiError('fetch is not available', 0, path);
    const url = this.url(path, params);
    const cls = routeClass(path, method);
    const timeoutMs = this.timeoutMs(cls);
    let rounds = 0;
    for (let attempt = 0; ; attempt++) {
      try {
        const v = await this._sendOnce(method, url, path, body, as, signal, cls, timeoutMs);
        if (!(v instanceof JobPending)) return v;
        // W32: a sequence-wide result is computed by a background job: poll it, then repeat the request
        if (++rounds > MAX_ROUNDS) throw new JobError(`still pending after ${MAX_ROUNDS} rounds: ${path}`, v.job, 'job_rounds');
        const light = this.timeoutMs('light');
        await awaitJob(v.job, {
          getStatus: (u, s) => this._sendOnce('GET', `${this.base}${u}`, u, undefined, 'json', s, 'light', light),
          cancel: (u) => this._sendOnce('POST', `${this.base}${u}`, u, undefined, 'json', undefined, 'light', light),
          signal, onProgress: onJob, intervalMs: this.jobPollMs,
        });
        attempt = -1;
      } catch (err) {
        const e = /** @type {any} */ (err);
        // 503 (backend guard: memory pressure) on a GET: retry after Retry-After, at most twice, never in a storm
        if (e instanceof ApiError && e.status === 503 && method === 'GET' && attempt < MAX_503_RETRIES && this.retryBudget.take()) {
          const wait = retryDelayMs(/** @type {any} */ (e).retryAfter, attempt);
          netEvents.emit('retry', { path, status: 503, wait, attempt: attempt + 1, code: e.code });
          await sleepAbortable(wait, signal);
          continue;
        }
        throw err;
      }
    }
  }

  /** Client timeout (ms) of a route class: light / data / job. @param {string} cls */
  timeoutMs(cls) {
    const base = Math.max(0.05, Number(this.requestTimeoutS) || 30) * 1000;
    return cls === 'light' ? Math.max(Math.min(4000, base), base / 4) : cls === 'job' ? base * 10 : base;
  }

  /**
   * One request: timeout + caller cancellation, byte progress (ReadableStream + Content-Length), source tier.
   * @param {string} method @param {string} url @param {string} path @param {any} body @param {'json' | 'binary'} as
   * @param {AbortSignal | undefined} signal @param {string} cls @param {number} timeoutMs
   */
  async _sendOnce(method, url, path, body, as, signal, cls, timeoutMs) {
    const ctl = new AbortController();
    let timedOut = false;
    const onAbort = () => ctl.abort();
    if (signal) {
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      signal.addEventListener('abort', onAbort, { once: true });
    }
    const timer = setTimeout(() => { timedOut = true; ctl.abort(); }, timeoutMs);
    const id = ++reqSeq;
    const t0 = now();
    netEvents.emit('start', { id, path, cls, method, t: t0 });
    /** @type {RequestInit} */
    const init = { method, signal: ctl.signal };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { 'Content-Type': 'application/json' };
    }
    /** @type {any} */
    const done = { id, path, cls, method, ok: false, status: 0, bytes: 0, tier: null, disk: null, computeMs: null, decimated: null, guard: null, timeout: false };
    try {
      let res;
      try {
        res = await /** @type {typeof fetch} */ (this.fetchImpl)(url, init);
      } catch (err) {
        const e = /** @type {any} */ (err);
        if (timedOut) {
          done.timeout = true;
          const te = new ApiError(`timeout after ${Math.round(timeoutMs / 100) / 10} s (${cls} request): the backend is slow or busy`, 0, url);
          te.code = 'client_timeout';
          throw te;
        }
        if (e && e.name === 'AbortError') throw e;
        throw new ApiError(`network error: ${e && e.message ? e.message : e}`, 0, url);
      }
      done.status = res.status;
      const r = /** @type {any} */ (res);
      const hdr = (/** @type {string} */ n) => (r.headers && typeof r.headers.get === 'function' ? r.headers.get(n) : null);
      done.tier = hdr('X-Source-Tier');
      done.disk = hdr('X-Disk-Class');
      done.computeMs = hdr('X-Compute-Ms') !== null ? Number(hdr('X-Compute-Ms')) : null;
      done.decimated = hdr('X-Decimated');
      done.guard = hdr('X-Guard-Level');
      const tHead = now();
      done.serverTiming = parseServerTiming(hdr('Server-Timing'));
      if (!res.ok) {
        let msg = `${res.status} ${res.statusText || ''}`.trim();
        /** @type {string | null} */
        let code = null;
        /** @type {any} */
        let details = null;
        try {
          const t = await res.text();
          let parsed = null;
          try { parsed = JSON.parse(t); } catch { parsed = null; }
          if (parsed && parsed.error && typeof parsed.error === 'object') {
            // backend error envelope: {"error": {status, code, message, details}}
            code = parsed.error.code || null;
            details = parsed.error.details || null;
            msg = `${res.status} ${code || ''}: ${parsed.error.message || ''}`.trim();
          } else if (t) msg += `: ${t.slice(0, 300)}`;
        } catch {
          /* ignore */
        }
        if (res.status === 504 && !code) code = 'deadline_exceeded';
        if (res.status === 503 && !code) code = 'unavailable';
        const err = new ApiError(msg, res.status, url);
        err.code = code;
        /** @type {any} */ (err).details = details;
        const ra = hdr('Retry-After');
        /** @type {any} */ (err).retryAfter = ra !== null && ra !== '' && Number.isFinite(Number(ra)) ? Number(ra) : null;
        throw err;
      }
      const total = Number(hdr('Content-Length')) || 0;
      const buf = await readBody(res, (loaded) => netEvents.emit('progress', { id, loaded, total }));
      done.bytes = buf.byteLength;
      done.ok = true;
      done.stages = requestStages(done.serverTiming, tHead - t0, now() - tHead);
      if (as === 'binary') return buf;
      if (res.status === 204 || !buf.byteLength) return null;
      const parsed = JSON.parse(new TextDecoder().decode(buf));
      return isJobPending(res.status, parsed) ? new JobPending(parsed.job) : parsed;
    } catch (err) {
      if (timedOut && /** @type {any} */ (err).name === 'AbortError') {
        done.timeout = true;
        const te = new ApiError(`timeout after ${Math.round(timeoutMs / 100) / 10} s (${cls} request) while reading the answer`, 0, url);
        te.code = 'client_timeout';
        done.error = te.code;
        throw te;
      }
      done.error = /** @type {any} */ (err).code || /** @type {any} */ (err).name || 'error';
      throw err;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      done.ms = now() - t0;
      netEvents.emit('done', done);
    }
  }

  /** POST (not cached). @param {string} path @param {any} body @param {{signal?: AbortSignal, onJob?: (job: any) => void}} [o] */
  post(path, body, o = {}) {
    return this._send('POST', path, undefined, body, 'json', o.signal, o.onJob);
  }

  /** @param {string} path @param {any} body */
  async put(path, body) {
    this.invalidate(path.split('/').slice(0, 3).join('/'));
    return this._send('PUT', path, undefined, body, 'json');
  }

  /** @param {string} path */
  async del(path) {
    this.invalidate(path.split('/').slice(0, 3).join('/'));
    return this._send('DELETE', path, undefined, undefined, 'json');
  }

  // ---- typed endpoints ----

  /** @param {RequestOpts} [o] */
  runs(o) { return this.get('/api/runs', undefined, o); }
  /** @param {string} run @param {RequestOpts} [o] */
  manifest(run, o) { return this.get(`/api/runs/${enc(run)}/manifest`, undefined, o); }
  /** Resolved model profile (optional backend route; may 404 on older backends). @param {string} run @param {RequestOpts} [o] */
  profile(run, o) { return this.get(`/api/runs/${enc(run)}/profile`, undefined, o); }
  /** @param {string} run @param {{score_thr?: number, dist_thr?: number}} p @param {RequestOpts} [o] */
  summary(run, p, o) { return this.get(`/api/runs/${enc(run)}/summary`, p, o); }
  /** @param {string} run @param {string} seq @param {number} idx @param {{score_thr?: number, dist_thr?: number}} p @param {RequestOpts} [o] */
  frame(run, seq, idx, p, o) { return this.get(`/api/runs/${enc(run)}/frames/${enc(seq)}/${idx}`, p, o); }
  /** @param {string} run @param {string} seq @param {number} idx @param {RequestOpts} [o] */
  tensorIndex(run, seq, idx, o) { return this.get(`/api/runs/${enc(run)}/frames/${enc(seq)}/${idx}/tensors`, undefined, o); }
  /** @param {string} run @param {string} seq @param {number} idx @param {RequestOpts} [o] */
  tensorBlob(run, seq, idx, o) { return this.get(`/api/runs/${enc(run)}/frames/${enc(seq)}/${idx}/blob`, undefined, { ...o, as: 'binary', cache: false }); }
  /** @param {string} run @param {string} seq @param {number} idx @param {number} slot @param {RequestOpts} [o] */
  query(run, seq, idx, slot, o) { return this.get(`/api/runs/${enc(run)}/queries/${enc(seq)}/${idx}/${slot}`, undefined, o); }
  /** @param {string} run @param {string} seq @param {{score_thr?: number, dist_thr?: number}} [p] @param {RequestOpts} [o] */
  tracks(run, seq, p, o) { return this.get(`/api/runs/${enc(run)}/tracks/${enc(seq)}`, p, o); }
  /** Runs that share frames with this one, best partner first. @param {string} run @param {RequestOpts} [o] */
  comparable(run, o) { return this.get(`/api/compare/${enc(run)}`, undefined, { ...o, cache: false }); }
  /** @param {string} a @param {string} b @param {string} seq @param {number} idx @param {{score_thr?: number, dist_thr?: number}} p @param {RequestOpts} [o] */
  compare(a, b, seq, idx, p, o) { return this.get(`/api/compare/${enc(a)}/${enc(b)}/frames/${enc(seq)}/${idx}`, p, o); }
  /** @param {RequestOpts} [o] */
  sessions(o) { return this.get('/api/sessions', undefined, { ...o, cache: false }); }
  /** @param {string} id @param {RequestOpts} [o] */
  session(id, o) { return this.get(`/api/sessions/${enc(id)}`, undefined, { ...o, cache: false }); }
  /** @param {string} id @param {any} body */
  saveSession(id, body) { return this.put(`/api/sessions/${enc(id)}`, body); }
  /** @param {string} id */
  deleteSession(id) { return this.del(`/api/sessions/${enc(id)}`); }

  /**
   * URL of a static artifact file (camera images). Null in mock mode.
   * @param {string} run
   * @param {string | null | undefined} rel e.g. "images/seq_0001/000000/tv_front.png"
   */
  artifactUrl(run, rel) {
    if (!rel || this.mode === 'mock') return null;
    return `${this.base}/artifacts/${enc(run)}/${rel.split('/').map(enc).join('/')}`;
  }
}

/**
 * Build a client from the page URL: `?mock=1` forces mock, `?api=http://host:port` sets the base,
 * `?profile=gt|release|nontemporal|all` picks the mock model profile.
 * @returns {{client: ApiClient, forceMock: boolean, mockProfile: string | null}}
 */
export function createClientFromLocation() {
  const p = new URLSearchParams(typeof location !== 'undefined' ? location.search : '');
  const forceMock = p.get('mock') === '1' || (typeof location !== 'undefined' && location.protocol === 'file:');
  const base = p.get('api') || '';
  return { client: new ApiClient({ base }), forceMock, mockProfile: p.get('profile') };
}
