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
    /** @type {Map<string, {promise: Promise<any>, controller: AbortController, waiters: number}>} */
    this.inflight = new Map();
    /** @type {Map<string, AbortController>} */
    this.channels = new Map();
    this.fetchImpl = opts.fetchImpl ?? (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
    /** @type {any} */
    this.health = null;
    /** true when the backend that served this page did not answer /api/health (api mode kept, no mock) */
    this.unreachable = false;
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
      const promise = this._send('GET', path, params, undefined, as, controller.signal)
        .then((v) => {
          if (useCache) this.cache.set(key, v);
          return v;
        })
        .finally(() => {
          if (this.inflight.get(key) === newEntry) this.inflight.delete(key);
        });
      const newEntry = { promise, controller, waiters: 0 };
      entry = newEntry;
      this.inflight.set(key, entry);
      // Avoid unhandled rejections when every waiter left.
      promise.catch(() => {});
    }
    const e = entry;
    e.waiters++;
    const signal = opts.signal;
    return new Promise((resolve, reject) => {
      let done = false;
      const onAbort = () => {
        if (done) return;
        done = true;
        e.waiters--;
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
   */
  async _send(method, path, params, body, as, signal) {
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
    /** @type {RequestInit} */
    const init = { method, signal };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { 'Content-Type': 'application/json' };
    }
    let res;
    try {
      res = await this.fetchImpl(url, init);
    } catch (err) {
      const e = /** @type {any} */ (err);
      if (e && e.name === 'AbortError') throw e;
      throw new ApiError(`network error: ${e && e.message ? e.message : e}`, 0, url);
    }
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`;
      /** @type {string | null} */
      let code = null;
      try {
        const t = await res.text();
        let parsed = null;
        try { parsed = JSON.parse(t); } catch { parsed = null; }
        if (parsed && parsed.error && typeof parsed.error === 'object') {
          // backend error envelope: {"error": {status, code, message, details}}
          code = parsed.error.code || null;
          msg = `${res.status} ${code || ''}: ${parsed.error.message || ''}`.trim();
        } else if (t) msg += `: ${t.slice(0, 300)}`;
      } catch {
        /* ignore */
      }
      const err = new ApiError(msg, res.status, url);
      err.code = code;
      throw err;
    }
    if (as === 'binary') return res.arrayBuffer();
    if (res.status === 204) return null;
    return res.json();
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
