// @ts-check
/**
 * Client for /api/x/negative_effects/... (backend ext/negative_effects.py). The report is a background job: a 202 is polled until the job
 * is done and the request repeated (api/jobs.js). Errors become ApiError with the backend envelope message and code.
 */
import { ApiError } from '../../api/client.js';
import { fetchJobOps, withJobs } from '../../api/jobs.js';

/** @param {Record<string, any> | null | undefined} params */
export function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) if (v !== undefined && v !== null && v !== '') p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : '';
}

export class NegativeEffectsApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} method @param {string} url @param {any} body @param {AbortSignal} [signal] */
  async _send(method, url, body, signal) {
    const res = await this.fetch(url, {
      method, headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined, signal,
    });
    const text = await res.text();
    const ct = (res.headers && res.headers.get && res.headers.get('Content-Type')) || '';
    /** @type {any} */ let data = null;
    if (!ct || ct.includes('json')) {
      try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    } else data = text;
    if (!res.ok) {
      const env = data && typeof data === 'object' && data.error ? data.error : null;
      const err = new ApiError(env ? env.message : `${res.status} ${res.statusText}`, res.status, url);
      err.code = env ? env.code : null;
      throw err;
    }
    return { status: res.status, body: data };
  }

  /**
   * @param {string} method @param {string} path @param {any} [body]
   * @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o]
   */
  req(method, path, body, o = {}) {
    const url = `${this.base}/api/x/negative_effects${path ? `/${path}` : ''}`;
    return withJobs(() => this._send(method, url, body, o.signal),
      { ...fetchJobOps(this.fetch, this.base), signal: o.signal, onProgress: o.onJob, cancelOnAbort: o.cancelOnAbort });
  }

  /** Is the feature on? @param {{signal?: AbortSignal}} [o] */
  info(o) { return this.req('GET', '', undefined, o); }

  /** What the two runs share, or an error saying why they cannot be compared. @param {string} a @param {string} b @param {{scoreThr?: any, distThr?: any}} [thr] @param {{signal?: AbortSignal}} [o] */
  check(a, b, thr, o) { return this.req('GET', `check${qs({ a, b, score_thr: thr && thr.scoreThr, dist_thr: thr && thr.distThr })}`, undefined, o); }

  /** The report (background job). @param {Record<string, any>} body @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o] */
  report(body, o) { return this.req('POST', 'report', body, o); }
}
