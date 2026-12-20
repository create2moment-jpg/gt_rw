// @ts-check
/**
 * Client for /api/x/refpoints/... (backend ext/refpoints.py). The distribution is a background job: a 202 is polled until the job is done
 * and the request repeated (api/jobs.js). Errors become ApiError with the backend envelope message and code.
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

export class RefPointsApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} url @param {AbortSignal} [signal] */
  async _get(url, signal) {
    const res = await this.fetch(url, { method: 'GET', signal });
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
   * @param {string} path @param {Record<string, any>} [params]
   * @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o]
   */
  req(path, params, o = {}) {
    const url = `${this.base}/api/x/refpoints${path ? `/${path}` : ''}${qs(params)}`;
    return withJobs(() => this._get(url, o.signal),
      { ...fetchJobOps(this.fetch, this.base), signal: o.signal, onProgress: o.onJob, cancelOnAbort: o.cancelOnAbort });
  }

  /** Is the feature on? @param {{signal?: AbortSignal}} [o] */
  info(o) { return this.req('', undefined, o); }

  /** What the run can show (tensors, groups, sectors, grid), no job. @param {string} run @param {{signal?: AbortSignal}} [o] */
  status(run, o) { return this.req('status', { run }, o); }

  /** One scope of the distribution (background job). @param {Record<string, any>} params from dataParams() @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o] */
  data(params, o) { return this.req('data', params, o); }
}
