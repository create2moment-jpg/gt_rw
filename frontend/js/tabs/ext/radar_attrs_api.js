// @ts-check
/**
 * Client for /api/x/radar_attrs/... (backend ext/radar_attrs.py). The summary is a background job: a 202 is polled until the
 * job is done and the request repeated (api/jobs.js). The scatter points and the track series are small GETs on the finished
 * summary. Errors become ApiError with the backend envelope message and code.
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

export class RadarAttrsApi {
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
    const url = `${this.base}/api/x/radar_attrs/${path}`;
    return withJobs(() => this._send(method, url, body, o.signal),
      { ...fetchJobOps(this.fetch, this.base), signal: o.signal, onProgress: o.onJob, cancelOnAbort: o.cancelOnAbort });
  }

  /** What the run offers (sensors, debug fields, notes, classes). @param {string} run @param {{signal?: AbortSignal}} [o] */
  catalogue(run, o) { return this.req('GET', `runs/${encodeURIComponent(run)}/catalogue`, undefined, o); }

  /** The analysis (background job). @param {string} run @param {Record<string, any>} body @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o] */
  summary(run, body, o) { return this.req('POST', `runs/${encodeURIComponent(run)}/summary`, body, o); }

  /** Scatter rows of the finished summary. @param {string} run @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  points(run, q, o) { return this.req('GET', `runs/${encodeURIComponent(run)}/points${qs(q)}`, undefined, o); }

  /** Per-frame series of one track. @param {string} run @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  track(run, q, o) { return this.req('GET', `runs/${encodeURIComponent(run)}/track${qs(q)}`, undefined, o); }
}
