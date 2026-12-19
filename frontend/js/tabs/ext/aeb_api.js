// @ts-check
/**
 * Client for /api/x/aeb/... (the AEB SURROGATE simulator, backend ext/aeb.py). Report and screening are background jobs:
 * a 202 is polled until the job is done and the request repeated (api/jobs.js). Errors become ApiError with the backend
 * envelope message and code. Exports (Markdown / CSV / session) are fetched after the JSON answer, i.e. from the cache.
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

/** @typedef {{profile?: string, expect?: string, gt?: string}} AebOpts */

export class AebApi {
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
    const url = `${this.base}/api/x/aeb/${path}`;
    return withJobs(() => this._send(method, url, body, o.signal),
      { ...fetchJobOps(this.fetch, this.base), signal: o.signal, onProgress: o.onJob, cancelOnAbort: o.cancelOnAbort });
  }

  /** Same request without job polling (a text export of a result that is cached by now). @param {string} method @param {string} path @param {any} [body] */
  async text(method, path, body) {
    const r = await this._send(method, `${this.base}/api/x/aeb/${path}`, body);
    return typeof r.body === 'string' ? r.body : JSON.stringify(r.body, null, 1);
  }

  profiles() { return this.req('GET', 'profiles'); }

  /** @param {string} run @param {AebOpts} [opts] @param {{signal?: AbortSignal, onJob?: (job: any) => void}} [o] */
  report(run, opts, o) { return this.req('GET', `runs/${encodeURIComponent(run)}/report${qs(opts)}`, undefined, o); }

  /** @param {string} run @param {string} eventId @param {AebOpts} [opts] */
  event(run, eventId, opts) { return this.req('GET', `runs/${encodeURIComponent(run)}/events/${encodeURIComponent(eventId)}${qs(opts)}`); }

  /** @param {string} run @param {string} seq @param {AebOpts} [opts] @param {{signal?: AbortSignal}} [o] */
  timeline(run, seq, opts, o) {
    return this.req('GET', `runs/${encodeURIComponent(run)}/timeline/${encodeURIComponent(seq)}${qs({ profile: opts && opts.profile })}`, undefined, o);
  }

  /** @param {string} run @param {string} seq @param {number} index @param {AebOpts} [opts] @param {{signal?: AbortSignal}} [o] */
  frame(run, seq, index, opts, o) {
    return this.req('GET', `runs/${encodeURIComponent(run)}/frames/${encodeURIComponent(seq)}/${index}${qs({ profile: opts && opts.profile })}`, undefined, o);
  }

  /**
   * Screening over runs. @param {{runs: string[], profile?: string, expect?: string, gt?: string, format?: string}} body
   * @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o]
   */
  screen(body, o) { return this.req('POST', 'screen', body, o); }

  /** A text export of the screening (csv | md | html) or the session JSON, from the cached result. @param {any} body @param {string} format */
  screenExport(body, format) { return this.text('POST', 'screen', { ...body, format }); }

  /** Text export of one run report (md | csv | html). @param {string} run @param {AebOpts} opts @param {string} format */
  reportExport(run, opts, format) { return this.text('GET', `runs/${encodeURIComponent(run)}/report${qs({ ...opts, format })}`); }
}
