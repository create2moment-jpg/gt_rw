// @ts-check
/**
 * Client for /api/x/resources/... (W24 data cache and resource management). Nothing is cached: status changes
 * every second. Errors become ApiError with the backend envelope message and code.
 */
import { ApiError } from '../../api/client.js';

export class ResourcesApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} method @param {string} path @param {any} [body] @param {{signal?: AbortSignal}} [o] */
  async call(method, path, body, o = {}) {
    const url = `${this.base}/api/x/resources/${path}`;
    /** @type {any} */ const init = { method, signal: o.signal, cache: 'no-store' };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { 'Content-Type': 'application/json' };
    }
    const res = await this.fetch(url, init);
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) {
      const env = data && data.error ? data.error : null;
      const err = new ApiError(env ? env.message : `${res.status} ${res.statusText}`, res.status, url);
      err.code = env ? env.code : null;
      throw err;
    }
    return data;
  }

  /** @param {{signal?: AbortSignal}} [o] */
  status(o) { return this.call('GET', 'status', undefined, o); }
  limits() { return this.call('GET', 'limits'); }
  /** @param {Record<string, number>} patch */
  putLimits(patch) { return this.call('PUT', 'limits', patch); }
  /** @param {string} scope @param {boolean} dryRun @param {{include_pinned?: boolean, include_stale_running?: boolean}} [opts] */
  clear(scope, dryRun, opts = {}) { return this.call('POST', 'clear', { scope, dry_run: dryRun, ...opts }); }
  /** @param {string} group */
  pin(group) { return this.call('POST', 'pin', { group }); }
  /** @param {string} group */
  unpin(group) { return this.call('POST', 'unpin', { group }); }
  /** @param {boolean} dryRun */
  gc(dryRun) { return this.call('POST', 'gc', { dry_run: dryRun }); }
  /** @param {number} [limit] */
  verify(limit) { return this.call('POST', 'verify', limit ? { limit } : {}); }
  /** @param {any} report */
  client(report) { return this.call('POST', 'client', report); }
}
