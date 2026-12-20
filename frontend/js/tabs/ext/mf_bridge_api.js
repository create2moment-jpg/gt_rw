// @ts-check
/**
 * Client for /api/x/mf_bridge/... (backend ext/mf_bridge.py, features/mf_bridge.md). Plain requests: a download is a job the tab polls itself.
 * Errors become ApiError with the backend envelope's message and code.
 */
import { ApiError } from '../../api/client.js';

const PATH = '/api/x/mf_bridge';

export class MfBridgeApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} method @param {string} path @param {any} [body] @param {AbortSignal} [signal] */
  async req(method, path, body, signal) {
    const url = `${this.base}${PATH}${path ? `/${path}` : ''}`;
    const res = await this.fetch(url, {
      method, headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined, signal,
    });
    const text = await res.text();
    const ct = (res.headers && res.headers.get && res.headers.get('Content-Type')) || '';
    /** @type {any} */ let data = null;
    if (!ct || ct.includes('json')) {
      try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    }
    if (!res.ok) {
      const env = data && typeof data === 'object' && data.error ? data.error : null;
      const err = new ApiError(env ? env.message : `${res.status} ${res.statusText}`, res.status, url);
      err.code = env ? env.code : null;
      throw err;
    }
    return data;
  }

  /** Is Model Forensic found, how is it started, where does it download? @param {AbortSignal} [signal] */
  status(signal) { return this.req('GET', 'status', undefined, signal); }

  /** Start a download job. @param {string} runId @param {string} profile checkpoint_only | configs | both */
  start(runId, profile) { return this.req('POST', 'downloads', { run_id: runId, profile }); }

  /** @param {string} id @param {number} [tail] log lines */
  job(id, tail = 120) { return this.req('GET', `downloads/${encodeURIComponent(id)}?tail=${tail}`); }

  /** @param {string} id */
  cancel(id) { return this.req('POST', `downloads/${encodeURIComponent(id)}/cancel`, {}); }

  /** Kill a download that an earlier, killed backend left running. */
  killOrphan() { return this.req('POST', 'downloads/kill_orphan', {}); }

  /** The jobs of this server, newest first. */
  jobs() { return this.req('GET', 'downloads'); }

  /** The downloaded runs in Model Forensic's folder. @param {AbortSignal} [signal] */
  runs(signal) { return this.req('GET', 'runs', undefined, signal); }

  /** Checkpoint and configs of one downloaded run, verified to exist. @param {string} run */
  resolve(run) { return this.req('GET', `resolve?run=${encodeURIComponent(run)}`); }
}
