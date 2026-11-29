// @ts-check
/**
 * Client for /api/x/recorder/... (flight recorder events, windows, stats, live tail). Nothing is cached: a run may
 * still be written while the tab is open. Errors become ApiError with the backend envelope message and code.
 */
import { ApiError } from '../../api/client.js';

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

/** @param {Record<string, any> | null | undefined} params */
function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) if (v !== undefined && v !== null && v !== '') p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : '';
}

export class RecorderApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} path @param {{signal?: AbortSignal}} [o] */
  async get(path, o = {}) {
    const url = `${this.base}/api/x/recorder/${path}`;
    const res = await this.fetch(url, { signal: o.signal, cache: 'no-store' });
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

  /** @param {string} run @param {{signal?: AbortSignal}} [o] */
  info(run, o) { return this.get(`runs/${enc(run)}`, o); }

  /** @param {string} run @param {Record<string, any>} [p] @param {{signal?: AbortSignal}} [o] */
  events(run, p, o) { return this.get(`runs/${enc(run)}/events${qs(p)}`, o); }

  /** @param {string} run @param {{signal?: AbortSignal}} [o] */
  windows(run, o) { return this.get(`runs/${enc(run)}/windows`, o); }

  /** @param {string} run @param {{signal?: AbortSignal}} [o] */
  stats(run, o) { return this.get(`runs/${enc(run)}/stats`, o); }

  /** @param {string} run @param {number} since @param {number} eventsSince @param {{signal?: AbortSignal}} [o] */
  tail(run, since, eventsSince, o) { return this.get(`runs/${enc(run)}/tail${qs({ since, events_since: eventsSince })}`, o); }

  /** @param {{signal?: AbortSignal}} [o] */
  runs(o) { return this.get('runs', o); }
}
