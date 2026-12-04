// @ts-check
/**
 * Client for /api/x/live/... (what-if sessions, backend ext/live.py). No response caching: sessions are stateful.
 * Errors become ApiError with the backend envelope message, status and code (and details, e.g. the unsupported op).
 */
import { ApiError } from '../../api/client.js';

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

export class LiveApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} method @param {string} path @param {any} [body] @param {{signal?: AbortSignal}} [o] */
  async req(method, path, body, o = {}) {
    const url = `${this.base}/api/x/live/${path}`;
    /** @type {RequestInit} */
    const init = { method, signal: o.signal };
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
      /** @type {any} */ (err).details = env ? env.details : null;
      throw err;
    }
    return data;
  }

  /** @param {{signal?: AbortSignal}} [o] */
  info(o) { return this.req('GET', '', undefined, o); }
  /** @param {{signal?: AbortSignal}} [o] */
  health(o) { return this.req('GET', 'health', undefined, o); }
  /** @param {Record<string, any>} spec {engine, run, seq, frame | frames, focus} @param {{signal?: AbortSignal}} [o] */
  open(spec, o) { return this.req('POST', 'sessions', spec, o); }
  /** The session as it is now (spec, model, history rows). @param {string} sid @param {{signal?: AbortSignal}} [o] */
  get(sid, o) { return this.req('GET', `sessions/${enc(sid)}`, undefined, o); }
  /** @param {string} sid */
  close(sid) { return this.req('DELETE', `sessions/${enc(sid)}`); }
  /** @param {string} sid @param {{frame?: number, dist_thr?: number, watch?: number[]}} [body] @param {{signal?: AbortSignal}} [o] */
  baseline(sid, body = {}, o) { return this.req('POST', `sessions/${enc(sid)}/baseline`, body, o); }
  /** @param {string} sid @param {{interventions: any[], watch?: number[], label?: string, dist_thr?: number, frame?: number}} body @param {{signal?: AbortSignal}} [o] */
  intervene(sid, body, o) { return this.req('POST', `sessions/${enc(sid)}/intervene`, body, o); }
  /** @param {string} sid @param {{variants: any[], slot?: number | null, dist_thr?: number}} body @param {{signal?: AbortSignal}} [o] */
  sweep(sid, body, o) { return this.req('POST', `sessions/${enc(sid)}/sweep`, body, o); }
  /** @param {string} sid */
  history(sid) { return this.req('GET', `sessions/${enc(sid)}/history`); }
  /** @param {string} sid @param {string} hid */
  entry(sid, hid) { return this.req('GET', `sessions/${enc(sid)}/history/${enc(hid)}`); }
  /** @param {string} sid */
  undo(sid) { return this.req('POST', `sessions/${enc(sid)}/undo`, {}); }
  /** @param {string} sid @param {string} a @param {string} b */
  compare(sid, a, b) { return this.req('GET', `sessions/${enc(sid)}/compare?a=${enc(a)}&b=${enc(b)}`); }
  /** @param {string} sid */
  exportSession(sid) { return this.req('GET', `sessions/${enc(sid)}/export`); }
}
