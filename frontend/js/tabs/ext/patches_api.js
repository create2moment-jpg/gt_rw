// @ts-check
/**
 * Client for /api/x/patches/... (feature patches at sampled locations). Frame payloads are immutable for a run, so
 * responses are cached per URL (small LRU). Errors become ApiError with the backend envelope message and code.
 */
import { ApiError } from '../../api/client.js';

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

export class PatchesApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
    /** @type {Map<string, Promise<any>>} */
    this.cache = new Map();
  }

  /** @param {string} path @param {{signal?: AbortSignal}} [o] */
  get(path, o = {}) {
    const url = `${this.base}/api/x/patches/${path}`;
    const hit = this.cache.get(url);
    if (hit) return hit;
    const p = (async () => {
      // not aborted with the caller's signal: the cached payload is shared by the strip and the panel
      void o;
      const res = await this.fetch(url, {});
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
    })();
    this.cache.set(url, p);
    p.catch(() => this.cache.delete(url));
    while (this.cache.size > 60) this.cache.delete(/** @type {string} */ (this.cache.keys().next().value));
    return p;
  }

  /** @param {string} run @param {{signal?: AbortSignal}} [o] */
  capabilities(run, o) { return this.get(`runs/${enc(run)}/capabilities`, o); }

  /** @param {string} run @param {string} seq @param {number} index @param {{signal?: AbortSignal}} [o] */
  frame(run, seq, index, o) { return this.get(`runs/${enc(run)}/frames/${enc(seq)}/${index}`, o); }

  /** @param {string} run @param {string} seq @param {number} index @param {number} slot @param {{signal?: AbortSignal}} [o] */
  slot(run, seq, index, slot, o) { return this.get(`runs/${enc(run)}/frames/${enc(seq)}/${index}/slot/${slot}`, o); }
}

/** One shared client per backend base (the strip and the panel reuse cached slot payloads). */
const shared = new Map();
/** @param {string} base */
export function patchesApi(base) {
  let a = shared.get(base);
  if (!a) shared.set(base, (a = new PatchesApi(base)));
  return a;
}
