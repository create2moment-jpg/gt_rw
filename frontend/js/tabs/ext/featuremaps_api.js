// @ts-check
/**
 * Client for /api/x/featuremaps/... (feature-map statistics). Frame statistics are immutable, so they are cached
 * per URL (small LRU); the catalog and the sequence statistics are not (a run can still be growing). Errors become ApiError with the backend envelope message and code.
 */
import { ApiError } from '../../api/client.js';

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

export class FeatureMapsApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
    /** @type {Map<string, Promise<any>>} */
    this.cache = new Map();
  }

  /** @param {string} path @param {{cache?: boolean}} [o] cache: false for payloads that change as a run grows */
  get(path, o = {}) {
    const url = `${this.base}/api/x/featuremaps/${path}`;
    const useCache = o.cache !== false;
    const hit = useCache ? this.cache.get(url) : null;
    if (hit) return hit;
    const p = (async () => {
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
    if (!useCache) return p;
    this.cache.set(url, p);
    p.catch(() => this.cache.delete(url));
    while (this.cache.size > 60) this.cache.delete(/** @type {string} */ (this.cache.keys().next().value));
    return p;
  }

  /** @param {string} run */
  catalog(run) { return this.get(`runs/${enc(run)}/catalog`, { cache: false }); }

  /** @param {string} run @param {string} seq @param {number} index @param {string[]} [maps] */
  frameStats(run, seq, index, maps) {
    const q = maps && maps.length ? `?maps=${enc(maps.join(','))}` : '';
    return this.get(`runs/${enc(run)}/frames/${enc(seq)}/${index}/stats${q}`);
  }

  /** @param {string} run @param {string} seq @param {string[]} maps @param {number} [maxFrames] */
  sequenceStats(run, seq, maps, maxFrames = 200) {
    // not cached here: a run that is still being written changes the sequence (the backend caches per run state)
    return this.get(`runs/${enc(run)}/sequence/${enc(seq)}/stats?maps=${enc(maps.join(','))}&max_frames=${maxFrames}`, { cache: false });
  }
}

/** One shared client per backend base. */
const shared = new Map();
/** @param {string} base */
export function featureMapsApi(base) {
  let a = shared.get(base);
  if (!a) shared.set(base, (a = new FeatureMapsApi(base)));
  return a;
}
