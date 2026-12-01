// @ts-check
/**
 * Client for /api/x/explain/... (FP backtrace + sparse-head internals). Responses are cached per URL (frame payloads
 * are immutable for a run; internals are cached server-side by content key). Errors become ApiError with the backend
 * envelope message, status and code.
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

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

export class ExplainApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
    /** @type {Map<string, Promise<any>>} */
    this.cache = new Map();
  }

  /**
   * GET; a 202 of a job-backed route (signatures, fp-clusters, signature, similar: W32 background jobs) is polled
   * until done and the request repeated (api/jobs.js); `onJob` gets the job's progress.
   * @param {string} path @param {{signal?: AbortSignal, cache?: boolean, onJob?: (job: any) => void}} [o]
   */
  get(path, o = {}) {
    const url = `${this.base}/api/x/explain/${path}`;
    if (o.cache !== false && this.cache.has(url)) return /** @type {Promise<any>} */ (this.cache.get(url));
    const send = async () => {
      const res = await this.fetch(url, { signal: o.signal });
      const text = await res.text();
      /** @type {any} */ let data = null;
      try { data = text ? JSON.parse(text) : null; } catch { data = null; }
      if (!res.ok) {
        const env = data && data.error ? data.error : null;
        const err = new ApiError(env ? env.message : `${res.status} ${res.statusText}`, res.status, url);
        err.code = env ? env.code : null;
        throw err;
      }
      return { status: res.status, body: data };
    };
    const p = withJobs(send, { ...fetchJobOps(this.fetch, this.base), signal: o.signal, onProgress: o.onJob });
    if (o.cache !== false) {
      this.cache.set(url, p);
      p.catch(() => this.cache.delete(url));
      if (this.cache.size > 120) this.cache.delete(/** @type {string} */ (this.cache.keys().next().value));
    }
    return p;
  }

  /** @param {string} run @param {string} seq @param {number} index @param {string} what */
  framePath(run, seq, index, what) {
    return `runs/${enc(run)}/frames/${enc(seq)}/${index}/${what}`;
  }

  /** @param {string} run @param {Record<string, any>} th @param {{signal?: AbortSignal}} [o] */
  capabilities(run, th, o) { return this.get(`runs/${enc(run)}/capabilities${qs(th)}`, o); }
  /** @param {string} run @param {Record<string, any>} th @param {{signal?: AbortSignal}} [o] */
  internals(run, th, o) { return this.get(`runs/${enc(run)}/internals${qs(th)}`, o); }
  /**
   * @param {string} run @param {string} seq @param {number} index
   * @param {{det?: number | null, slot?: number | null} & Record<string, any>} q @param {{signal?: AbortSignal}} [o]
   */
  trace(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'trace') + qs(q), o); }
  /** @param {string} run @param {string} seq @param {number} index @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  matching(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'matching') + qs(q), o); }
  /** @param {string} run @param {string} seq @param {number} index @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  funnel(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'funnel') + qs(q), o); }
  /** @param {string} run @param {string} seq @param {number} index @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  dn(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'dn') + qs(q), o); }
  /** @param {string} run @param {string} seq @param {number} index @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  contrib(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'contrib') + qs(q), o); }
  /** FP trace signatures of the run (W20). @param {string} run @param {Record<string, any>} th @param {{signal?: AbortSignal, onJob?: (job: any) => void}} [o] */
  signatures(run, th, o) { return this.get(`runs/${enc(run)}/signatures${qs(th)}`, o); }
  /** FP clusters by signature (W20). @param {string} run @param {Record<string, any>} q @param {{signal?: AbortSignal, onJob?: (job: any) => void}} [o] */
  clusters(run, q, o) { return this.get(`runs/${enc(run)}/fp-clusters${qs(q)}`, o); }
  /** FPs similar to one detection (W20). @param {string} run @param {string} seq @param {number} index @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  similar(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'similar') + qs(q), o); }
  /** Trace diff run A vs run_b (W21). @param {string} run @param {string} seq @param {number} index @param {Record<string, any>} q @param {{signal?: AbortSignal}} [o] */
  diff(run, seq, index, q, o) { return this.get(this.framePath(run, seq, index, 'diff') + qs(q), o); }
}
