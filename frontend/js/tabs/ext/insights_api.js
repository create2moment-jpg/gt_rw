// @ts-check
/**
 * Thin client for /api/x/insights/... (not cached: results change when studies run). Errors become ApiError
 * with the backend envelope message, status and code.
 */
import { ApiError } from '../../api/client.js';
import { fetchJobOps, withJobs } from '../../api/jobs.js';

/** @param {Record<string, any> | null | undefined} params */
function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) if (v !== undefined && v !== null && v !== '') p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : '';
}

export class InsightsApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /**
   * One request; a 202 (POST run: a W32 background job) is polled until done and the request repeated (api/jobs.js).
   * @param {string} method @param {string} path @param {any} [body]
   * @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o]
   */
  async req(method, path, body, o = {}) {
    const url = `${this.base}/api/x/insights/${path}`;
    const send = async () => {
      const res = await this.fetch(url, {
        method, headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined, signal: o.signal,
      });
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
      return { status: res.status, body: data };
    };
    return withJobs(send, { ...fetchJobOps(this.fetch, this.base), signal: o.signal, onProgress: o.onJob, cancelOnAbort: o.cancelOnAbort });
  }

  studies() { return this.req('GET', 'studies'); }
  prompts() { return this.req('GET', 'prompts'); }
  health() { return this.req('GET', 'health'); }
  config() { return this.req('GET', 'config'); }
  /** @param {string} run @param {string | null} [runB] */
  applicable(run, runB) { return this.req('GET', `applicable/${encodeURIComponent(run)}${qs({ run_b: runB && runB !== run ? runB : null })}`); }
  /** @param {any} body @param {{signal?: AbortSignal, onJob?: (job: any) => void, cancelOnAbort?: boolean}} [o] */
  run(body, o) { return this.req('POST', 'run', body, o); }
  /** @param {string} run @param {string | null} runB @param {Record<string, any>} [params] */
  results(run, runB, params) { return this.req('GET', `results/${encodeURIComponent(run)}${qs({ run_b: runB && runB !== run ? runB : null, ...params })}`); }
  /** @param {string} run @param {string | null} runB @param {Record<string, any>} [params] */
  exportDoc(run, runB, params) { return this.req('GET', `export/${encodeURIComponent(run)}${qs({ run_b: runB && runB !== run ? runB : null, ...params })}`); }
  /**
   * Label review table of a run (all rows by default; ``limit`` 0 = no limit).
   * @param {string} run @param {{limit?: number, min_score?: number}} [opts]
   */
  labels(run, opts) { return this.req('GET', `labels/${encodeURIComponent(run)}${qs({ limit: 0, min_score: 1, ...opts })}`); }
  /** @param {any} body */
  context(body) { return this.req('POST', 'context', body); }
  /** @param {any} body */
  chat(body) { return this.req('POST', 'chat', body); }
  /** @param {string} promptId @param {Record<string, any>} values */
  render(promptId, values) { return this.req('POST', 'prompts/render', { prompt_id: promptId, values }); }
}
