// @ts-check
/** Client for /api/x/storage/... (backend ext/storage.py, features/storage.md). Errors become ApiError with the backend envelope's message and code. */
import { ApiError } from '../../api/client.js';

const PATH = '/api/x/storage';

export class StorageApi {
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

  /** @param {AbortSignal} [signal] */
  root(signal) { return this.req('GET', '', undefined, signal); }
  /** The last scan, the live trash and the free space. @param {AbortSignal} [signal] */
  inventory(signal) { return this.req('GET', 'inventory', undefined, signal); }
  /** Start the background size scan. */
  scan() { return this.req('POST', 'scan', {}); }
  /** @param {string} runId @param {boolean} pinned */
  pin(runId, pinned) { return this.req('POST', 'pin', { run_id: runId, pinned }); }
  /** Move a run to the trash (atomic rename). @param {string} runId @param {boolean} [force] only for a run that looks live and is known to be stopped */
  trash(runId, force) { return this.req('POST', 'trash', { run_id: runId, ...(force ? { force: true } : {}) }); }
  /** @param {string} trashId */
  restore(trashId) { return this.req('POST', 'restore', { trash_id: trashId }); }
  /** Preview of the empty-trash selection (no confirm): {count, bytes, token}. @param {number | null} [olderThanDays] */
  emptyPreview(olderThanDays) { return this.req('POST', 'empty_trash', olderThanDays ? { older_than_days: olderThanDays } : {}); }
  /** Delete exactly the preview's entries; the token binds their ids and measured sizes. @param {string} token @param {string[]} ids */
  empty(token, ids) { return this.req('POST', 'empty_trash', { confirm: token, ids }); }
  /** @param {string} runId */
  slimPreview(runId) { return this.req('GET', `slim_preview?run=${encodeURIComponent(runId)}`); }
  /** @param {string} runId @param {string} token "<run id>:<bytes>" @param {boolean} [force] */
  slim(runId, token, force) { return this.req('POST', 'slim', { run_id: runId, confirm: token, ...(force ? { force: true } : {}) }); }
  /** Clear a regenerable cache (the resources layer's own clear). @param {string} scope */
  clearCache(scope) { return this.req('POST', 'clear_cache', { scope, dry_run: false }); }
}
