// @ts-check
/**
 * Client for /api/x/launcher/... (W34 Run Control). Nothing is cached: runs and logs change every second.
 * Errors become ApiError with the backend envelope message and code.
 */
import { ApiError } from '../../api/client.js';

export class LauncherApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} path @param {Record<string, any>} [q] */
  url(path, q) {
    const qs = q ? Object.entries(q).filter(([, v]) => v !== undefined && v !== null)
      .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`).join('&') : '';
    return `${this.base}/api/x/launcher/${path}${qs ? `?${qs}` : ''}`;
  }

  /** @param {string} method @param {string} path @param {any} [body] @param {{signal?: AbortSignal, q?: Record<string, any>, text?: boolean}} [o] */
  async call(method, path, body, o = {}) {
    const url = this.url(path, o.q);
    /** @type {any} */ const init = { method, signal: o.signal, cache: 'no-store' };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { 'Content-Type': 'application/json' };
    }
    const res = await this.fetch(url, init);
    const text = await res.text();
    /** @type {any} */ let data = null;
    if (!o.text || !res.ok) { try { data = text ? JSON.parse(text) : null; } catch { data = null; } }
    if (!res.ok) {
      const env = data && data.error ? data.error : null;
      const err = new ApiError(env ? env.message : `${res.status} ${res.statusText}`, res.status, url);
      err.code = env ? env.code : null;
      throw err;
    }
    return o.text ? text : data;
  }

  catalog() { return this.call('GET', 'catalog'); }
  /** @param {{signal?: AbortSignal}} [o] */
  runs(o) { return this.call('GET', 'runs', undefined, { ...o, q: { limit: 60 } }); }
  /** @param {string} run @param {number} offset @param {{signal?: AbortSignal}} [o] */
  log(run, offset, o) { return this.call('GET', 'log', undefined, { ...o, q: { run, offset } }); }
  /** @param {string} id */
  job(id) { return this.call('GET', 'job', undefined, { q: { id } }); }
  /** @param {string} run @param {string} path */
  file(run, path) { return this.call('GET', 'file', undefined, { q: { run, path }, text: true }); }
  /** @param {string} command @param {Record<string, string>} params */
  preview(command, params) { return this.call('POST', 'preview', { command, params }); }
  /** Which folder a run with these options would write to, in words. @param {string} command @param {Record<string, string>} params */
  resultsFolder(command, params) { return this.call('POST', 'results_folder', { command, params }); }
  /** @param {string} command @param {Record<string, string>} params @param {boolean} [force] */
  start(command, params, force = false) { return this.call('POST', 'start', { command, params, force }); }
  /** @param {string} run */
  stop(run) { return this.call('POST', 'stop', { run }); }
  /** @param {string} job */
  dismissJob(job) { return this.call('POST', 'dismiss_job', { job }); }
  /** With a recording (its key) also which runs have it. What each overnight run evaluated and where it is: {nights: {name: {folder, recordings, evaluated, left_out, frames, boxes, models, can_delete, why}}} */
  nights(recording = '') { return this.call('GET', 'nights', undefined, recording ? { q: { recording } } : {}); }
  /** A results folder that was copied from another computer joins the nights: {added: [ids]}. @param {string} folder */
  nightAdd(folder) { return this.call('POST', 'night_add', { folder }); }
  /** Off the list again; its files stay. @param {string} id */
  nightForget(id) { return this.call('POST', 'night_forget', { id }); }
  /** The results folder of a night to the trash beside it; first with dryRun: its size. @param {string} run @param {boolean} [dryRun] */
  nightTrash(run, dryRun = true) { return this.call('POST', 'night_trash', { run, dry_run: dryRun }); }
  /** @param {string} run @param {string} trashId */
  nightRestore(run, trashId) { return this.call('POST', 'night_restore', { run, trash_id: trashId }); }
  /** The results of a night copied beside those of other nights: {store, base, run_ids}. Minutes for a large one. @param {string} run @param {string} [beside] the night whose place the copies share */
  nightCompare(run, beside = '') { return this.call('POST', 'night_compare', { run, beside }); }
  nightTrashList() { return this.call('GET', 'night_trash'); }
  /** Without a token the preview. @param {string} [confirm] */
  nightTrashEmpty(confirm) { return this.call('POST', 'night_trash_empty', confirm ? { confirm } : {}); }
  processes() { return this.call('GET', 'processes'); }
  stopStale() { return this.call('POST', 'processes/stop_stale', {}); }
  /** @param {string} run @param {string} capture */
  openCapture(run, capture) { return this.call('POST', 'open_capture', { run, capture }); }
  /** @param {number} limit @param {{signal?: AbortSignal}} [o] */
  runsPage(limit, o) { return this.call('GET', 'runs', undefined, { ...o, q: { limit } }); }
  /** Remote / local / mirror data of a config (17_data_source.sh; {state: probing | ready | error | unavailable}).
   * @param {string} config @param {string} [dataRoot] @param {string} [splitSha] @param {boolean} [refresh] */
  dataSource(config, dataRoot = '', splitSha = '', refresh = false) {
    return this.call('GET', 'data_source', undefined, { q: { config, data_root: dataRoot || undefined, split_sha: splitSha || undefined, refresh: refresh ? 1 : undefined } });
  }
  /** The folders the file browser may show (Browse… of the checkpoint / folder fields). */
  browseRoots() { return this.call('GET', 'browse_roots'); }
  /** One folder (metadata only). @param {string} path
   * @param {{sort?: string, dir?: string, q?: string, only?: string, hidden?: boolean, offset?: number, limit?: number}} [o]
   * @param {{signal?: AbortSignal}} [opt] */
  browse(path, o = {}, opt) {
    return this.call('GET', 'browse', undefined, { ...opt, q: { path, sort: o.sort, dir: o.dir, q: o.q || undefined, only: o.only || undefined, hidden: o.hidden ? 1 : undefined, offset: o.offset || undefined, limit: o.limit } });
  }
  /** The newest checkpoints under the roots ({state: scanning | ready | error | unavailable, items}).
   * @param {boolean} [refresh] */
  checkpoints(refresh = false) { return this.call('GET', 'checkpoints', undefined, { q: { refresh: refresh ? 1 : undefined } }); }
  /** Which head-only re-run presets the run's sensors allow. @param {string} run */
  replayPresets(run) { return this.call('GET', 'replay_presets', undefined, { q: { run } }); }
  /** @param {string} run */
  size(run) { return this.call('GET', 'size', undefined, { q: { run } }); }
  /** @param {string} run @param {boolean} [force] */
  rerun(run, force = false) { return this.call('POST', 'rerun', { run, force }); }
  /** The options a run was started with ({run, command, values}); an error for a run started in a terminal. @param {string} run */
  runValues(run) { return this.call('GET', 'run_values', undefined, { q: { run } }); }
  /** The Recent setups for the form of a command, each with whether its files still exist and whether it fits.
   * @param {string} command @param {{signal?: AbortSignal}} [o] */
  setups(command, o) { return this.call('GET', 'setups', undefined, { ...o, q: { command } }); }
  /** @param {string} id @param {boolean} pinned */
  pinSetup(id, pinned) { return this.call('POST', 'setups/pin', { id, pinned }); }
  /** One setup, or every unpinned one. @param {string | {all: true, pinnedToo?: boolean}} what */
  forgetSetup(what) {
    return this.call('POST', 'setups/forget', typeof what === 'string' ? { id: what } : { all: true, pinned_too: what.pinnedToo === true });
  }
  /** One-time move of this browser's Source-per-config memory. @param {Record<string, string>} sourceByConfig */
  importSources(sourceByConfig) { return this.call('POST', 'setups/import', { source_by_config: sourceByConfig }); }
  /** @param {string[]} runs @param {boolean} includeData @param {boolean} dryRun */
  deleteRuns(runs, includeData, dryRun) { return this.call('POST', 'delete', { runs, include_data: includeData, dry_run: dryRun }); }
}
