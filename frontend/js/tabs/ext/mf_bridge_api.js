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

  /** Setup facts: places looked at, environment, command candidates. @param {string} [folder] preview candidates of this folder @param {AbortSignal} [signal] */
  setup(folder, signal) { return this.req('GET', `setup${folder ? `?folder=${encodeURIComponent(folder)}` : ''}`, undefined, signal); }

  /** Bounded search for Model Forensic folders (can take a couple of seconds). */
  detect() { return this.req('GET', 'setup/detect'); }

  /** Sub-folders of a folder for the picker. @param {string} [path] */
  browse(path) { return this.req('GET', `setup/browse${path ? `?path=${encodeURIComponent(path)}` : ''}`); }

  /** Save: {path?, command_id?, cache_dir?} ('' / 'auto' clears). A command string is never sent. @param {{path?: string, command_id?: string, cache_dir?: string, checkpoint_dir?: string}} body */
  save(body) { return this.req('POST', 'setup', body); }

  /** Remove the values written here. @param {string[]} [keys] */
  clear(keys) { return this.req('POST', 'setup/clear', keys ? { keys } : {}); }

  /** Start the program with --help. @param {string} [commandId] a candidate id; none = the current command */
  test(commandId) { return this.req('POST', 'setup/test', commandId ? { command_id: commandId } : {}); }

  /** The owner allows this program (full path shown in the tab) to be run. @param {string} [commandId] a candidate id; none = the current program */
  confirm(commandId) { return this.req('POST', 'setup/confirm', commandId ? { command_id: commandId } : {}); }

  /** Move an unreadable config/mf.local.toml aside. */
  repair() { return this.req('POST', 'setup/repair', {}); }

  /** "Choose files": mf download --list as a short job. @param {string} runId */
  list(runId) { return this.req('POST', 'list', { run_id: runId }); }

  /** The remote files of the last list of a run. @param {string} runId */
  files(runId) { return this.req('GET', `files?run=${encodeURIComponent(runId)}`); }

  /** Download exactly these files (addresses from the last list of the run, at most 50). @param {string} runId @param {string[]} paths */
  downloadFiles(runId, paths) { return this.req('POST', 'download_files', { run_id: runId, paths }); }

  /** Put a downloaded checkpoint into the checkpoint folder as <run name>_<file>. @param {string} runId @param {string} path a path of the run's checkpoint list @param {'ask' | 'replace' | 'keep'} [onConflict] */
  exportCkpt(runId, path, onConflict = 'ask') { return this.req('POST', 'export', { run_id: runId, path, on_conflict: onConflict }); }

  /** "What will it fetch?": mf download --plan as a short job (nothing is downloaded). @param {string} runId @param {string} profile */
  plan(runId, profile) { return this.req('POST', 'plan', { run_id: runId, profile }); }

  /** Find runs in Model Forensic's index (mf search; no job). @param {string} query @param {number} [limit] @param {AbortSignal} [signal] */
  search(query, limit, signal) { return this.req('POST', 'search', limit ? { query, limit } : { query }, signal); }

  /** mf sync as a job: update Model Forensic's run index from Azure ML. */
  sync() { return this.req('POST', 'sync', {}); }

  /** mf doctor (--live) as a job. @param {boolean} [live] */
  doctor(live = true) { return this.req('POST', 'doctor', { live }); }
}
