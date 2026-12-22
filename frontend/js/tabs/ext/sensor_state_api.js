// @ts-check
/**
 * Client for /api/x/sensor_state/... (backend ext/sensor_state.py, GET; POST only for the metrics). Keys go out, never paths. Errors become ApiError with the
 * backend's plain message (it names the setting to change).
 */
import { ApiError } from '../../api/client.js';

export class SensorStateApi {
  /** @param {string} base backend origin ('' = same origin) @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = fetchImpl || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} path @param {Array<[string, string]> | Record<string, any>} [params] */
  url(path, params) {
    const p = new URLSearchParams();
    const entries = Array.isArray(params) ? params : Object.entries(params || {});
    for (const [k, v] of entries) if (v !== undefined && v !== null && v !== '') p.append(k, String(v));
    const s = p.toString();
    return `${this.base}/api/x/sensor_state${path ? `/${path}` : ''}${s ? `?${s}` : ''}`;
  }

  /** @param {Response} res @param {string} url */
  async _fail(res, url) {
    let msg = `${res.status} ${res.statusText}`;
    /** @type {any} */ let env = null;
    try { const d = JSON.parse(await res.text()); env = d && d.error ? d.error : null; } catch { env = null; }
    if (env && env.message) msg = env.message;
    const err = new ApiError(msg, res.status, url);
    err.code = env ? env.code : null;
    /** @type {any} */ (err).details = env ? env.details : null;
    return err;
  }

  /** @param {string} path @param {Array<[string, string]> | Record<string, any>} [params] @param {AbortSignal} [signal] */
  async get(path, params, signal) {
    const url = this.url(path, params);
    const res = await this.fetch(url, { method: 'GET', signal });
    if (!res.ok) throw await this._fail(res, url);
    return res.json();
  }

  /** Calculate or save something (metrics/run, columns, cancel, queries, match). @param {string} path @param {Record<string, any>} doc @param {AbortSignal} [signal] */
  async post(path, doc, signal) {
    const url = this.url(path);
    const res = await this.fetch(url, { method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) });
    if (!res.ok) throw await this._fail(res, url);
    return res.json();
  }

  status(/** @type {AbortSignal} */ signal) { return this.get('', undefined, signal); }
  recordings(/** @type {string} */ version, /** @type {AbortSignal} */ signal) { return this.get('recordings', { version }, signal); }
  columns(/** @type {string} */ version, /** @type {AbortSignal} */ signal) { return this.get('columns', { version }, signal); }
  rows(/** @type {Array<[string, string]>} */ query, /** @type {AbortSignal} */ signal) { return this.get('rows', query, signal); }
  /** @param {string} version @param {string} key @param {string} recording @param {AbortSignal} signal @param {string} [sensorSet] the facts as this sensor set sees them ('' = as stored) */
  object(version, key, recording, signal, sensorSet = '') {
    return this.get('object', { version, object_key: key, recording_key: recording, sensor_set: sensorSet }, signal);
  }
  /** Save the folders and switches (the backend validates them). @param {Record<string, any>} values */
  async saveSettings(values) {
    const url = `${this.base}/api/settings`;
    const res = await this.fetch(url, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ values }) });
    if (!res.ok) throw await this._fail(res, url);
    return res.json();
  }
}
