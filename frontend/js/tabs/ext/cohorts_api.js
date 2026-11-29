// @ts-check
/**
 * Client for the 'evidence' backend extension (/api/x/evidence/..., backend/gtdebug_backend/ext/evidence.py).
 * Goes through ApiClient._send so errors use the same ApiError envelope as the core routes.
 */

const BASE = '/api/x/evidence';
/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

export class EvidenceApi {
  /** @param {import('../../api/client.js').ApiClient} client */
  constructor(client) {
    this.client = client;
  }

  /** @param {string} method @param {string} path @param {any} [body] @param {AbortSignal} [signal] */
  _call(method, path, body, signal) {
    return /** @type {any} */ (this.client)._send(method, BASE + path, undefined, body, 'json', signal);
  }

  /** @param {AbortSignal} [signal] */
  info(signal) { return this._call('GET', '', undefined, signal); }
  /** @param {AbortSignal} [signal] */
  datasets(signal) { return this._call('GET', '/datasets', undefined, signal); }
  /** @param {AbortSignal} [signal] */
  examples(signal) { return this._call('GET', '/examples', undefined, signal); }
  /** @param {string} dv @param {AbortSignal} [signal] */
  manifest(dv, signal) { return this._call('GET', `/datasets/${enc(dv)}`, undefined, signal); }
  /** @param {string} dv @param {AbortSignal} [signal] */
  schema(dv, signal) { return this._call('GET', `/datasets/${enc(dv)}/schema`, undefined, signal); }
  /** @param {string} dv @param {AbortSignal} [signal] */
  models(dv, signal) { return this._call('GET', `/datasets/${enc(dv)}/models`, undefined, signal); }
  /** @param {string} dv @param {AbortSignal} [signal] */
  matchConfigs(dv, signal) { return this._call('GET', `/datasets/${enc(dv)}/match-configs`, undefined, signal); }
  /** @param {string} dv @param {string} sql @param {number} [limit] @param {AbortSignal} [signal] */
  query(dv, sql, limit = 1000, signal) { return this._call('POST', `/datasets/${enc(dv)}/query`, { sql, limit }, signal); }
  /** @param {string} dv @param {AbortSignal} [signal] */
  cohorts(dv, signal) { return this._call('GET', `/datasets/${enc(dv)}/cohorts`, undefined, signal); }
  /** @param {string} dv @param {string} id @param {{title?: string, where: string, fp_where?: string | null, description?: string}} body */
  saveCohort(dv, id, body) { return this._call('PUT', `/datasets/${enc(dv)}/cohorts/${enc(id)}`, body); }
  /** @param {string} dv @param {string} id */
  deleteCohort(dv, id) { return this._call('DELETE', `/datasets/${enc(dv)}/cohorts/${enc(id)}`); }
  /** @param {string} dv @param {any} body @param {AbortSignal} [signal] */
  cohortEval(dv, body, signal) { return this._call('POST', `/datasets/${enc(dv)}/cohort-eval`, body, signal); }
  /** @param {string} dv @param {any} body @param {AbortSignal} [signal] */
  forensics(dv, body, signal) { return this._call('POST', `/datasets/${enc(dv)}/forensics`, body, signal); }
  /** @param {{runs: string[], dataset_version: string, match_configs?: string[], dry_run?: boolean}} body */
  materialize(body) { return this._call('POST', '/materialize', body); }
}
