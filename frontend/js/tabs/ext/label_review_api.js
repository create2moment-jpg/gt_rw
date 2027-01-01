// @ts-check
/** Client for /api/x/label_review/... (backend ext/label_review.py): the cases to judge, one answer, the state of all rules, the list for the label team. */
import { isAbortError } from '../../core/util.js';
import { SensorStateApi } from './sensor_state_api.js';

const BUSY_MS = 2000;

/** What is judged. @typedef {{source: string, rule: string, label_kind: string | null, order: 'random' | 'largest'}} Want */

export class LabelReviewApi extends SensorStateApi {
  /** @param {string} base @param {typeof fetch} [fetchImpl] */
  constructor(base, fetchImpl) { super(base, fetchImpl); this.client = `label_review_${Math.random().toString(36).slice(2, 10)}`; }

  /** @param {string} path @param {any} [params] */
  url(path, params) { return super.url(path, params).replace('/api/x/sensor_state', '/api/x/label_review'); }

  /** Like `post`; while the numbers of another page are calculated it waits and asks again. @param {string} path @param {Record<string, any>} doc @param {AbortSignal} signal */
  async ask(path, doc, signal) {
    for (;;) {
      try { return await this.post(path, { ...doc, client: this.client }, signal); } catch (err) {
        if (isAbortError(err) || signal.aborted || /** @type {any} */ (err).code !== 'busy') throw err;
        await new Promise((done) => setTimeout(done, BUSY_MS));
        if (signal.aborted) throw err;
      }
    }
  }

  /** The labels judged wrong, as a CSV file. @param {string} usage train | test @param {AbortSignal} signal @returns {Promise<Blob>} */
  async csv(usage, signal) {
    const url = this.url('export', { usage, client: this.client }), res = await this.fetch(url, { method: 'GET', signal });
    if (!res.ok) throw await this._fail(res, url);
    return res.blob();
  }
}
