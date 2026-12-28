// @ts-check
/** Following a matching (backend `metrics/match`) until it ends: the metrics view and the Overview start one and wait for it in the same way. */
import { h, isAbortError } from '../../core/util.js';

const EVERY_MS = 700;

/**
 * @param {{get: (path: string, query?: any, signal?: AbortSignal) => Promise<any>}} api @param {any} job its first state @param {(job: any) => void} shown called with every state
 * @param {AbortSignal} signal the page is left: the matching goes on, nobody waits @returns {Promise<any>} the last state; null when the page was left
 */
export async function followMatch(api, job, shown, signal) {
  shown(job);
  while (job.state === 'running') {
    await new Promise((r) => setTimeout(r, EVERY_MS));
    if (signal.aborted) return null;
    try { job = await api.get('metrics/match', undefined, signal); } catch (err) { if (isAbortError(err)) return null; continue; }
    shown(job);
  }
  return signal.aborted ? null : job;
}

/** The words of a matching that runs, with the way to stop it. @param {any} api @param {any} job */
export const runningMatch = (api, job) => [h('span', null, `Matching, without the GPU \u2026 ${Math.round(job.seconds || 0)} s`), h('span', { class: 'spacer' }),
  h('button', { class: 'btn btn-sm', type: 'button', onclick: () => api.post('metrics/match/cancel', {}).catch(() => {}) }, 'Stop')];
