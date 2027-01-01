// @ts-check
/**
 * Results that were imported before subclasses counted as their main class (module sensor_state, DR-50): their buses, trucks, bicycles and motorbikes
 * carry names like `unknown_9` and count as wrong class. Matching the run again corrects it, without the GPU. This is the note with the button.
 */
import { h, clear } from '../../core/util.js';
import { followMatch, runningMatch } from './metrics_match.js';
import { errorText } from './sensor_state_logic.js';

export const isSubclass = (/** @type {string} */ name) => /^unknown_([5-9]|1[01])$/.test(name);
export const SUBCLASS_TEXT = 'Its bicycles, motorbikes, trucks and buses count as wrong class, so its numbers are too low.';
export const SUBCLASS_BUTTON = 'Count them right (no GPU)';

/** @param {{api: any, signal: AbortSignal, done: () => void}} o */
export function createSubclassFix({ api, signal, done }) {
  const el = h('div', { class: 'rl-fix', role: 'status', hidden: true });
  let busy = false, shown = '';

  /** @param {{id: string, name: string}[]} models */
  async function start(models) {
    busy = true;
    let failed = '';
    try {
      for (const m of models) {                                  // one after the other: the backend matches one at a time
        const end = await followMatch(api, await api.post('metrics/match', { match_set_id: m.id }), (job) => { if (job.state === 'running') clear(el).append(h('b', null, m.name), ...runningMatch(api, job)); }, signal);
        if (!end) return;
        if (end.state !== 'done') { failed = end.message || 'The matching did not finish.'; break; }
      }
    } catch (err) { if (signal.aborted) return; failed = errorText(err); }
    busy = false;
    shown = '';
    if (failed) { clear(el).append(h('span', null, failed), h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { start(models); } }, 'Try again')); shown = models.map((m) => m.id).join(); } else { el.hidden = true; done(); }
  }

  return { el,
    /** @param {{id: string, name: string}[]} models the shown ones with such boxes */
    show(models) {
      const now = models.map((m) => m.id).join();
      if (busy || now === shown) return;
      shown = now;
      el.hidden = !models.length;
      if (models.length) clear(el).append(h('span', null, h('b', null, models.map((m) => m.name).join(', ')), `: ${models.length > 1 ? SUBCLASS_TEXT.replace('Its', 'their').replace('its', 'their') : SUBCLASS_TEXT.replace('Its', 'its')}`),
        h('button', { class: 'btn btn-sm btn-primary', type: 'button', onclick: () => { start(models); } }, SUBCLASS_BUTTON));
    } };
}
