// @ts-check
/** Scorecard: where a click leads. The other pages are told through their remembered state, as the next-step bar of Run Control does. */
import { toast } from '../components/ui.js';
import { worstSequence } from './scorecard_logic.js';
import { forKind, refusal } from './ext/metrics_logic.js';
import { playModel } from './ext/play_model.js';
import { SensorStateApi } from './ext/sensor_state_api.js';
import { isAbortError } from '../core/util.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

/**
 * The weak spots or the query view of a model in "Weak spots & queries".
 * @param {AppContext} ctx @param {{a: string, b?: string | null, more?: string[], mode: 'weak' | 'query', kind?: string, text?: string, list?: string, why?: string,
 *   run?: 'a' | 'b', weakTab?: string, distance?: number}} o more: a third and fourth model (query view); why: one reason of the misses; run: whose list, of two
 */
export function openCohorts(ctx, { a, b = null, more = [], mode, kind = '', text = '', list = '', why = '', run = 'a', weakTab = '', distance = 2 }) {
  const tab = ctx.tabState('cohorts');
  tab.source = 'sensor_state';
  tab.metrics = { ...(tab.metrics || {}), a, b: b || '', more, back: null, mode, weakTab, text, name: '', list, why, run: b ? run : 'a', page: 0, score: null, distance, any: false, kind, set: '' };
  ctx.navigate('cohorts');
}

/** The player with every sequence this model has results for. @param {AppContext} ctx @param {string} model match set id @param {string} title its name @param {string[]} [beside] more models to draw with it */
export async function playAll(ctx, model, title, beside = [], recording = '') {
  try { await playModel(ctx, model, { title, beside, recording: recording || null }); } catch (err) { toast(`Cannot play the results: ${/** @type {any} */ (err).message || err}`, 'error'); }
}

/**
 * The player on the recording in which this model misses the most. Asked only on the click.
 * @param {AppContext} ctx @param {string} model match set id @param {string} title its name @param {string} [kind] label kind shown @param {string} [client] @param {AbortSignal} [signal]
 */
export async function openWorstSequence(ctx, model, title, kind = '', client = 'scorecard_worst', signal = undefined) {
  const api = new SensorStateApi(ctx.client.base || '');
  try {
    const got = await api.post('metrics/run', { text: '', runs: [model], score: null, distance: 2, any_class: false, by: 'recording_key', label_kind: '', sensor_set: '', client }, signal);
    const doc = forKind(got.answer, kind);
    const key = worstSequence(doc && doc.answers && doc.answers[0]);
    if (!key) { toast('No sequence has a missed object.', 'info'); return; }
    await playModel(ctx, model, { title, recording: key }, api);
  } catch (err) {
    if (!isAbortError(err)) toast(refusal(/** @type {any} */ (err), '').message, 'error');
  }
}
