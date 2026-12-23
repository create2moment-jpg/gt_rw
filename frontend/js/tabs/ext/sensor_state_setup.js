// @ts-check
/** First start and settings of the sensor state: the two folders and the split, saved through the settings route (the backend checks them). */
import { h, clear } from '../../core/util.js';
import { errorText } from './sensor_state_logic.js';

/**
 * @param {{status: any, api: import('./sensor_state_api.js').SensorStateApi, close: (() => void) | null, saved: () => void, buildFacts?: (known: {store: string, data: string, split: string}) => void}} o
 *   close null: nothing to go back to; buildFacts: opens Run Control's "Build scene facts" with the folders typed here
 */
export function setupForm(o) {
  const cfg = (o.status && o.status.settings) || {};
  const field = (/** @type {string} */ label, /** @type {string} */ hint, /** @type {string} */ value, /** @type {string} */ ph) => {
    const input = /** @type {HTMLInputElement} */ (h('input', { type: 'text', class: 'input', value: value || '', placeholder: ph, spellcheck: 'false', autocomplete: 'off' }));
    return { input, row: h('label', { class: 'ss-form-row' }, h('span', null, h('b', null, label), h('small', null, hint)), input) };
  };
  const store = field('Results store', 'The folder with catalog and objects in it: scene facts and model boxes.', cfg.store_folder, 'folder on this computer');
  const results = field('Results folder of one model', 'Only for a model run with "Sensor state, read-only". Empty: the results in the store above.', cfg.results_folder, 'empty = none');
  const data = field('Original dataset', 'Its recordings are played from here. Read only, nothing is copied.', cfg.dataset_folder, 'folder on this computer');
  const split = field('Split', 'Part of the dataset the store was built from.', cfg.split || 'train', 'train');
  const msg = h('div', { class: 'ss-form-msg', role: 'status' });
  const facts = o.buildFacts ? h('button', { class: 'btn', type: 'button', title: 'No store yet, or no scene facts in it: build them from the original data (no model needed)',
    onclick: () => o.buildFacts && o.buildFacts({ store: store.input.value.trim(), data: data.input.value.trim(), split: split.input.value.trim() }) }, 'Build scene facts …') : null;
  const save = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn btn-primary', type: 'submit' }, 'Open'));
  const problem = (/** @type {any} */ st) => {
    if (!st.store || st.store.state !== 'ok') return (st.store && st.store.message) || 'The store cannot be read.';
    if (st.dataset && !['set', 'not_set'].includes(st.dataset.state)) return st.dataset.message;
    return '';
  };
  const form = h('form', { class: 'ss-form', onsubmit: async (/** @type {Event} */ e) => {
    e.preventDefault();
    save.disabled = true;
    clear(msg);
    msg.append('Checking the folders …');
    try {
      const strip = (/** @type {HTMLInputElement} */ i) => i.value.trim().replace(/^"(.*)"$/, '$1');     // a path copied from the file manager comes in quotes
      await o.api.saveSettings({ 'sensor_state.enabled': true, 'sensor_state.store_folder': strip(store.input), 'sensor_state.results_folder': strip(results.input), 'sensor_state.dataset_folder': strip(data.input), 'sensor_state.split': strip(split.input) || 'train' });
      const bad = problem(await o.api.status(new AbortController().signal));
      if (!bad) { o.saved(); return; }
      msg.textContent = bad;
    } catch (err) { msg.textContent = errorText(err); }
    save.disabled = false;
  } },
  h('div', { class: 'ss-title' }, 'Sensor state'),
  h('p', { class: 'dim' }, 'Shows the stored facts of every labelled object (visibility, lane, points per sensor) on the original recordings.'),
  store.row, results.row, data.row, split.row, msg,
  h('details', { class: 'ss-why' }, h('summary', null, 'No store yet?'), h('p', null, 'Build one from the dataset with the sensor_state command line, then enter its folder above:'),
    h('code', null, 'python -m sensor_state build --plugin NAME --reader NAME --data <dataset folder> --out <store folder>')),
  h('div', { class: 'ss-form-actions' }, facts, o.close ? h('button', { class: 'btn', type: 'button', onclick: () => o.close && o.close() }, 'Cancel') : null, save));
  return form;
}
