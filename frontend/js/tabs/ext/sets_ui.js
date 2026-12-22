// @ts-check
/**
 * Sensor sets, the parts every page uses: the dropdown, the chip, the help and the sentence for an old store. The words are sets_logic.js.
 * The sets and the set of every run: GET /api/x/sensor_state/metrics/sets; a change: POST metrics/sets/assign (the run does not change).
 */
import { h } from '../../core/util.js';
import { BORDER, OLD_STORE, chipOf, helpText, noDot, options, selectionOf } from './sets_logic.js';

/** @param {import('./sensor_state_api.js').SensorStateApi} api @param {AbortSignal} [signal] @returns {Promise<import('./sets_logic.js').Listing | null>} null: the sets are not there (the module is missing) */
export async function loadSets(api, signal) {
  try {
    const doc = await api.get('metrics/sets', undefined, signal);
    return doc && Array.isArray(doc.sets) && Array.isArray(doc.runs) ? doc : null;
  } catch (err) { if (/** @type {any} */ (err).name === 'AbortError') throw err; return null; }
}

/**
 * The dropdown "Sensor set". @param {import('./sets_logic.js').Listing | null} listing @param {string} value @param {(v: string) => void} onChange
 * @param {{label?: string, own?: boolean, id?: string}} [o] own: offer "the model's own" and "as built" (a choice for the asking), else only the sets
 */
export function setSelect(listing, value, onChange, o = {}) {
  const all = options(listing), list = o.own === false ? all.filter((x) => x.value && x.value !== 'as-built') : all;
  const el = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': o.label || 'Sensor set', id: o.id || null, onchange: () => onChange(el.value) },
    list.map((x) => h('option', { value: x.value, title: x.title }, x.label))));
  if (value && value !== 'as-built' && !list.some((x) => x.value === value)) {          // a set that is gone: shown as what it is, never as another one
    const gone = h('option', { value, disabled: true }, `${value} (not usable)`);
    el.insertBefore(gone, el.firstChild);
    el.value = value;
    return el;
  }
  el.value = list.some((x) => x.value === value) ? value : list[0].value;
  return el;
}

/** The chip of an answer; null without the field (an older module). @param {any} info the field `sensor_set` of an answer */
export function chip(info) {
  const c = chipOf(info);
  return c ? h('span', { class: 'badge badge-neutral st-chip', title: c.title, tabindex: '0' }, c.text) : null;
}

/** "Objects chosen with: ..." in a comparison, with the warning when the runs' sets differ. @param {any} info */
export function selectionLine(info) {
  const s = selectionOf(info);
  if (!s) return null;
  const text = info.selection && info.selection.text;
  return h('span', { class: 'mx-selset', title: text || null }, s.text, s.differs && text ? h('small', null, ` · ${noDot(text)}`) : null);
}

/** The "?" of the dropdown: the sentence of section 5, shown on request. @param {import('./sets_logic.js').Listing | null} listing @param {string} chosen */
export function helpButton(listing, chosen) {
  const box = h('p', { class: 'mx-foot st-sethelp', hidden: true, role: 'note' }, helpText(listing, chosen));
  const btn = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn btn-icon', type: 'button', title: 'What a sensor set is, and what it is not', 'aria-label': 'What a sensor set is', 'aria-expanded': 'false',
    onclick: () => { box.hidden = !box.hidden; btn.setAttribute('aria-expanded', String(!box.hidden)); } }, '?'));
  return { button: btn, box };
}

/** An old store: the module's own message as it is (a refusal said it), else one plain sentence; the button follows the message: "match this model again" gives Prepare, else Build scene facts.
 * @param {() => void} build opens "Build scene facts ..." @param {string} [message] what the module said */
export function oldStoreNote(build, message = '') {
  const again = /match this model again/i.test(message);
  return h('span', { class: 'mx-field st-oldstore', role: 'status' }, message || OLD_STORE, h('button', { class: 'btn btn-sm', type: 'button', onclick: build }, again ? 'Prepare …' : 'Build scene facts …'));
}

export { BORDER, noDot };
