// @ts-check
/**
 * "Build scene facts (no model)" in Run Control: the ways to it (the Results store card, the Sensor state folder form) and the way back
 * ("Use this store" when the job has finished). Pure logic; the page code calls it (tests/frontend/test_scene_facts.js).
 *
 * The job (commands/64_scene_facts.sh) prints one line  SCENE_FACTS_USE {"store": ..., "data": ..., "split": ...}  at its end.
 */

export const FACTS_COMMAND = 'scene_facts';
const USE_TAG = 'SCENE_FACTS_USE ';
const SPLITS = ['TEST', 'VAL', 'TRAIN', 'TINY_VAL', 'TINY_TEST'];

/** The Run Control split name of a split folder name ("train" -> "TRAIN"), '' when the form has no such split. @param {string} name */
export function formSplit(name) {
  const s = String(name || '').trim().toUpperCase();
  const alias = /** @type {Record<string, string>} */ ({ VALIDATION: 'VAL', TRAINING: 'TRAIN' });
  const v = alias[s] || s;
  return SPLITS.includes(v) ? v : '';
}

/**
 * Put the known folders into Run Control's form for "Build scene facts" and choose that command (the launcher tab's remembered state;
 * "touched" keeps an automatic Recent setup from overwriting it). Empty values are not written. The mode is always the safe one: Check.
 * @param {Record<string, any>} launcherState ctx.tabState('launcher') @param {{store?: string, data?: string, split?: string}} known
 */
export function applyToLauncher(launcherState, known) {
  const put = /** @type {Record<string, string>} */ ({ FACTS_MODE: 'check' });
  if (known.store) put.FACTS_STORE = known.store;
  if (known.data) put.FACTS_DATA = known.data;
  const split = formSplit(known.split || '');
  if (split) put.FACTS_SPLIT = split;
  launcherState.command = FACTS_COMMAND;
  launcherState.values = launcherState.values || {};
  launcherState.touched = launcherState.touched || {};
  launcherState.values[FACTS_COMMAND] = { ...(launcherState.values[FACTS_COMMAND] || {}), ...put };
  launcherState.touched[FACTS_COMMAND] = true;
  return put;
}

/** The last SCENE_FACTS_USE line of a log: {store, data, split} or null. @param {string} text */
export function factsUseOf(text) {
  const at = String(text || '').lastIndexOf(USE_TAG);
  if (at < 0) return null;
  const line = text.slice(at + USE_TAG.length).split('\n')[0].trim();
  try {
    const o = JSON.parse(line);
    return o && typeof o.store === 'string' && o.store ? { store: o.store, data: String(o.data || ''), split: String(o.split || '') } : null;
  } catch { return null; }
}

/** The settings "Use this store" saves (through the same route as the folder form). @param {{store: string, data: string, split: string}} use */
export function useSettings(use) {
  /** @type {Record<string, any>} */ const v = { 'sensor_state.enabled': true, 'sensor_state.store_folder': use.store };
  if (use.data) v['sensor_state.dataset_folder'] = use.data;
  if (use.split) v['sensor_state.split'] = use.split;
  return v;
}
