// @ts-check
/** Settings > Paths & variables, the pure part: the words of a check, the state of the Model Forensic bridge, the search of the variables. */

/** @typedef {{state: 'found' | 'missing' | 'wrong', text: string}} Check */
/** @typedef {{name: string, help: string, value: string, source: string, layers: {source: string, value: string}[], own: boolean, editable: boolean, why: string}} Variable */

const BADGE = /** @type {const} */ ({ found: ['Found', 'tp'], missing: ['Missing', 'warn'], wrong: ['Wrong', 'fp'] });

/** ``value`` empty = nothing is set, which is no fault. @param {Check} check @param {string} [value] @returns {{label: string, kind: string}} */
export function checkBadge(check, value) {
  if (value === '' && check.state === 'missing') return { label: 'Not set', kind: '' };
  const [label, kind] = BADGE[check.state] || BADGE.missing;
  return { label, kind };
}

/** The bridge's own status (GET /api/x/mf_bridge/status) as a check; its rules are not repeated here. @param {any} s @returns {Check} */
export function mfCheck(s) {
  if (!s || !s.enabled) return { state: 'missing', text: 'Switched off in Settings.' };
  if (!s.found) return { state: 'missing', text: s.reason || 'No Model Forensic folder is set.' };
  if (!s.available || s.runnable === false) return { state: 'wrong', text: s.reason || 'Found, but it cannot be started.' };
  if (s.needs_confirm && !s.confirmed) return { state: 'wrong', text: 'Found. Its program waits for your confirmation on its card.' };
  return { state: 'found', text: 'Ready.' };
}

/** Every word in the name, the text, the shown value or the source. @param {Variable[]} rows @param {string} q */
export function filterVariables(rows, q) {
  const words = String(q || '').toLowerCase().split(/\s+/).filter(Boolean);
  return (rows || []).filter((r) => {
    const hay = `${r.name} ${r.help} ${r.value} ${r.source} ${r.own ? 'own' : ''}`.toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

/** "Also set in: env.local.sh (x), shell (y)", '' when only one place sets it. @param {Variable} r */
export function losingText(r) {
  const rest = (r.layers || []).slice(1);
  return rest.length ? `Also set in ${rest.map((l) => `${l.source} (${l.value || 'empty'})`).join(', ')}` : '';
}

// the last two are the capture adapter's own refusals (adapters/capture/gtdebug_capture/safety.py)
const NEEDS_PROJECT = /reference project \(evaluate\.py\) was not found|set the reference path|the reference path is not configured|configured reference path .+ does not exist here/;
/** Does this log say that the model project folder is missing or wrong? @param {string} log */
export const needsProject = (log) => NEEDS_PROJECT.test(String(log || ''));

/**
 * Another results store: the results folder of one model that is open stays only when it belongs to the new store (its scene facts are in it).
 * @param {string} folder @param {{key: string, put: (patch: Record<string, any>) => Promise<any>, status: () => Promise<any>}} o ``key`` the setting of the store
 * @returns {Promise<string>} what else was changed, '' = nothing
 */
export async function saveStore(folder, o) {
  await o.put({ [o.key]: folder.trim() });
  const store = ((await o.status()) || {}).store;
  if (!store || store.results !== 'other') return '';
  await o.put({ 'sensor_state.results_folder': '' });
  return 'The results folder of one model that was open belongs to another store and is closed now.';
}

/** Open Settings on this page. @param {{tabState: (id: string) => any, navigate: (tab: string) => void}} ctx */
export function openPaths(ctx) {
  Object.assign(ctx.tabState('settings'), { cat: 'paths', q: '' });
  ctx.navigate('settings');
}
