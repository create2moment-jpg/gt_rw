// @ts-check
/** The search for missing labels in words (no DOM). Nothing is counted here: the numbers are those of the backend. */

export const SOURCE = 'missing_labels';
const REASONS = /** @type {Record<string, string>} */ ({
  older_scene_facts: 'was matched to older scene facts', ignore_areas: 'was matched before ignore areas were left out', distance: 'was not matched with 2 m',
});
const num = (/** @type {number} */ v) => v.toLocaleString('en-US');
const n = (/** @type {number} */ k, /** @type {string} */ one) => `${num(k)} ${one}${k === 1 ? '' : 's'}`;

/** @param {{name: string}[]} models */
export const modelsText = (models) => list(models.map((m) => m.name));
/** @param {string[]} names */
const list = (names) => (names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);

/** A run that matching again does not help. @param {{name: string, reason: string}} m */
export const leftOutText = (m) => `${m.name} ${m.reason === 'no_config_name' ? 'does not name its config, so nobody can tell whether it is another model. Import it again with its config name. Until then it' : 'does not fit, so it'} is left out.`;

/** Why a run is not part of the search, until it is matched again. @param {{name: string, reason: string}} m */
export const matchText = (m) => `${m.name} ${REASONS[m.reason] || 'does not fit'}, so it is left out.`;

/**
 * The result for one kind of labels. `word`: beside the name of the row; `rule`: the state of judging, null when there is no case. Nothing searched is never "none".
 * @param {any} summary an answer `ready` @param {string | null} label_kind
 * @returns {{fired: number, fired_recordings: number, recordings: number, recordings_checked: number, frames_checked: number, frames_without_pose: number, continues_label: number, word: string, says: string, rule: any}}
 */
export function resultOf(summary, label_kind) {
  const none = { recordings: 0, recordings_checked: 0, frames_checked: 0, frames_without_pose: 0, fired: 0, fired_recordings: 0, continues_label: 0 };
  const k = summary.about.kinds.find((/** @type {any} */ x) => x.label_kind === label_kind) || none, models = list(summary.about.models);
  const rule = k.fired ? summary.rules.find((/** @type {any} */ x) => x.label_kind === label_kind) || null : null;
  if (!k.frames_checked) return { ...k, rule, word: 'nothing searched', says: `Nothing was searched: no labelled frame here has results of two of these models (${models}).` };
  if (!k.fired) return { ...k, rule, word: 'none', says: `No suspicion. That does not prove that the labels are complete: ${models} can miss the same object.` };
  return { ...k, rule, word: num(k.fired), says: `Found by ${models}.` };
}

/** Where was searched, and what limits it. @param {any} about @param {ReturnType<typeof resultOf>} r @returns {string[]} */
export function searchedText(about, r) {
  if (!r.frames_checked) return [];
  return [
    `Searched: ${r.recordings_checked < r.recordings ? `${num(r.recordings_checked)} of ${n(r.recordings, 'sequence')}` : n(r.recordings, 'sequence')}, ${n(r.frames_checked, 'frame')}, within ${about.searched}.`,
    about.range_unknown.length ? `No evaluation range is known for ${list(about.range_unknown)}.` : '',
    r.frames_without_pose ? `${n(r.frames_without_pose, 'frame')} without our position cannot give a case.` : '',
    r.continues_label ? `${num(r.continues_label)} more start or end at a label of the same object and are not listed.` : '',
  ].filter(Boolean);
}
