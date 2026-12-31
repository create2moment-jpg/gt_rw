// @ts-check
/**
 * Which model results the Sensor Player shows on the original data: the top bar then names them instead of "Original data" and lists only the sequences
 * they have (main.js, run_menu.js). Set in one place, when a page opens the player (scene_facts_open.js); a run chosen in the menu clears it.
 */

/** @typedef {{key: string, title: string, recordings: string[]}} Shown  key: the row of the run menu ('' = none); title: its name; recordings: split hashes with results */

const SLOT = 'gtwb.shown_model';
/** @type {Shown | null | undefined} undefined = not read yet */ let now;

/** @param {any} x @returns {x is Shown} */
const valid = (x) => !!(x && typeof x.key === 'string' && typeof x.title === 'string' && Array.isArray(x.recordings) && x.recordings.length);

/** @param {Shown | null} shown */
export function setShown(shown) {
  now = shown;
  try { if (shown) sessionStorage.setItem(SLOT, JSON.stringify(shown)); else sessionStorage.removeItem(SLOT); } catch { /* only for a reload of the page */ }
}

/** @param {string | null} run the run on screen @returns {Shown | null} only while the original data is on screen */
export function shownOn(run) {
  if (now === undefined) {
    now = null;
    try { const x = JSON.parse(sessionStorage.getItem(SLOT) || 'null'); if (valid(x)) now = x; } catch { /* damaged: nothing is shown */ }
  }
  return now && run && run.startsWith('original.') ? now : null;
}

/** The sequences to offer: those with results of the shown model, and the one on screen. @param {any[]} sequences of the manifest @param {string | null} run @param {string | null} seq */
export function sequencesOf(sequences, run, seq) {
  const s = shownOn(run), all = sequences || [];
  if (!s) return all;
  const have = new Set(s.recordings), some = all.filter((x) => have.has(x.split_sha));
  return some.length ? all.filter((x) => have.has(x.split_sha) || x.id === seq) : all;
}
