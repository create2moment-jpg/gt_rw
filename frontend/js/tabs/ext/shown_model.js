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

/** Another run or night begins with all its sequences: the conditions of the finder go. @param {Shown | null} shown */
export function setShown(shown) {
  setFilter(null);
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

const FILTER = 'gtwb.seq_filter';
/** @typedef {{conds: any[], keys: string[]}} SeqFilter  the conditions of the sequence finder and the split hashes that match them */
/** @type {SeqFilter | null | undefined} */ let filter;

/** @param {SeqFilter | null} f */
export function setFilter(f) {
  filter = f;
  try { if (f) sessionStorage.setItem(FILTER, JSON.stringify(f)); else sessionStorage.removeItem(FILTER); } catch { /* only for a reload of the page */ }
}

/** @returns {SeqFilter | null} */
export function filterNow() {
  if (filter === undefined) {
    filter = null;
    try { const x = JSON.parse(sessionStorage.getItem(FILTER) || 'null'); if (x && Array.isArray(x.conds) && Array.isArray(x.keys)) filter = x; } catch { /* damaged: no filter */ }
  }
  return filter;
}

/** The sequences to offer: those with results of the shown model that match the finder, and the one on screen. @param {any[]} sequences of the manifest @param {string | null} run @param {string | null} seq */
export function sequencesOf(sequences, run, seq) {
  const all = withResults(sequences, run, seq), f = filterNow();
  if (!f || !all.some((x) => x.split_sha)) return all;
  const keep = new Set(f.keys);
  return all.filter((x) => keep.has(x.split_sha) || x.id === seq);
}

/** The same without the conditions of the finder. @param {any[]} sequences @param {string | null} run @param {string | null} seq */
export function withResults(sequences, run, seq) {
  const s = shownOn(run), all = sequences || [];
  if (!s) return all;
  const have = new Set(s.recordings), some = all.filter((x) => have.has(x.split_sha));
  return some.length ? all.filter((x) => have.has(x.split_sha) || x.id === seq) : all;
}
