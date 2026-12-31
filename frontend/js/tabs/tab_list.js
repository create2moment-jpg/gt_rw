// @ts-check
/** Finding and ordering tabs, pure logic: used by the finder of the sidebar (tab_finder.js) and by Settings > Layouts. */
import { SECTIONS } from './registry.js';

/** @typedef {{id: string, label: string, section: string, title?: string}} TabInfo */

/** Orders of a list of tabs. Each has a second and a third criterion, so equal ones never jump. */
export const TAB_ORDERS = [
  { id: 'sidebar', label: 'As in the sidebar' }, { id: 'name', label: 'Name, A to Z' },
  { id: 'section', label: 'Section, then name' }, { id: 'shown', label: 'Shown first, then name' },
];

const fold = (/** @type {string} */ s) => String(s || '').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
const byName = (/** @type {TabInfo} */ a, /** @type {TabInfo} */ b) => a.label.localeCompare(b.label, 'en', { sensitivity: 'base', numeric: true }) || a.id.localeCompare(b.id);
const sectionRank = (/** @type {TabInfo} */ t) => { const i = SECTIONS.findIndex((s) => s.id === t.section); return i < 0 ? SECTIONS.length : i; };
export const sectionLabel = (/** @type {TabInfo} */ t) => SECTIONS.find((s) => s.id === t.section)?.label || '';

/** @template {TabInfo} T @param {T[]} tabs in sidebar order @param {string} by an id of TAB_ORDERS @param {(id: string) => boolean} [shown] @returns {T[]} */
export function sortTabs(tabs, by, shown = () => true) {
  const out = tabs.slice();
  if (by === 'name') return out.sort(byName);
  if (by === 'section') return out.sort((a, b) => sectionRank(a) - sectionRank(b) || byName(a, b));
  if (by === 'shown') return out.sort((a, b) => Number(shown(b.id)) - Number(shown(a.id)) || byName(a, b));
  return out;
}

/** How well a word fits a tab, 0 = best, -1 = not at all: start of the name, start of a word in it, inside it, the section or id, a word of the description. @param {TabInfo} t @param {string} w */
function fit(t, w) {
  const label = fold(t.label);
  if (label.startsWith(w)) return 0;
  if (label.split(/[^a-z0-9]+/).some((x) => x.startsWith(w))) return 1;
  if (label.includes(w)) return 2;
  if (fold(sectionLabel(t)).startsWith(w) || fold(t.id).includes(w)) return 3;
  return w.length > 2 && fold(t.title || '').split(/[^a-z0-9]+/).some((x) => x.startsWith(w)) ? 4 : -1;   // one or two letters stand in every description
}

/** The tabs that fit every word of ``q``, best first, then by name; an empty ``q`` keeps all in the order given. @template {TabInfo} T @param {T[]} tabs @param {string} q @returns {T[]} */
export function findTabs(tabs, q) {
  const words = fold(q).split(/\s+/).filter(Boolean);
  if (!words.length) return tabs.slice();
  return tabs.map((t) => ({ t, fits: words.map((w) => fit(t, w)) })).filter((x) => !x.fits.includes(-1))
    .map((x) => ({ t: x.t, score: x.fits.reduce((a, b) => a + b, 0) })).sort((a, b) => a.score - b.score || byName(a.t, b.t)).map((x) => x.t);
}
