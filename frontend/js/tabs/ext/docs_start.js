// @ts-check
/** The start page of the Docs tab, and the pages read last in this browser. */
import { h } from '../../core/util.js';
import { NOTES, START, newest, shelfOf } from './docs_logic.js';

const KEY = 'gtwb.docs.recent.1';
const KEEP = 4;

/** @typedef {{path: string, slug: string, section: string}} Place */

/** @returns {Place[]} */
export function recent() {
  try {
    const got = JSON.parse(localStorage.getItem(KEY) || '[]');
    return Array.isArray(got) ? got.filter((x) => typeof x?.path === 'string').map((x) => ({ path: x.path, slug: String(x.slug || ''), section: String(x.section || '') })) : [];
  } catch { return []; }
}

/** @param {Place} place the newest place of its page wins */
export function remember(place) {
  try { localStorage.setItem(KEY, JSON.stringify([place, ...recent().filter((x) => x.path !== place.path)].slice(0, KEEP + 1))); } catch { /* not remembered */ }
}

/**
 * @param {import('./docs_logic.js').Doc[]} docs @param {(doc: string, attrs: Record<string, any>, ...children: any[]) => HTMLElement} link
 * @returns {HTMLElement}
 */
export function startPage(docs, link) {
  const byPath = new Map(docs.map((d) => [d.path, d]));
  const start = START.map((s) => ({ ...s, pages: s.pages.filter((p) => byPath.has(p.path)) })).filter((s) => s.pages.length);
  const last = recent().filter((x) => byPath.has(x.path)).slice(0, KEEP);
  const date = (/** @type {number} */ t) => new Date(t * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
  return h('div', { class: 'docs-page docs-home' },
    h('header', { class: 'docs-head' }, h('div', { class: 'docs-kicker' }, 'GT Research Workspace'), h('h1', null, 'Documents'),
      h('p', { class: 'docs-lede' }, 'How the ground truth model works, what to check, what to build next, and how to run it from the workbench.')),
    last.length ? [h('h2', null, 'Continue reading'), h('div', { class: 'docs-row' }, last.map((x) => link(x.slug ? `${x.path}#${x.slug}` : x.path, { class: 'docs-item' }, h('b', null, byPath.get(x.path)?.title), h('small', null, x.section || shelfOf(x.path).title))))] : null,
    h('div', { class: 'docs-start' }, start.map((s, i) => h('section', { 'data-tone': i }, h('h2', null, s.question), s.pages.map((p) => link(p.path, { class: 'docs-item' }, h('b', null, p.title), h('small', null, p.text)))))),
    h('h2', null, 'Latest changes'),
    h('div', { class: 'docs-latest' }, newest(docs.filter((d) => shelfOf(d.path).title !== NOTES)).map((d) => link(d.path, { class: 'docs-item' }, h('span', null, d.title), h('small', null, `${shelfOf(d.path).title} · ${date(d.modified)}`)))));
}
