// @ts-check
/**
 * "Find a tab": a small window over the page with a search field and every tab, A to Z. It also finds the tabs a layout hides and those under "More tools".
 * Arrow keys move, Enter opens the marked one, Esc closes.
 */
import { h, clear } from '../core/util.js';
import { findTabs, sectionLabel, sortTabs } from './tab_list.js';

/** @typedef {import('./tab_list.js').TabInfo} TabInfo */

/**
 * @param {{tabs: () => TabInfo[], current: () => string, hidden: (id: string) => boolean, icon: (id: string) => string, open: (id: string) => void}} o ``hidden``: not in the sidebar now
 * @returns {{open: () => void, close: () => void, el: HTMLElement}}
 */
export function tabFinder(o) {
  const ID = 'tab-finder-list';
  const input = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input', placeholder: 'Find a tab', 'aria-label': 'Find a tab', role: 'combobox', 'aria-expanded': 'true', 'aria-controls': ID,
    spellcheck: 'false', autocomplete: 'off', oninput: () => { at = 0; draw(); } }));
  const list = h('div', { class: 'tf-list', id: ID, role: 'listbox', 'aria-label': 'Tabs' });
  const el = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'tab-finder', 'aria-label': 'Find a tab' }, input, list));
  let at = 0;
  /** @type {TabInfo[]} */ let found = [];

  const go = (/** @type {TabInfo | undefined} */ t) => { if (t) { close(); o.open(t.id); } };
  const mark = () => {
    [...list.children].forEach((x, i) => { if (x.id) { x.setAttribute('aria-selected', String(i === at)); if (i === at) x.scrollIntoView({ block: 'nearest' }); } });
    if (found[at]) input.setAttribute('aria-activedescendant', `tf-${found[at].id}`); else input.removeAttribute('aria-activedescendant');
  };
  const draw = () => {
    found = findTabs(sortTabs(o.tabs(), 'name'), input.value);
    clear(list).append(...found.map((t) => h('div', { class: 'tf-row', id: `tf-${t.id}`, role: 'option', title: t.title || '', onclick: () => go(t) },
      h('span', { class: 'tf-ico', 'aria-hidden': 'true' }, o.icon(t.id)), h('span', { class: 'tf-name' }, t.label), t.id === o.current() ? h('span', { class: 'tf-note' }, 'open now') : o.hidden(t.id) ? h('span', { class: 'tf-note' }, 'not in the sidebar') : null,
      h('span', { class: 'tf-sec' }, sectionLabel(t)))));
    if (!found.length) list.append(h('div', { class: 'tf-none', role: 'status' }, `No tab for "${input.value.trim()}"`));
    mark();
  };
  function close() { if (el.open) el.close(); el.remove(); }
  function open() {
    if (el.open) return;
    input.value = '';
    at = 0;
    document.body.append(el);
    el.showModal();
    draw();
    input.focus();
  }
  el.addEventListener('close', () => el.remove());
  el.addEventListener('click', (e) => { if (e.target === el) close(); });   // beside the window
  el.addEventListener('keydown', (e) => {
    if (e.isComposing) return;
    e.stopPropagation();                                                    // not the shortcuts of the page behind it
    if (e.key === 'Escape') { e.preventDefault(); close(); }
    else if (e.key === 'Enter') { e.preventDefault(); go(found[at]); }
    else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && found.length) { e.preventDefault(); at = (at + (e.key === 'ArrowDown' ? 1 : -1) + found.length) % found.length; mark(); }
  });
  return { open, close, el };
}
