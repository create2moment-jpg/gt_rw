// @ts-check
/**
 * The "+ gadget" menu: the gadgets that fit the current tab, those already on the rail (or past the limit of four) greyed out.
 */
import { h } from '../core/util.js';
import { gadgetsFor } from './registry.js';
import { MAX_GADGETS, parseList } from './host_logic.js';

/**
 * @param {string} tabId @param {string[]} placed placement strings of the tab
 * @param {(tabId: string) => import('./registry.js').GadgetDef[]} [source] tests inject their own table
 * @returns {Array<{def: import('./registry.js').GadgetDef, disabled: boolean, reason: string}>}
 */
export function menuItems(tabId, placed, source = gadgetsFor) {
  const ps = parseList(placed);
  const full = ps.length >= MAX_GADGETS;
  return source(tabId).map((def) => {
    const on = ps.some((p) => p.id === def.id);
    return { def, disabled: on || full, reason: on ? 'already on this tab' : full ? `at most ${MAX_GADGETS} gadgets per tab` : '' };
  });
}

/** The one open menu. @type {{anchor: HTMLElement, menu: HTMLElement, close: () => void} | null} */
let openState = null;

/**
 * Open the menu under ``anchor``. Closes on a pick, Escape, a click elsewhere or focus leaving it.
 * @param {HTMLElement} anchor @param {Array<{def: import('./registry.js').GadgetDef, disabled: boolean, reason: string}>} items
 * @param {(id: string) => void} onPick
 * @returns {() => void} close
 */
export function openMenu(anchor, items, onPick) {
  if (openState) {                                   // one menu at a time; the same trigger again closes it (a toggle)
    const same = openState.anchor === anchor;
    openState.close();
    if (same) return () => {};
  }
  const r = anchor.getBoundingClientRect();
  const menu = h('div', { class: 'gad-menu', role: 'menu', 'aria-label': 'Add a gadget' });
  menu.style.cssText = `position:fixed;top:${Math.round(r.bottom + 2)}px;right:${Math.max(4, Math.round(window.innerWidth - r.right))}px;z-index:60`;
  /** @type {HTMLElement[]} */ const buttons = [];
  if (!items.length) menu.append(h('div', { class: 'gad-menu-empty' }, 'no gadget fits this tab'));
  const close = () => {
    document.removeEventListener('pointerdown', outside, true);
    document.removeEventListener('keydown', key, true);
    const hadFocus = menu.contains(document.activeElement);
    menu.remove();
    if (openState && openState.menu === menu) openState = null;
    anchor.setAttribute('aria-expanded', 'false');
    if (anchor.isConnected && hadFocus) anchor.focus();
  };
  for (const it of items) {
    const b = h('button', { type: 'button', role: 'menuitem', class: 'gad-menu-item', disabled: it.disabled, title: it.reason || it.def.title,
      onclick: () => { close(); onPick(it.def.id); } }, h('span', { class: 'gad-ico', 'aria-hidden': 'true' }, it.def.icon), it.def.title, it.reason ? h('span', { class: 'dim' }, ` (${it.reason})`) : null);
    buttons.push(b);
    menu.append(b);
  }
  /** @param {Event} e */
  function outside(e) { if (!menu.contains(/** @type {Node} */ (e.target)) && e.target !== anchor) close(); }
  /** @param {KeyboardEvent} e */
  function key(e) {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); return; }   // the menu takes the key: no other Escape handler runs
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    if (!menu.contains(document.activeElement)) return;                                    // arrows belong to the page while focus is elsewhere
    const on = buttons.filter((b) => !(/** @type {HTMLButtonElement} */ (b)).disabled);
    if (!on.length) return;
    e.preventDefault();
    const i = on.indexOf(/** @type {HTMLElement} */ (document.activeElement));
    on[(i + (e.key === 'ArrowDown' ? 1 : on.length - 1)) % on.length].focus();
  }
  document.addEventListener('pointerdown', outside, true);
  document.addEventListener('keydown', key, true);
  menu.addEventListener('mousedown', (e) => e.preventDefault());      // a click on a greyed item or the padding keeps the focus where it is
  menu.addEventListener('focusout', (e) => {                          // Tab (or anything else) moves the focus out: close
    const to = /** @type {Node | null} */ (e.relatedTarget);
    if (to && !menu.contains(to) && to !== anchor) close();
  });
  openState = { anchor, menu, close };
  anchor.setAttribute('aria-expanded', 'true');
  document.body.append(menu);
  const mh = menu.getBoundingClientRect().height;      // a menu under the vertical strip at the bottom of the rail must stay on screen
  if (r.bottom + 2 + mh > window.innerHeight) menu.style.top = `${Math.max(4, Math.round(window.innerHeight - mh - 4))}px`;
  const first = buttons.find((b) => !(/** @type {HTMLButtonElement} */ (b)).disabled);
  if (first) first.focus();
  return close;
}
