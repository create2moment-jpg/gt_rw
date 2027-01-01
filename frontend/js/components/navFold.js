// @ts-check
/**
 * The button at the left end of the top bar that hides the side panel with the tabs and brings it back (also Ctrl+B). Remembered in this browser.
 * While it is hidden, Ctrl+K still finds every tab. Styles: layout.css ([data-nav="hidden"]).
 */
import { h } from '../core/util.js';

const KEY = 'gtwb.nav.hidden';

/** @param {{root?: HTMLElement, storage?: {getItem(k: string): string | null, setItem(k: string, v: string): void}}} [o] @returns {{button: HTMLButtonElement, toggle: () => void, dispose: () => void}} */
export function navFold(o = {}) {
  const root = o.root || document.documentElement;
  const store = () => o.storage || localStorage;   // reading it can throw in a private window
  let hidden = false;
  try { hidden = store().getItem(KEY) === '1'; } catch { /* not remembered */ }
  const button = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn btn-icon nav-fold', type: 'button', 'aria-controls': 'nav', onclick: () => toggle() },
    h('span', { class: 'nav-fold-ico', 'aria-hidden': 'true' })));
  const paint = () => {
    if (hidden) root.dataset.nav = 'hidden'; else delete root.dataset.nav;
    const text = hidden ? 'Show the side panel' : 'Hide the side panel';
    button.title = `${text} (Ctrl+B)`;
    button.setAttribute('aria-label', text);
    button.setAttribute('aria-expanded', hidden ? 'false' : 'true');
  };
  const toggle = () => {
    hidden = !hidden;
    try { store().setItem(KEY, hidden ? '1' : ''); } catch { /* not remembered */ }
    paint();
  };
  const onKey = (/** @type {KeyboardEvent} */ e) => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.key.toLowerCase() !== 'b') return;
    e.preventDefault();
    toggle();
  };
  window.addEventListener('keydown', onKey);
  paint();
  return { button, toggle, dispose: () => window.removeEventListener('keydown', onKey) };
}
