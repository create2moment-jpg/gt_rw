// @ts-check
/**
 * The full text of something that is shown shortened, on hover and on keyboard focus (WCAG 1.4.13: it stays while the pointer is on it, Esc
 * hides it). One small box for a whole tab; nothing on the page moves. Two ways to mark an element:
 *   data-full="..."   the full text, shown when the element says something else or is cut
 *   data-full-value   a text input: its value, shown when it does not fit
 */
import { h } from '../core/util.js';

const MARKED = '[data-full], [data-full-value]';
const SHOW_MS = 250, HIDE_MS = 150;   // the pointer passes over many lines; and it needs a moment to reach the box

/** Is the text cut off on the screen? @param {Element} el */
const isCut = (el) => el.scrollWidth > el.clientWidth + 1;

/** What the box says for this element; '' = everything can be read already. @param {Element} el */
export function fullTextOf(el) {
  if (el instanceof HTMLInputElement) return isCut(el) ? el.value : '';
  const full = /** @type {HTMLElement} */ (el).dataset.full || '';
  return full && (full.trim() !== (el.textContent || '').trim() || isCut(el)) ? full : '';
}

/**
 * Show the full text of the marked elements below ``root``.
 * @param {HTMLElement} root @returns {() => void} remove it again
 */
export function attachFullText(root) {
  const box = h('div', { class: 'full-text', role: 'tooltip', id: `full-text-${Math.random().toString(36).slice(2, 9)}`, hidden: true });
  /** @type {Element | null} */ let owner = null;
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  const later = (/** @type {() => void} */ fn, /** @type {number} */ ms) => { if (timer) clearTimeout(timer); timer = setTimeout(fn, ms); };
  const hide = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    if (owner) owner.removeAttribute('aria-describedby');
    owner = null;
    box.hidden = true;
  };
  const show = (/** @type {Element} */ el) => {
    const text = el.isConnected ? fullTextOf(el) : '';
    hide();
    if (!text) return;
    owner = el;
    box.textContent = text;
    if (!box.isConnected) document.body.append(box);
    box.hidden = false;
    el.setAttribute('aria-describedby', box.id);
    place(el);
  };
  const place = (/** @type {Element} */ el) => {
    const a = el.getBoundingClientRect(), below = a.bottom + 4;
    box.style.left = `${Math.max(8, Math.min(a.left, window.innerWidth - box.offsetWidth - 8))}px`;
    box.style.top = `${below + box.offsetHeight > window.innerHeight - 8 ? Math.max(8, a.top - 4 - box.offsetHeight) : below}px`;
  };
  /** Is the keyboard on the owner, or on the line it is in? */
  const focused = () => { const a = document.activeElement; return !!owner && owner.isConnected && !!a && a !== document.body && (owner.contains(a) || a.contains(owner)); };
  const marked = (/** @type {EventTarget | null} */ t) => (t instanceof Element ? t.closest(MARKED) : null);
  const over = (/** @type {Event} */ e) => { const el = marked(e.target); if (el && el !== owner) later(() => show(el), SHOW_MS); else if (el && timer) { clearTimeout(timer); timer = null; } };
  const out = (/** @type {Event} */ e) => {
    const to = /** @type {MouseEvent} */ (e).relatedTarget;
    if (to instanceof Node && (box.contains(to) || (owner && owner.contains(to)))) return;
    if (focused()) return;   // the keyboard is on it: it stays
    later(hide, HIDE_MS);
  };
  const focus = (/** @type {Event} */ e) => {   // the focus is on the line, the marked text is inside it
    const t = /** @type {Element} */ (e.target), el = marked(t) || (t.matches('summary, button, [role="option"]') ? t.querySelector(MARKED) : null);
    if (el && t.matches(':focus-visible')) show(el); else hide();
  };
  const typed = () => { if (owner instanceof HTMLInputElement) show(owner); };
  const key = (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Escape') hide(); };
  const scrolled = (/** @type {Event} */ e) => {   // another part of the page (the log follows its end) does not matter
    if (!owner || !(e.target instanceof Node) || !e.target.contains(owner)) return;
    if (focused()) place(owner); else hide();
  };
  const keepOpen = () => { if (timer) { clearTimeout(timer); timer = null; } };
  /** @type {[EventTarget, string, any, boolean?][]} */ const on = [[root, 'mouseover', over], [root, 'mouseout', out], [root, 'focusin', focus], [root, 'focusout', hide], [root, 'input', typed],
    [root, 'click', hide], [document, 'keydown', key, true], [document, 'scroll', scrolled, true], [box, 'mouseenter', keepOpen], [box, 'mouseleave', out]];
  for (const [t, type, fn, capture] of on) t.addEventListener(type, fn, !!capture);
  return () => {
    hide();
    for (const [t, type, fn, capture] of on) t.removeEventListener(type, fn, !!capture);
    box.remove();
  };
}
