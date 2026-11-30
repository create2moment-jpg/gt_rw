// @ts-check
/**
 * Maximise one element to the whole browser window (fixed overlay), Esc or the same button again restores it.
 * Works in every browser and embedded view (unlike the Fullscreen API, which some hosts refuse); together with the
 * browser's own full screen (F11) the element fills the screen. Elements with a ResizeObserver (BEV, 3D, cameras)
 * redraw at the new size by themselves.
 */

/** @type {{el: HTMLElement, onChange?: (on: boolean) => void} | null} */
let current = null;

/** @param {KeyboardEvent} e */
function onKey(e) {
  if (e.key === 'Escape' && current) {
    e.preventDefault();
    e.stopPropagation();
    restore();
  }
}

function restore() {
  if (!current) return;
  const { el, onChange } = current;
  current = null;
  el.classList.remove('is-maximized');
  document.documentElement.classList.remove('has-maximized');
  document.removeEventListener('keydown', onKey, true);
  if (onChange) onChange(false);
}

/** @param {HTMLElement} el */
export function isMaximized(el) {
  return !!current && current.el === el;
}

/** Toggle: maximise ``el`` (restoring any other maximised element first). @param {HTMLElement} el @param {(on: boolean) => void} [onChange] */
export function toggleMaximize(el, onChange) {
  if (current && current.el === el) { restore(); return false; }
  restore();
  current = { el, onChange };
  el.classList.add('is-maximized');
  document.documentElement.classList.add('has-maximized');
  document.addEventListener('keydown', onKey, true);
  if (onChange) onChange(true);
  return true;
}

/** Restore if ``el`` is maximised (e.g. when its tab unmounts). @param {HTMLElement} el */
export function releaseMaximize(el) {
  if (current && current.el === el) restore();
}
