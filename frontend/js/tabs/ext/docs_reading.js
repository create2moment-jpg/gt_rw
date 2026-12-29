// @ts-check
/** The "Aa" panel of the Docs tab: page width and text size, remembered in this browser. */
import { h } from '../../core/util.js';

const KEY = 'gtwb.docs.reading.1';
export const WIDTH = { min: 700, max: 2400, step: 50 };       // the right end means: the whole width
export const SIZE = { min: 13, max: 20, step: 0.5, normal: 15.5 };

/** What was kept, with anything odd replaced by the default. @param {string | null} text @returns {{width: number, size: number}} */
export function readChoice(text) {
  /** @type {any} */ let kept = null;
  try { kept = JSON.parse(text || 'null'); } catch { /* the defaults */ }
  const pick = (/** @type {any} */ v, /** @type {{min: number, max: number}} */ r, /** @type {number} */ normal) => (typeof v === 'number' && v >= r.min && v <= r.max ? v : normal);
  return { width: pick(kept?.width, WIDTH, WIDTH.max), size: pick(kept?.size, SIZE, SIZE.normal) };
}

/** @param {HTMLElement} frame gets the choice as CSS variables @param {() => void} changed */
export function readingPanel(frame, changed) {
  /** @type {{width: number, size: number}} */ let choice;
  try { choice = readChoice(localStorage.getItem(KEY)); } catch { choice = readChoice(null); }
  const field = (/** @type {string} */ label, /** @type {'width' | 'size'} */ name, /** @type {{min: number, max: number, step: number}} */ r) => {
    const input = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: r.min, max: r.max, step: r.step, oninput: () => { choice[name] = Number(input.value); apply(true); } }));
    const value = h('output');
    return { input, value, el: h('label', null, h('span', null, label), value, input) };
  };
  const width = field('Page width', 'width', WIDTH), size = field('Text size', 'size', SIZE);
  const panel = h('div', { class: 'docs-reading', popover: 'auto', role: 'group', 'aria-label': 'Reading' }, width.el, size.el,
    h('button', { type: 'button', class: 'btn btn-sm', onclick: () => { choice = readChoice(null); apply(true); } }, 'Reset'));
  const button = h('button', { type: 'button', class: 'btn btn-sm', title: 'Page width and text size', 'aria-label': 'Page width and text size', 'aria-haspopup': 'true', onclick: () => {
    const r = button.getBoundingClientRect();
    panel.style.inset = `${r.bottom + 8}px ${Math.max(8, innerWidth - r.right)}px auto auto`;
    /** @type {any} */ (panel).togglePopover();
  } }, 'Aa');
  frame.append(panel);
  /** @param {boolean} keep */
  function apply(keep) {
    const full = choice.width >= WIDTH.max;
    if (full) frame.style.removeProperty('--docs-width'); else frame.style.setProperty('--docs-width', `${choice.width}px`);
    frame.style.setProperty('--docs-size', `${choice.size}px`);
    width.input.value = String(choice.width);
    size.input.value = String(choice.size);
    width.value.textContent = full ? 'Full' : `${choice.width} px`;
    size.value.textContent = `${choice.size} px`;
    if (keep) { try { localStorage.setItem(KEY, JSON.stringify(choice)); } catch { /* not remembered */ } changed(); }
  }
  apply(false);
  return { button, close: () => { panel.remove(); } };
}
