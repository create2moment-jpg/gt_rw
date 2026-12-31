// @ts-check
/**
 * Small building blocks of the Model Forensic tab (worklog/mf_page_design.md): a path that fits on one line, a card, a notice, a fold. DOM nodes and
 * text nodes only. The full text of a shortened path is shown by components/fullText.js (hover and keyboard focus) and copied by its Copy button.
 */
import { h, copyText } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { shortPath } from './mf_bridge_logic.js';

/** Copy a path and say so. @param {string} text @param {string} [what] */
export async function copyPath(text, what = 'Path') {
  if (await copyText(text)) toast(`${what} copied`);
  else toast('Copy is not available here: select the text instead', 'warn');
}

/**
 * A path on one line: shortened, the full path on hover / focus and behind Copy.
 * @param {any} path
 * @param {{roots?: {name: string, path: any}[], max?: number, copy?: boolean, role?: string, what?: string}} [o] copy: add the Copy button (default true)
 * @returns {HTMLElement}
 */
export function pathEl(path, o = {}) {
  const full = String(path || '');
  const text = h('span', { class: 'mfb-path mono', 'data-full': full, 'data-role': o.role || null, tabindex: '0' }, h('bdo', { dir: 'ltr' }, shortPath(full, { roots: o.roots, max: o.max })));   // bdo: when it still does not fit, CSS cuts the start, never the file name
  if (o.copy === false) return text;
  return h('span', { class: 'mfb-pathbox' }, text,
    h('button', { class: 'btn btn-ghost btn-sm mfb-copy', type: 'button', 'aria-label': `Copy ${full}`, onclick: (/** @type {Event} */ e) => { e.preventDefault(); e.stopPropagation(); copyPath(full, o.what); } }, 'Copy'));
}

/**
 * A card of the page: a title, an optional quiet line beside it, then the content.
 * @param {string} title @param {{sub?: string, role?: string, actions?: (Node | null)[]}} o @param {...any} kids
 */
export function panel(title, o, ...kids) {
  return h('section', { class: 'mfb-card', 'data-role': o.role || null },
    h('header', { class: 'mfb-card-head' }, h('h3', null, title), o.sub ? h('span', { class: 'mfb-quiet' }, o.sub) : null, o.actions && o.actions.some(Boolean) ? h('span', { class: 'mfb-card-actions' }, ...o.actions) : null),
    ...kids);
}

/**
 * The one notice of the page: what is in the way, and the button that fixes it.
 * @param {'warn' | 'err' | 'info'} kind @param {string} role data-role @param {...any} kids
 */
export function notice(kind, role, ...kids) {
  return h('div', { class: `mfb-notice mfb-notice-${kind}`, role: kind === 'info' ? 'status' : 'alert', 'data-role': role }, h('span', { class: 'mfb-notice-mark', 'aria-hidden': 'true' }), h('div', { class: 'mfb-notice-body' }, ...kids));
}

/**
 * Rarely needed content behind one line.
 * @param {string} label @param {{open?: boolean, role?: string, cls?: string, onToggle?: (open: boolean) => void}} o @param {...any} kids
 */
export function fold(label, o, ...kids) {
  return h('details', { class: `mfb-fold ${o.cls || ''}`, 'data-role': o.role || null, open: o.open ? true : null,
    ontoggle: o.onToggle ? (/** @type {Event} */ e) => { /** @type {any} */ (o).onToggle(/** @type {HTMLDetailsElement} */ (e.target).open); } : null },
  h('summary', null, label), h('div', { class: 'mfb-fold-body' }, ...kids));
}

/** A label and its value on one line of a card. @param {string} label @param {...any} kids */
export function row(label, ...kids) {
  return h('div', { class: 'mfb-row' }, h('span', { class: 'mfb-row-label' }, label), h('div', { class: 'mfb-row-value' }, ...kids));
}
