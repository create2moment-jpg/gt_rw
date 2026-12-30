// @ts-check
/**
 * Run Control, the run card: the drawing of its lines. A line is a closed ``details`` with a label and the value it stands for; a click (or
 * Enter / Space) opens its editor, Esc and Enter close it again and give the focus back to the line. The lines of one command share a name, so
 * the browser keeps one open at a time. What a line says comes from launcher_calm_logic.js; launcher.js owns the values and the fields.
 */
import { h, clear } from '../../core/util.js';
import { shortenMiddle } from './launcher_setups_logic.js';
import { checkpointChoices } from './launcher_calm_logic.js';

/** The first thing to work with in an opened line. */
const FIRST = ['[data-autofocus]', 'input[type="text"], input[type="search"]', 'select', 'button'];
const FIRST_OF_MANY = ['input, select', 'button'];   // Options is a list: start at its top

/** Element id of a line's summary (stable across redraws). @param {string} cmdId @param {string} key */
export const lineId = (cmdId, key) => `lc-${cmdId}-row-${key.replace(/[^A-Za-z0-9]/g, '_')}`;

/** Close a line and put the focus on it. The line on the page is taken: the form may have been drawn again meanwhile. @param {string} id */
export function closeLine(id) {
  const sum = document.getElementById(id);
  if (!sum) return;
  /** @type {HTMLDetailsElement} */ (sum.parentElement).open = false;
  sum.focus();
}

/**
 * @typedef {Object} LineOptions
 * @property {string} cmdId
 * @property {string} key the part of the form (config, data, ...)
 * @property {string} label
 * @property {string} [cls] more classes
 * @property {boolean} open
 * @property {(open: boolean) => void} onToggle keep the state
 * @property {(now: Record<string, string>) => {text: string, title: string, warn: string}} says what the closed line says for these values
 * @property {boolean} [enterCloses] Enter in a one-line text field closes the line
 * @property {() => void} [onOpen] the user opened it
 */

/**
 * One line of the card. ``el._sync(values)`` refreshes its text.
 * @param {LineOptions} o @param {Record<string, string>} v @param {...(Node | null)} body
 */
export function line(o, v, ...body) {
  const id = lineId(o.cmdId, o.key);
  const sum = h('span', { class: 'lc-fold-sum' });
  const warn = h('span', { class: 'lc-row-warn', hidden: true });
  const summary = h('summary', { id }, h('span', { class: 'lc-fold-title' }, o.label), sum, warn);
  const inside = h('div', { class: 'lc-fold-body' }, ...body.filter((x) => !!x));
  const el = /** @type {HTMLDetailsElement} */ (h('details', { class: `lc-foldbox lc-rowbox ${o.cls || ''}`, name: `lc-row-${o.cmdId}`, dataset: { row: o.key }, open: o.open }, summary, inside));
  el.addEventListener('toggle', () => { if (el.isConnected) o.onToggle(el.open); });
  // on the click, not on "toggle": that one also comes after a redraw, which must not move the focus
  summary.addEventListener('click', () => {
    if (el.open) return;
    requestAnimationFrame(() => {
      if (!el.open || !el.isConnected) return;
      if (o.onOpen) o.onOpen();
      el.scrollIntoView({ block: 'nearest' });
      const first = /** @type {HTMLElement | undefined} */ ((o.enterCloses === false ? FIRST_OF_MANY : FIRST).map((q) => [...inside.querySelectorAll(q)].find((x) => /** @type {HTMLElement} */ (x).offsetParent !== null)).find((x) => !!x));
      if (!first) return;
      first.focus();
      if (first instanceof HTMLInputElement && first.type === 'text') first.select();   // a paste replaces the path
    });
  });
  el.addEventListener('keydown', (e) => {
    if (e.defaultPrevented) return;
    const t = e.target;
    const typed = t instanceof HTMLInputElement && (t.type === 'text' || t.type === 'search');
    if ((e.key === 'Escape' && el.open) || (e.key === 'Enter' && typed && o.enterCloses !== false && !e.isComposing)) { e.preventDefault(); closeLine(id); }
  });
  /** @type {any} */ (el)._sync = (/** @type {Record<string, string>} */ now) => {
    const t = o.says(now);
    sum.textContent = t.text;
    sum.dataset.full = t.title;
    warn.textContent = t.warn === t.text ? '' : t.warn;
    warn.hidden = !warn.textContent;
    el.classList.toggle('lc-row-bad', !!t.warn && t.warn === t.text);   // the value itself is the problem: "Required"
  };
  /** @type {any} */ (el)._sync(v);
  return el;
}

/**
 * "Recent" under the checkpoint field: one button per checkpoint used lately. ``el._sync()`` draws it again when the list changed.
 * @param {() => string[]} paths in the order to offer @param {() => string} current @param {(path: string) => void} pick
 */
export function recentCheckpoints(paths, current, pick) {
  const el = h('div', { class: 'lc-ck-recents', role: 'group', 'aria-label': 'Recent checkpoints' });
  /** @type {any} */ (el)._sync = () => {
    const list = checkpointChoices(paths(), current());
    const sig = list.map((x) => x.path).join('\n');
    if (el.dataset.sig === sig) return;
    el.dataset.sig = sig;
    clear(el);
    el.hidden = !list.length;
    if (list.length) el.append(h('div', { class: 'lc-ck-head' }, 'Recent'));
    for (const x of list) {
      el.append(h('button', { type: 'button', class: 'lc-ck-recent', dataset: { full: x.path }, onclick: () => pick(x.path) },
        h('span', { class: 'lc-ck-name' }, x.name), h('span', { class: 'lc-ck-dir' }, shortenMiddle(x.dir))));
    }
  };
  /** @type {any} */ (el)._sync();
  return el;
}

/**
 * Show a problem at its field: every closed part around it opens, the control gets the focus and the message stands under it until the field
 * is changed. @param {HTMLElement} form @param {string} name the field @param {string} message @returns {boolean} false: no such field on the page
 */
export function showProblem(form, name, message) {
  form.querySelectorAll('.lc-err').forEach((x) => x.remove());
  form.querySelectorAll('[aria-invalid]').forEach((x) => x.removeAttribute('aria-invalid'));
  const el = /** @type {HTMLElement | null} */ (form.querySelector(`.lc-field[data-name="${CSS.escape(name)}"]`));
  if (!el) return false;
  for (let d = el.closest('details'); d; d = d.parentElement && d.parentElement.closest('details')) d.open = true;
  const note = h('div', { class: 'lc-err', role: 'alert' }, message);
  el.append(note);
  el.scrollIntoView({ block: 'center' });
  const seen = (/** @type {string} */ q) => /** @type {HTMLElement | undefined} */ ([...el.querySelectorAll(q)].find((x) => /** @type {HTMLElement} */ (x).offsetParent !== null));
  const control = seen('input, select, textarea, .lc-src-row[aria-checked="true"], .lc-cfg-name') || seen('button');
  if (control) { control.setAttribute('aria-invalid', 'true'); control.focus(); }
  const gone = new AbortController();
  const clearIt = () => { gone.abort(); note.remove(); if (control) control.removeAttribute('aria-invalid'); };
  for (const type of ['input', 'change']) el.addEventListener(type, clearIt, { signal: gone.signal });
  return true;
}
