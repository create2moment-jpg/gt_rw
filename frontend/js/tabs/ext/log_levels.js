// @ts-check
/**
 * Levels of a log (Run Control's Log card): every line is an error, a warning, info or debug, and the reader chooses from which level on lines show.
 * A line that names its level keeps it ("12:00:01 DEBUG ...", "[INFO] ..."); the others follow the rules that colour the log (`logLineKind`).
 */
import { h } from '../../core/util.js';
import { logLineKind } from './launcher_logic.js';

/** @typedef {'debug' | 'info' | 'warn' | 'error'} Level */
/** From the most lines to the fewest. @type {{id: Level, label: string, title: string}[]} */
export const LEVELS = [
  { id: 'debug', label: 'Debug', title: 'Every line, also the details for finding a fault' },
  { id: 'info', label: 'Info', title: 'What the run says about its steps and progress, and all warnings and errors' },
  { id: 'warn', label: 'Warnings', title: 'Only warnings and errors' },
  { id: 'error', label: 'Errors', title: 'Only errors' },
];
const rank = (/** @type {Level} */ level) => LEVELS.findIndex((x) => x.id === level);

const TIME = /^(?:\[?(?:\d{4}-\d\d-\d\d[ T])?\d\d:\d\d:\d\d(?:[.,]\d+)?\]? ?)+/;     // the run log and the program both may write one
const NAMED = /^\s*[[(]?(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\b/;
const BY_NAME = /** @type {Record<string, Level>} */ ({ DEBUG: 'debug', INFO: 'info', WARN: 'warn', WARNING: 'warn', ERROR: 'error', CRITICAL: 'error', FATAL: 'error' });

/** @param {string} line @param {Level} [before] level of the line above: indented lines (a traceback, the end of another log) belong to it @returns {Level} */
export function logLevel(line, before = 'info') {
  const text = String(line).replace(TIME, '');
  const kind = logLineKind(line), named = NAMED.exec(text);
  if (named && BY_NAME[named[1]] !== 'warn') return BY_NAME[named[1]];
  if (kind === 'err' || /^\s*(?:[A-Za-z_][\w.]*\.)?[A-Z]\w*(?:Error|Exception)\b/.test(text)) return 'error';
  if (named || kind === 'warn') return 'warn';
  if (/^\s{2,}\S/.test(text) && rank(before) > rank('info')) return before;
  return /^\+ /.test(text) ? 'debug' : 'info';
}

/**
 * The choice above the log. It works on the line elements of `pre`; the owner tells it about new lines (`add`) and about an emptied log (`reset`).
 * @param {{pre: HTMLElement, state: {logLevel?: Level}, onChange: () => void}} o ``state`` keeps the choice while the tab is open
 */
export function createLogLevels(o) {
  const { pre, state } = o;
  /** @type {Level} */ let last = 'info';
  const now = () => (LEVELS.some((x) => x.id === state.logLevel) ? /** @type {Level} */ (state.logLevel) : 'debug');
  const chips = LEVELS.map((x) => {
    const n = h('span', { class: 'lc-chip-n' });
    return { id: x.id, n, el: h('button', { type: 'button', class: 'lc-chip', role: 'radio', title: x.title, onclick: () => set(x.id) }, x.label, n) };
  });
  const none = h('span', { class: 'lc-lv-none', role: 'status' });
  const el = h('div', { class: 'lc-levels' }, h('div', { class: 'lc-chips', role: 'radiogroup', 'aria-label': 'Show log lines from this level on' }, chips.map((c) => c.el)), none);
  el.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[/** @type {KeyboardEvent} */ (e).key];
    if (!step) return;
    e.preventDefault();
    const at = (rank(now()) + step + LEVELS.length) % LEVELS.length;
    set(LEVELS[at].id);
    chips[at].el.focus();
  });
  const paint = () => {
    const level = now();
    for (const x of LEVELS) pre.classList.toggle(`from-${x.id}`, x.id === level);
    const count = (/** @type {Level} */ id) => pre.querySelectorAll(`.lv-${id}`).length;
    const errors = count('error'), warnings = count('warn');
    for (const c of chips) {
      c.el.classList.toggle('on', c.id === level);
      c.el.setAttribute('aria-checked', String(c.id === level));
      c.el.tabIndex = c.id === level ? 0 : -1;
      c.n.textContent = c.id === 'error' ? String(errors) : c.id === 'warn' ? String(warnings) : '';
    }
    const empty = pre.childElementCount > 0 && (level === 'error' ? !errors : level === 'warn' && !errors && !warnings);
    none.textContent = empty ? `No ${level === 'error' ? 'errors' : 'warnings or errors'} in the lines loaded` : '';
  };
  const set = (/** @type {Level} */ level) => { state.logLevel = level; paint(); o.onChange(); };
  paint();
  return {
    el,
    /** Is this line hidden by the choice? @param {Element} line */
    hides: (line) => LEVELS.some((x) => rank(x.id) < rank(now()) && line.classList.contains(`lv-${x.id}`)),
    /** New lines at the end. @param {HTMLElement[]} lines */
    add(lines) {
      for (const line of lines) { last = logLevel(line.textContent || '', last); line.classList.add(`lv-${last}`); }
      paint();
    },
    /** The log was emptied. */
    reset() { last = 'info'; paint(); },
    /** Someone jumps to this line: show everything when it is hidden. @param {Element} line */
    reveal(line) { if (this.hides(line)) set('debug'); },
  };
}
