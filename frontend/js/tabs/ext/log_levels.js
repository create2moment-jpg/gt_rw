// @ts-check
/**
 * Levels of a log (Run Control's Log card): every line is an error, a warning, info or debug, and the reader chooses which of them show.
 * A line that names its level keeps it ("12:00:01 DEBUG ...", "[INFO] ..."); the others follow the rules that colour the log (`logLineKind`).
 */
import { h } from '../../core/util.js';
import { logLineKind } from './launcher_logic.js';

/** @typedef {'debug' | 'info' | 'warn' | 'error'} Level */
/** From the most lines to the fewest. @type {{id: Level, label: string, title: string}[]} */
export const LEVELS = [
  { id: 'debug', label: 'Debug', title: 'Details for finding a fault, such as the output of the evaluator' },
  { id: 'info', label: 'Info', title: 'What the run says about its steps and progress' },
  { id: 'warn', label: 'Warnings', title: 'Warnings' },
  { id: 'error', label: 'Errors', title: 'Errors' },
];
const rank = (/** @type {Level} */ level) => LEVELS.findIndex((x) => x.id === level);

const TIME = /^(?:\[?(?:\d{4}-\d\d-\d\d[ T])?\d\d:\d\d:\d\d(?:[.,]\d+)?\]? ?)+/;     // the run log and the program both may write one
/** The same time twice, from the run log and from the program: the first one is enough to read. @param {string} line */
export const oneTime = (line) => line.replace(/^(\d\d:\d\d:\d\d )(?:\d\d:\d\d:\d\d )+/, '$1');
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
 * The choice above the log: every level is switched on and off by itself, so any mix can be shown. It works on the line elements of `pre`; the owner
 * tells it about new lines (`add`) and about an emptied log (`reset`).
 * @param {{pre: HTMLElement, state: {logLevels?: Level[]}, onChange: () => void}} o ``state`` keeps the levels shown while the tab is open; none given = all
 */
export function createLogLevels(o) {
  const { pre, state } = o;
  /** @type {Level} */ let last = 'info';
  const shown = () => new Set(state.logLevels || LEVELS.map((x) => x.id));
  const all = () => shown().size === LEVELS.length;
  const everything = h('button', { type: 'button', class: 'lc-chip', title: 'Show the lines of every level', onclick: () => set(LEVELS.map((x) => x.id)) }, 'All');
  const chips = LEVELS.map((x) => {
    const n = h('span', { class: 'lc-chip-n' });
    return { ...x, n, el: h('button', { type: 'button', class: 'lc-chip', title: `${x.title}. Click: on or off. Double-click: only these`,
      onclick: () => { const s = shown(); if (!s.delete(x.id)) s.add(x.id); set([...s]); }, ondblclick: () => set([x.id]) }, x.label, n) };
  });
  const none = h('span', { class: 'lc-lv-none', role: 'status' });
  const el = h('div', { class: 'lc-levels' }, h('div', { class: 'lc-chips', role: 'group', 'aria-label': 'Levels of the log lines shown' }, everything, chips.map((c) => c.el)), none);
  const paint = () => {
    const on = shown();
    let lines = 0;
    for (const c of chips) {
      const n = pre.querySelectorAll(`.lv-${c.id}`).length;
      if (on.has(c.id)) lines += n;
      pre.classList.toggle(`no-${c.id}`, !on.has(c.id));
      c.el.classList.toggle('on', on.has(c.id));
      c.el.setAttribute('aria-pressed', String(on.has(c.id)));
      c.n.textContent = String(n);
    }
    everything.classList.toggle('on', all());
    everything.setAttribute('aria-pressed', String(all()));
    none.textContent = lines || !pre.childElementCount ? '' : on.size ? 'No such lines in the part of the log loaded' : 'Every level is off: choose one, or All';
  };
  const set = (/** @type {Level[]} */ levels) => { state.logLevels = levels; paint(); o.onChange(); };
  paint();
  return {
    el,
    /** Is this line hidden by the choice? @param {Element} line */
    hides: (line) => { const on = shown(); return LEVELS.some((x) => !on.has(x.id) && line.classList.contains(`lv-${x.id}`)); },
    /** New lines at the end. @param {HTMLElement[]} lines */
    add(lines) {
      for (const line of lines) { last = logLevel(line.textContent || '', last); line.classList.add(`lv-${last}`); }
      paint();
    },
    /** The log was emptied. */
    reset() { last = 'info'; paint(); },
    /** Someone jumps to this line: show everything when it is hidden. @param {Element} line */
    reveal(line) { if (this.hides(line)) set(LEVELS.map((x) => x.id)); },
  };
}
