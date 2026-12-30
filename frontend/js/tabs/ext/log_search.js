// @ts-check
/**
 * Search inside a log that grows (Run Control's Log card): marks the matches, counts the lines, steps through them, and can show only them.
 * Works on the line elements of the log; the owner tells it about new lines (``add``) and about a new log (``reset``).
 */
import { h } from '../../core/util.js';

/** Where a text occurs in a line, any case: [start, end) pairs. @param {string} line @param {string} query @returns {[number, number][]} */
export function findRanges(line, query) {
  const q = String(query || '').trim();
  if (!q) return [];
  const re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
  return [...String(line).matchAll(re)].map((m) => [m.index, m.index + m[0].length]);
}

/** The match to go to from ``at`` (-1 = none yet), round the ends. @param {number} at @param {number} step 1 or -1 @param {number} n matches */
export function stepTo(at, step, n) {
  if (n <= 0) return -1;
  if (at < 0) return step > 0 ? 0 : n - 1;
  return (at + step + n) % n;
}

/** What stands beside the field. @param {string} query @param {number} at @param {number} n @param {boolean} cut older lines are not loaded */
export function countText(query, at, n, cut) {
  if (!String(query || '').trim()) return '';
  if (!n) return cut ? 'none in the lines shown' : 'no match';
  return at >= 0 ? `${at + 1} of ${n}` : `${n}`;
}

/**
 * @param {{pre: HTMLElement, state: {logQ?: string, logOnly?: boolean}, cut: () => boolean, onClear?: () => void, hides?: (line: Element) => boolean}} o ``state`` keeps the text while the tab is open;
 * ``cut``: the log on the page lacks its older lines; ``onClear``: the search ended (the log may follow its end again); ``hides``: lines that are not shown have no match
 */
export function createLogSearch(o) {
  const { pre, state } = o;
  /** @type {HTMLElement[]} */ let hits = [];
  let at = -1;
  const query = () => String(state.logQ || '').trim();
  const input = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input lc-ls-in', placeholder: 'Search the log', 'aria-label': 'Search the log', spellcheck: 'false',
    title: 'Enter: next match, Shift+Enter: previous, Esc: clear', value: state.logQ || '' }));
  const count = h('span', { class: 'lc-ls-n', role: 'status' });
  const btn = (/** @type {string} */ text, /** @type {string} */ title, /** @type {() => void} */ fn) => /** @type {HTMLButtonElement} */ (h('button', { type: 'button', class: 'lc-icon', title, 'aria-label': title, onclick: fn }, text));
  const prev = btn('↑', 'Previous match (Shift+Enter)', () => go(-1)), next = btn('↓', 'Next match (Enter)', () => go(1));
  const only = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: !!state.logOnly, onchange: () => { state.logOnly = only.checked; paint(); show(); } }));
  const tools = h('span', { class: 'lc-ls-tools' }, count, prev, next, h('label', { class: 'lc-check', title: 'Hide the lines without a match' }, only, ' only matches'));
  const el = h('span', { class: 'lc-ls', role: 'search' }, input, tools);

  const paint = () => {
    const q = query();
    tools.hidden = !q;
    pre.classList.toggle('only-hits', !!q && !!state.logOnly);
    count.textContent = countText(q, at, hits.length, o.cut());
    count.title = o.cut() ? 'Only the newest lines are loaded: older ones are not searched' : 'Lines with a match';
    prev.disabled = next.disabled = !hits.length;
  };
  /** Marks one line; true = it has a match. @param {HTMLElement} line */
  const mark = (line) => {
    const text = line.textContent || '', ranges = o.hides?.(line) ? [] : findRanges(text, query());
    if (!ranges.length) {
      if (line.classList.contains('hit')) { line.textContent = text; line.classList.remove('hit', 'cur'); }
      return false;
    }
    /** @type {(Node | string)[]} */ const parts = [];
    let from = 0;
    for (const [a, b] of ranges) { parts.push(text.slice(from, a), h('mark', null, text.slice(a, b))); from = b; }
    line.replaceChildren(...parts, text.slice(from));
    line.classList.add('hit');
    return true;
  };
  /** Brings the current match into view; only the log scrolls, never the page. */
  const show = () => {
    const line = hits[at];
    if (!line) return;
    const box = pre.getBoundingClientRect(), r = (line.querySelector('mark') || line).getBoundingClientRect();
    if (r.top < box.top || r.bottom > box.bottom - 16) pre.scrollTop += r.top - box.top - box.height / 3;
    if (r.left < box.left || r.right > box.right - 16) pre.scrollLeft += r.left - box.left - box.width / 3;
  };
  const go = (/** @type {number} */ step) => {
    if (hits[at]) hits[at].classList.remove('cur');
    at = stepTo(at, step, hits.length);
    if (hits[at]) hits[at].classList.add('cur');
    paint();
    show();
  };
  const search = () => {
    const had = hits.length > 0 || pre.classList.contains('only-hits');
    hits = /** @type {HTMLElement[]} */ ([...pre.children]).filter((x) => { x.classList.remove('cur'); return mark(/** @type {HTMLElement} */ (x)); });
    at = -1;
    if (query()) go(1);
    else { paint(); if (had && o.onClear) o.onClear(); }
  };
  input.addEventListener('input', () => { state.logQ = input.value; search(); });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); go(e.shiftKey ? -1 : 1); }
    else if (e.key === 'Escape' && input.value) { e.preventDefault(); e.stopPropagation(); input.value = ''; state.logQ = ''; search(); }   // the page would take the focus away
  });
  paint();
  return {
    el,
    /** A search is on: the log must stay where the reader is. */
    active: () => !!query(),
    /** New lines at the end; lines dropped at the top are forgotten. @param {HTMLElement[]} lines */
    add(lines) {
      if (!query()) return;
      const cur = hits[at];
      hits = [...hits, ...lines.filter(mark)].filter((x) => x.isConnected);
      const i = cur ? hits.indexOf(cur) : at;       // at stays when the same log was drawn again (reset with keep)
      at = i >= 0 && i < hits.length ? i : hits.length && at >= 0 ? 0 : -1;
      if (hits[at]) hits[at].classList.add('cur');
      paint();
    },
    /** Other lines are hidden now: search again. */
    refresh() { if (query()) search(); },
    /** The log was emptied. @param {boolean} [keep] the same log is drawn again: stay at the same match */
    reset(keep = false) { hits = []; if (!keep) at = -1; paint(); },
  };
}
