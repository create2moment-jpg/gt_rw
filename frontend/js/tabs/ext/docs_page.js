// @ts-check
/**
 * What the Docs tab makes of a rendered page: tables to sort, filter and enlarge; "heading + labelled list" entries as cards with a state;
 * sections that fold. Works on the nodes of components/markdown.js and reads only what the Markdown says, so the files stay plain.
 */
import { h } from '../../core/util.js';
import { stateTone } from './docs_logic.js';

const FILTER_FROM = 12;     // rows from which a table gets a filter field
const WIDE_FROM = 6;        // columns from which a table is set smaller and can be enlarged
const CARDS_FROM = 6;       // entries of the same form from which they become cards

/** @param {string} text */
export const chip = (text) => h('span', { class: `docs-chip ${stateTone(text)}` }, text);

/** @param {Element | null | undefined} el */
const words = (el) => (el?.textContent || '').trim();

/** @param {string} a @param {string} b */
export function compareCells(a, b) {
  if (!a || !b) return a ? -1 : b ? 1 : 0;             // empty cells last
  const x = Number(a.replace(/[, %]/g, '')), y = Number(b.replace(/[, %]/g, ''));
  if (Number.isFinite(x) && Number.isFinite(y)) return x - y;
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
}

/** @param {HTMLElement} wrap the .md-table */
function dressTable(wrap) {
  const table = wrap.querySelector('table'), body = table?.tBodies[0];
  if (!table || !body) return;
  const heads = [...table.querySelectorAll('thead th')], rows = [...body.rows];
  heads.forEach((th, i) => {
    if (/^(state|status)$/i.test(words(th))) {
      for (const r of rows) {
        const cell = r.cells[i], text = words(cell);
        if (text && text !== '-' && text.length <= 40 && !cell.querySelector('a')) cell.replaceChildren(chip(text));
      }
    }
    if (rows.length < 3 || !words(th)) return;
    th.replaceChildren(h('button', { type: 'button', class: 'docs-sort', title: 'Sort by this column', onclick: () => {
      const next = { none: 'ascending', ascending: 'descending', descending: 'none' }[th.getAttribute('aria-sort') || 'none'] || 'none';
      for (const x of heads) x.removeAttribute('aria-sort');
      if (next !== 'none') th.setAttribute('aria-sort', next);
      const sign = next === 'descending' ? -1 : 1;
      const order = next === 'none' ? rows : [...rows].sort((a, b) => {
        const s = words(a.cells[i]), t = words(b.cells[i]);
        return !s || !t ? compareCells(s, t) : sign * compareCells(s, t);
      });
      body.append(...order);
    } }, ...th.childNodes));
  });
  const wide = heads.length >= WIDE_FROM;
  wrap.classList.toggle('wide', wide);
  if (!wide && rows.length < FILTER_FROM) return;
  const tools = h('div', { class: 'docs-table-tools' });
  if (rows.length >= FILTER_FROM) {
    const count = h('span', { role: 'status' }, `${rows.length} rows`);
    tools.append(h('input', { type: 'search', placeholder: 'Filter this table', 'aria-label': 'Filter this table', oninput: (/** @type {Event} */ e) => {
      const q = /** @type {HTMLInputElement} */ (e.target).value.toLowerCase().split(/\s+/).filter(Boolean);
      let n = 0;
      for (const r of rows) { const on = q.every((w) => (r.textContent || '').toLowerCase().includes(w)); r.hidden = !on; if (on) n++; }
      count.textContent = q.length ? `${n} of ${rows.length} rows` : `${rows.length} rows`;
    } }), count);
  }
  const box = h('div', { class: 'docs-table' }, tools);
  if (wide) tools.append(h('span', { class: 'grow' }), h('button', { type: 'button', class: 'btn btn-sm', onclick: () => enlarge(box) }, 'Enlarge'));
  wrap.replaceWith(box);
  box.append(wrap);
}

/** Shows a table over the whole window; it is moved there and back, so sorting and filter stay. @param {HTMLElement} box */
function enlarge(box) {
  if (box.closest('dialog')) return;
  const place = document.createComment('table');
  const back = /** @type {HTMLElement | null} */ (document.activeElement);
  const host = box.closest('.docs') || document.body;          // keeps the colours of the reading theme
  const dialog = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'diagram-large docs-large', 'aria-label': 'Table' },
    h('div', { class: 'diagram-tools' }, h('span', { class: 'grow' }), h('button', { type: 'button', class: 'btn btn-sm', onclick: () => dialog.close() }, 'Close'))));
  const restore = () => { if (place.isConnected) place.replaceWith(box); dialog.remove(); back?.focus?.({ preventScroll: true }); };
  dialog.addEventListener('keydown', (e) => e.stopPropagation());
  dialog.addEventListener('close', restore, { once: true });
  box.replaceWith(place);
  dialog.append(h('div', { class: 'docs-page' }, box));
  host.append(dialog);
  dialog.showModal();
}

/** The labelled lines of a list ("**Why:** text"), or null when it is another kind of list. @param {Element | undefined} list */
function labelled(list) {
  if (!list || list.tagName !== 'UL' || !list.children.length) return null;
  const out = [];
  for (const li of list.children) {
    const first = li.firstChild;
    if (!(first instanceof HTMLElement) || first.tagName !== 'STRONG' || !words(first).endsWith(':')) return null;
    out.push({ label: words(first).slice(0, -1), li, first });
  }
  return out;
}

/**
 * Entries of the form "### Title" + labelled list become cards; a "State" line becomes a chip and a filter.
 * @param {HTMLElement} page @param {{state: string, text: string}} keep the filter, kept by the caller so Back returns to it
 * @returns {{reveal: (el: Element) => void} | null}
 */
function dressCards(page, keep) {
  const found = [...page.querySelectorAll(':scope > h3')].map((head) => ({ head, lines: labelled(head.nextElementSibling || undefined) })).filter((x) => x.lines);
  if (found.length < CARDS_FROM) return null;
  /** @type {{el: HTMLElement, state: string}[]} */ const cards = [];
  for (const { head, lines } of found) {
    const list = /** @type {Element} */ (head.nextElementSibling);
    const before = head.previousElementSibling;
    const state = (lines || []).find((x) => /^state$/i.test(x.label));
    const value = state ? words(state.li).slice(words(state.first).length).trim() : '';
    const el = h('section', { class: 'docs-card' });
    const group = before?.classList.contains('docs-cards') ? before : h('div', { class: 'docs-cards' });
    if (group !== before) head.before(group);
    group.append(el);
    el.append(head, h('dl', null, (lines || []).filter((x) => x !== state).map((x) => { x.first.remove(); return h('div', null, h('dt', null, x.label), h('dd', null, ...x.li.childNodes)); })));
    list.remove();
    if (state) el.prepend(chip(value || 'open'));
    cards.push({ el, state: (value || 'open').split(/[ ,(;]/)[0].toLowerCase() });
  }
  const states = [...new Set(cards.map((c) => c.state))];
  if (!states.includes(keep.state)) keep.state = '';
  const status = h('span', { role: 'status' });
  const field = /** @type {HTMLInputElement} */ (h('input', { type: 'search', value: keep.text, placeholder: 'Filter, for example DC-5', 'aria-label': 'Filter the entries', oninput: () => { keep.text = field.value; apply(); } }));
  const all = [{ state: '', label: `All ${cards.length}` }, ...states.map((s) => ({ state: s, label: `${s.charAt(0).toUpperCase()}${s.slice(1)} ${cards.filter((c) => c.state === s).length}` }))];
  const buttons = all.map((x) => ({ state: x.state, el: h('button', { type: 'button', class: 'docs-pick', onclick: () => { keep.state = x.state; apply(); } }, x.label) }));
  function apply() {
    const q = keep.text.toLowerCase().split(/\s+/).filter(Boolean);
    let n = 0;
    for (const c of cards) {
      const on = (!keep.state || c.state === keep.state) && q.every((w) => (c.el.textContent || '').toLowerCase().includes(w));
      c.el.hidden = !on;
      if (on) n++;
    }
    for (const b of buttons) b.el.setAttribute('aria-pressed', String(b.state === keep.state));
    status.textContent = keep.state || q.length ? `${n} shown` : '';
  }
  let at = /** @type {Element} */ (cards[0].el.parentElement);
  while (at.previousElementSibling && at.tagName !== 'H2') at = at.previousElementSibling;
  (at.tagName === 'H2' ? at : /** @type {Element} */ (cards[0].el.parentElement)).before(h('div', { class: 'docs-filter' }, buttons.map((b) => b.el), field, status));
  apply();
  return { reveal: (el) => { if (el.closest('.docs-card')?.hasAttribute('hidden')) { keep.state = ''; keep.text = ''; field.value = ''; apply(); } } };
}

/** Everything below a level 2 heading can fold. @param {HTMLElement} page */
function dressSections(page) {
  const sections = [...page.querySelectorAll(':scope > h2')].map((head) => {
    const el = h('section', { class: 'docs-section' });
    head.before(el);
    let next = /** @type {ChildNode | null} */ (head);
    while (next && !(next !== head && next instanceof HTMLElement && (next.tagName === 'H2' || next.classList.contains('docs-steps')))) { const n = next; next = n.nextSibling; el.append(n); }
    const button = h('button', { type: 'button', class: 'docs-fold', 'aria-label': `Fold: ${words(head)}`, 'aria-expanded': 'true', onclick: () => fold(!el.classList.contains('folded')) });
    const fold = (/** @type {boolean} */ on) => { el.classList.toggle('folded', on); button.setAttribute('aria-expanded', String(!on)); };
    head.prepend(button);
    return { el, fold };
  });
  return {
    count: sections.length,
    /** @param {boolean} on */
    all: (on) => { for (const s of sections) s.fold(on); },
    /** @param {Element} target */
    reveal: (target) => { sections.find((s) => s.el.contains(target))?.fold(false); },
  };
}

/** @param {HTMLElement} page the article with the rendered nodes @param {{state: string, text: string}} keep */
export function dressPage(page, keep) {
  for (const t of page.querySelectorAll('.md-table')) dressTable(/** @type {HTMLElement} */ (t));
  const cards = dressCards(page, keep);
  const sections = dressSections(page);
  return { sections: sections.count, foldAll: sections.all, /** Unfolds and unfilters what hides `el`. @param {Element} el */ reveal: (el) => { cards?.reveal(el); sections.reveal(el); } };
}

/**
 * Marks words in the page without touching its nodes. @param {HTMLElement} page @param {string[]} list lower case
 * @returns {Range[]} in reading order
 */
export function markWords(page, list) {
  const store = /** @type {any} */ (CSS).highlights;
  store?.delete('docs-hit');
  /** @type {Range[]} */ const out = [];
  const find = [...new Set(list.filter((w) => w.length > 1))];
  if (!find.length) return out;
  const walk = document.createTreeWalker(page, NodeFilter.SHOW_TEXT, { acceptNode: (n) => (n.parentElement?.closest('svg, style, button, [hidden], .docs-facts') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) });
  for (let n = walk.nextNode(); n && out.length < 2000; n = walk.nextNode()) {
    const text = (n.nodeValue || '').toLowerCase();
    if (text.length !== (n.nodeValue || '').length) continue;
    const here = find.flatMap((w) => { const at = []; for (let i = text.indexOf(w); i >= 0; i = text.indexOf(w, i + w.length)) at.push([i, i + w.length]); return at; }).sort((a, b) => a[0] - b[0]);
    for (const [from, to] of here) { const r = document.createRange(); r.setStart(n, from); r.setEnd(n, to); out.push(r); }
  }
  if (store && out.length) store.set('docs-hit', new /** @type {any} */ (globalThis).Highlight(...out));
  return out;
}
