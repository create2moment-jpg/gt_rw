// @ts-check
/** Resting on a link to another document or section shows its beginning in a small card, so a reference does not cost the place in the text. */
import { h } from '../../core/util.js';
import { renderMarkdown } from '../../components/markdown.js';
import { splitDoc } from './docs_logic.js';

const WAIT_MS = 350, KEEP = 20, MAX_CHARS = 700;

/** The beginning of a section as nodes without links, diagrams or tables. A row of a register shows as its columns.
 * @param {string} text the document @param {string} anchor '' = the top of the page @returns {{title: string, body: Node[], missing: boolean}} */
export function excerpt(text, anchor) {
  const { nodes, headings } = renderMarkdown(text, { link: (_, label) => h('span', null, label), code: () => document.createTextNode(''), image: () => document.createTextNode('') });
  const page = h('div', null, nodes);
  const at = anchor ? [...page.querySelectorAll('[data-anchor]')].find((x) => /** @type {HTMLElement} */ (x).dataset.anchor === anchor) : null;
  const row = at?.closest('tr');
  if (row) {
    const heads = [...(row.closest('table')?.querySelectorAll('thead th') || [])].map((x) => x.textContent || '');
    const cells = [...row.cells].map((c) => (c.textContent || '').trim());
    const main = Math.max(1, heads.findIndex((x) => /title|question|limit|what/i.test(x)));
    const said = cells[main] || '', end = said.search(/[.;:]\s/);                // the first sentence is the title, the rest is text
    const title = end > 0 && said.length > 90 ? said.slice(0, end) : said, rest = said.slice(title.length).replace(/^[.;:]\s*/, '');
    return { title: `${cells[0]} ${title}`.trim(), missing: false,
      body: [...(rest ? [h('p', null, rest.length > 360 ? `${rest.slice(0, 360)}…` : rest)] : []), h('dl', null, cells.map((c, i) => (i && i !== main && c ? h('div', null, h('dt', null, heads[i] || ''), h('dd', null, c.length > 300 ? `${c.slice(0, 300)}…` : c)) : null)))] };
  }
  const head = at?.closest('h1, h2, h3, h4, h5, h6') || headings[0]?.el || null;
  /** @type {Node[]} */ const body = [];
  let chars = 0;
  for (let n = head ? head.nextElementSibling : page.firstElementChild; n && chars < MAX_CHARS; n = n.nextElementSibling) {
    if (/^H[1-6]$/.test(n.tagName)) { if (chars) break; continue; }
    if (n.matches('.md-table, hr, pre')) continue;
    chars += (n.textContent || '').length;
    body.push(n.cloneNode(true));
  }
  return { title: (head?.textContent || '').trim(), body, missing: !!anchor && !at };
}

/**
 * @param {HTMLElement} root links with `data-doc` in it get the card @param {(path: string, signal: AbortSignal) => Promise<string>} read the text of a document
 * @param {() => {path: string, text: string} | null} here the page on screen, which needs no request
 */
export function peek(root, read, here) {
  /** @type {Map<string, string>} */ const kept = new Map();
  /** @type {HTMLElement | null} */ let card = null;
  /** @type {HTMLElement | null} */ let link = null;
  /** @type {AbortController | null} */ let ctl = null;
  let timer = 0;
  const hide = () => { clearTimeout(timer); ctl?.abort(); ctl = null; card?.remove(); card = null; link?.removeAttribute('aria-describedby'); link = null; };
  /** @param {HTMLElement} a */
  async function show(a) {
    const { path, anchor } = splitDoc(a.dataset.doc || '');
    const mine = ctl = new AbortController();
    try {
      const now = here();
      let text = now?.path === path ? now.text : kept.get(path);
      if (text === undefined) {
        text = await read(path, mine.signal);
        kept.set(path, text);
        if (kept.size > KEEP) kept.delete(/** @type {string} */ (kept.keys().next().value));
      }
      if (mine.signal.aborted || !a.isConnected) return;
      const x = excerpt(text, anchor);
      card = h('div', { class: 'docs-peek docs-page', role: 'tooltip', id: 'docs-peek', popover: 'manual' }, h('b', null, x.title || path), x.body, h('small', null, x.missing ? `This section is not there any more: ${path}` : path));
      (root.closest('.docs') || document.body).append(card);
      /** @type {any} */ (card).showPopover();            // top layer: not cut off, and placed against the window
      a.setAttribute('aria-describedby', 'docs-peek');
      const r = a.getBoundingClientRect(), w = card.offsetWidth, tall = card.offsetHeight;
      card.style.left = `${Math.max(12, Math.min(r.left, innerWidth - w - 12))}px`;
      card.style.top = `${r.bottom + 8 + tall < innerHeight ? r.bottom + 8 : Math.max(12, r.top - tall - 8)}px`;
    } catch { /* the link itself still works and names the error */ }
  }
  /** @param {Event} e */
  const over = (e) => {
    if (/** @type {any} */ (e).pointerType === 'touch') return;
    const a = /** @type {HTMLElement | null} */ (/** @type {Element} */ (e.target).closest?.('a[data-doc]'));
    if (a === link) return;
    hide();
    if (!a) return;
    link = a;
    timer = window.setTimeout(() => { show(a); }, WAIT_MS);
  };
  const key = (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Escape' && card) { e.stopPropagation(); hide(); } };
  root.addEventListener('pointerover', over);
  root.addEventListener('pointerleave', hide);
  root.addEventListener('focusin', over);
  root.addEventListener('focusout', hide);
  root.addEventListener('pointerdown', hide);
  root.addEventListener('scroll', hide, { capture: true, passive: true });
  root.addEventListener('keydown', key);
  return { hide };
}
