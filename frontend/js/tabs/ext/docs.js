// @ts-check
/**
 * Docs tab (features/docs_viewer.md): the Markdown documents of this workspace, readable in the workbench. Folder tree and search on the left,
 * the page, its outline on the right. The open page is in the URL (`doc`), so reload, Back and a shared link work.
 * Read-only. Backend: ext/docs.py; rendering: components/markdown.js; pure logic: docs_logic.js.
 */
import { h, clear, copyText, debounce, isAbortError } from '../../core/util.js';
import { renderMarkdown } from '../../components/markdown.js';
import { diagramCard } from '../../components/diagram.js';
import { empty, errorBox, loading, toast } from '../../components/ui.js';
import { START, crumbs, folderLabel, neighbours, newest, resolveLink, splitDoc, tree } from './docs_logic.js';
import { injectDocsStyles } from './docs_style.js';

const PATH = '/api/x/docs';
const LANG = /** @type {Record<string, string>} */ ({ '': 'Text', text: 'Text', sh: 'Shell', bash: 'Shell', powershell: 'PowerShell', python: 'Python' });

/** @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx */
export function mount(root, ctx) {
  injectDocsStyles();
  const ts = ctx.tabState('docs');
  ts.q = ts.q ?? '';
  ts.scroll = ts.scroll ?? {};             // path -> scroll position, so Back returns to the same place
  ts.open = ts.open ?? { docs: true };     // folder path -> open
  /** @type {import('./docs_logic.js').Doc[]} */ let docs = [];
  /** @type {Set<string>} */ let known = new Set();
  /** @type {AbortController | null} */ let pageCtl = null;
  /** @type {AbortController | null} */ let findCtl = null;
  let shown = '';                          // path on screen
  let ready = false;                       // the list has arrived: links can be told apart from other files
  let disposed = false;
  /** @type {{draw: () => Promise<void>}[]} */ let diagrams = [];
  /** @type {{el: HTMLElement, link: HTMLElement}[]} */ let outline = [];

  const input = /** @type {HTMLInputElement} */ (h('input', { type: 'search', placeholder: 'Search all documents', 'aria-label': 'Search all documents', value: ts.q }));
  const list = h('nav', { class: 'docs-list', 'aria-label': 'Documents' });
  const bar = h('div', { class: 'docs-bar' });
  const scroll = h('div', { class: 'docs-scroll' });
  root.append(h('div', { class: 'docs' }, h('div', { class: 'docs-side' }, h('div', { class: 'docs-find' }, input), list), h('div', { class: 'docs-main' }, bar, scroll)));

  /** @param {string} path @param {Record<string, string> | undefined} query @param {AbortSignal} signal */
  const get = (path, query, signal) => ctx.client._send('GET', PATH + path, query, undefined, 'json', signal);
  const current = () => String(ctx.store.getState().doc || '');
  /** @param {string} doc */
  const go = (doc) => {
    if (doc === current()) show(); else ctx.store.set({ doc });
  };
  /** A link to a document; also opens in a new browser tab. @param {string} doc @param {Record<string, any>} attrs @param {...any} children */
  const docLink = (doc, attrs, ...children) => h('a', { href: `#/docs?doc=${encodeURIComponent(doc)}`, ...attrs, onclick: (/** @type {MouseEvent} */ e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
    e.preventDefault();
    go(doc);
  } }, ...children);
  /** @param {string} text @param {string} done */
  const copy = async (text, done) => { if (await copyText(text)) toast(done); else toast('The browser does not allow copying here; select the text instead', 'warn'); };
  /** @param {string} label @param {() => void} fn */
  const button = (label, fn) => h('button', { type: 'button', class: 'btn btn-sm', onclick: fn }, label);

  // ---- left: tree or search hits
  /** @param {import('./docs_logic.js').Folder} f @returns {Node[]} */
  const branch = (f) => [
    ...f.docs.map((d) => docLink(d.path, { class: 'docs-item', title: d.path, 'aria-current': d.path === shown ? 'page' : null }, d.title)),
    ...f.folders.map((x) => h('details', { open: !!ts.open[x.path] || shown.startsWith(`${x.path}/`), ontoggle: (/** @type {Event} */ e) => { ts.open[x.path] = /** @type {HTMLDetailsElement} */ (e.target).open; } },
      h('summary', null, folderLabel(x.name)), branch(x))),
  ];
  function drawTree() {
    clear(list).append(...branch(tree(docs)));
    list.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
  }
  async function find() {
    findCtl?.abort();
    const q = input.value.trim();
    ts.q = q;
    if (!q) { drawTree(); return; }
    const ctl = findCtl = new AbortController();
    try {
      const r = await get('/search', { q }, ctl.signal);
      if (disposed || ctl.signal.aborted) return;
      clear(list).append(h('div', { class: 'hint', role: 'status', style: 'padding:4px 8px' }, r.total > r.hits.length ? `Best ${r.hits.length} of ${r.total} documents` : `${r.total} document${r.total === 1 ? '' : 's'}`),
        ...r.hits.map((/** @type {any} */ x) => docLink(x.path, { class: 'docs-item', title: x.path, 'aria-current': x.path === shown ? 'page' : null },
          h('b', null, x.title), h('small', null, x.heading && x.heading !== x.title ? `${x.heading}: ` : '', x.snippet === x.title ? x.path : x.snippet))));
      if (!r.total) list.append(empty('Nothing found', 'Every word must occur in the document. Try fewer or shorter words.'));
    } catch (e) {
      if (!disposed && !isAbortError(e)) clear(list).append(errorBox(e, find));
    }
  }

  // ---- middle: start page or a document
  function drawStart() {
    diagrams = [];
    outline = [];
    scroll.classList.add('no-toc');
    clear(bar).append(h('span', { class: 'docs-path' }, `${docs.length} documents`));
    if (!docs.length) { clear(scroll).append(empty('No documents here', 'The workbench runs without the docs folder of its repository.')); return; }
    const start = START.filter((s) => known.has(s.path));
    clear(scroll).append(h('div', { class: 'docs-page' }, h('h1', null, 'Documents'),
      h('div', { class: 'docs-start' }, start.map((s) => docLink(s.path, { class: 'docs-item' }, h('b', null, s.title), h('small', null, s.text)))),
      h('h2', null, 'Latest changes'),
      newest(docs).map((d) => docLink(d.path, { class: 'docs-item' }, d.title, h('small', null, `${new Date(d.modified * 1000).toLocaleDateString()} · ${d.path}`)))));
    scroll.scrollTop = ts.scroll[''] || 0;
  }

  /** @param {string} anchor */
  function jump(anchor) {
    const el = [...scroll.querySelectorAll('[data-anchor]')].find((x) => /** @type {HTMLElement} */ (x).dataset.anchor === anchor);
    if (!el) return false;
    el.scrollIntoView({ block: 'start' });
    /** @type {HTMLElement} */ (el).focus({ preventScroll: true });
    return true;
  }

  /** Marks the section on screen in the outline. */
  function markSection() {
    const top = scroll.getBoundingClientRect().top + 60;
    let at = outline[0];
    for (const x of outline) if (x.el.getBoundingClientRect().top <= top) at = x;
    for (const x of outline) if (x === at) x.link.setAttribute('aria-current', 'true'); else x.link.removeAttribute('aria-current');
  }

  /** @param {{path: string, title: string, modified: number, text: string}} doc */
  function drawPage(doc) {
    diagrams = [];
    const { nodes, headings } = renderMarkdown(doc.text, {
      link: (href, label) => {
        const to = resolveLink(doc.path, href, known);
        if (to.kind === 'doc') return docLink(to.target, {}, label);
        if (to.kind === 'web') return h('a', { href: to.target, target: '_blank', rel: 'noopener noreferrer' }, label);
        return h('span', { class: 'md-file', title: `Not a document of this tab: ${to.target}` }, label);
      },
      code: (text, lang) => {
        if (lang === 'mermaid') {
          const d = diagramCard(text, (t) => { copy(t, 'Copied'); });
          diagrams.push(d);
          return d.el;
        }
        return h('div', { class: 'docs-code' },
        h('div', { class: 'docs-code-bar' }, h('span', null, LANG[lang] || lang), button('Copy', () => { copy(text, 'Copied'); })), h('pre', { tabindex: '0' }, h('code', null, text)));
      },
    });
    clear(bar).append(docLink('', { class: 'btn btn-sm' }, 'All documents'), h('span', { class: 'docs-path' }, doc.path),
      button('Copy path', () => { copy(doc.path, 'Path copied'); }), button('Copy page', () => { copy(doc.text, 'Page copied as Markdown'); }));
    const toc = headings.filter((x) => x.level === 2 || x.level === 3);
    outline = toc.map((x) => ({ el: x.el, link: docLink(`${doc.path}#${x.slug}`, { class: `docs-item${x.level === 3 ? ' sub' : ''}` }, x.text) }));
    const facts = [`Updated ${new Date(doc.modified * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })}`,
      diagrams.length ? `${diagrams.length} diagram${diagrams.length > 1 ? 's' : ''}` : ''].filter(Boolean).join(' · ');
    const head = h('header', { class: 'docs-head' }, h('div', { class: 'docs-crumbs' }, crumbs(doc.path).join(' › ')));
    const first = nodes[0] === headings[0]?.el && headings[0].level === 1 ? nodes.shift() : null;
    head.append(first || h('h1', null, doc.title), h('div', { class: 'docs-facts' }, facts));
    const { before, after } = neighbours(tree(docs), doc.path);
    const step = (/** @type {import('./docs_logic.js').Doc | null} */ d, /** @type {string} */ label) => (d ? docLink(d.path, { class: `docs-item docs-${label.toLowerCase()}` }, h('small', null, label), d.title) : h('span'));
    clear(scroll).append(h('article', { class: 'docs-page' }, head, nodes.length ? nodes : empty('This document is empty'),
      before || after ? h('nav', { class: 'docs-steps', 'aria-label': 'Next pages' }, step(before, 'Previous'), step(after, 'Next')) : null),
      toc.length > 1 ? h('nav', { class: 'docs-toc', 'aria-label': 'On this page' }, h('b', null, 'On this page'), outline.map((x) => x.link)) : '');
    scroll.classList.toggle('no-toc', toc.length < 2);
    for (const d of diagrams) d.draw();
  }

  async function show() {
    if (!ready) return;                    // load() shows the page of the URL when the list is there
    pageCtl?.abort();
    const { path, anchor } = splitDoc(current());
    if (path === shown && path && scroll.querySelector('article')) { jump(anchor) || (scroll.scrollTop = ts.scroll[path] || 0); return; }
    shown = path;
    if (!input.value.trim()) drawTree();
    else for (const a of list.querySelectorAll('.docs-item')) { if (/** @type {HTMLElement} */ (a).title === path) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); }
    if (!path) { drawStart(); return; }
    const ctl = pageCtl = new AbortController();
    const wait = setTimeout(() => { clear(bar); clear(scroll).append(loading('Opening…')); }, 200);
    try {
      const doc = await get('/page', { path }, ctl.signal);
      if (disposed || ctl.signal.aborted) return;
      drawPage(doc);
      if (!anchor || !jump(anchor)) scroll.scrollTop = ts.scroll[path] || 0;
      markSection();
    } catch (e) {
      if (disposed || isAbortError(e)) return;
      clear(bar).append(docLink('', { class: 'btn btn-sm' }, 'All documents'), h('span', { class: 'docs-path' }, path));
      clear(scroll).append(errorBox(e, () => { show(); }));
    } finally { clearTimeout(wait); }
  }

  const listCtl = new AbortController();
  async function load() {
    clear(scroll).append(loading('Loading the documents…'));
    try {
      docs = (await get('', undefined, listCtl.signal)).documents;
      if (disposed) return;
      known = new Set(docs.map((d) => d.path));
      ready = true;
      shown = splitDoc(current()).path;
      if (ts.q) find(); else drawTree();
      await show();
    } catch (e) {
      if (!disposed && !isAbortError(e)) clear(scroll).append(errorBox(e, load));
    }
  }

  const findSoon = debounce(find, 250);
  input.addEventListener('input', findSoon);
  scroll.addEventListener('scroll', () => { if (scroll.querySelector('.docs-page')) ts.scroll[shown] = scroll.scrollTop; if (outline.length) markSection(); }, { passive: true });
  const themeWatch = new MutationObserver(() => { for (const d of diagrams) d.draw(); });
  themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  const unsub = ctx.store.subscribe(() => { show(); }, (s) => s.doc);
  load();
  return {
    unmount() {
      disposed = true;
      themeWatch.disconnect();
      document.querySelector('dialog.diagram-large')?.remove();
      unsub();
      findSoon.cancel();
      for (const c of [listCtl, pageCtl, findCtl]) c?.abort();
    },
  };
}
