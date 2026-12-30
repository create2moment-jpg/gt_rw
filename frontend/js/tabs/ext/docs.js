// @ts-check
/**
 * Docs tab (features/docs_viewer.md): the Markdown documents of this workspace, readable in the workbench. Index by subject and search on the left,
 * the page, its outline on the right. How it looks (width, theme, lists): docs_reading.js. Tables, cards, folding: docs_page.js; previews of links: docs_peek.js. The open page is in the URL (`doc`), so reload, Back and a shared link work.
 * Read-only. Backend: ext/docs.py; rendering: components/markdown.js; pure logic: docs_logic.js.
 */
import { h, clear, copyText, debounce, isAbortError } from '../../core/util.js';
import { renderMarkdown, slugOf } from '../../components/markdown.js';
import { diagramCard } from '../../components/diagram.js';
import { empty, errorBox, loading, toast } from '../../components/ui.js';
import { crumbs, diagramNames, entryOf, folderLabel, isOpening, namedDoc, needsNumbers, neighbours, ownIds, resolveLink, shelves, splitDoc, splitIds } from './docs_logic.js';
import { dressPage, markWords } from './docs_page.js';
import { figureCard } from './docs_figure.js';
import { peek } from './docs_peek.js';
import { colourCode } from './docs_code.js';
import { menu, readingControls } from './docs_reading.js';
import { remember, startPage } from './docs_start.js';
import { injectDocsStyles } from './docs_style.js';

const PATH = '/api/x/docs';
const LONG_OUTLINE = 14;                   // from here on the outline shows sub-sections only of the section on screen
const LANG = /** @type {Record<string, string>} */ ({ '': 'Text', text: 'Text', sh: 'Shell', bash: 'Shell', powershell: 'PowerShell', python: 'Python', py: 'Python', yaml: 'YAML', json: 'JSON', sql: 'SQL' });
const OWN_KEYS = ['ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown', ' '];      // scroll and move here, not through the frames of a recording

/** @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx */
export function mount(root, ctx) {
  injectDocsStyles();
  const ts = ctx.tabState('docs');
  ts.q = ts.q ?? '';
  ts.scroll = ts.scroll ?? {};             // path -> scroll position, so Back returns to the same place
  ts.open = ts.open ?? { 'Improve the GT model': true, 'How the GT model works': true };     // shelf or group -> open
  ts.filter = ts.filter ?? {};             // path -> filter of its cards
  /** @type {import('./docs_logic.js').Doc[]} */ let docs = [];
  /** @type {import('./docs_logic.js').Folder[]} */ let shelf = [];
  /** @type {Set<string>} */ let known = new Set();
  /** @type {AbortController | null} */ let pageCtl = null;
  /** @type {AbortController | null} */ let findCtl = null;
  let shown = '';                          // path on screen
  let ready = false;                       // the list has arrived: links can be told apart from other files
  let disposed = false;
  /** @type {{draw: () => Promise<void>}[]} */ let diagrams = [];
  /** @type {ReturnType<typeof figureCard>[]} */ let figures = [];
  const dropFigures = () => { for (const f of figures) f.free(); figures = []; };
  /** @type {{el: HTMLElement, link: HTMLElement, level: number}[]} */ let outline = [];
  /** @type {Record<string, string>} */ let refs = {};                     // id -> "path#anchor"
  /** @type {{path: string, text: string} | null} */ let page = null;
  /** @type {ReturnType<typeof dressPage> | null} */ let tools = null;
  /** @type {string[]} */ let wanted = [];                                 // words of the search hit that was opened
  /** @type {Range[]} */ let marks = [];
  let at = 0;                              // the marked word in view

  const input = /** @type {HTMLInputElement} */ (h('input', { type: 'search', placeholder: 'Search all documents   /', 'aria-label': 'Search all documents', value: ts.q }));
  const list = h('nav', { class: 'docs-list', 'aria-label': 'Documents' });
  const where = h('nav', { class: 'docs-path', 'aria-label': 'Place in the index' });
  const progress = h('div', { class: 'docs-progress', 'aria-hidden': 'true' });
  const found = h('div', { class: 'docs-found' });
  const scroll = h('div', { class: 'docs-scroll', tabindex: '-1' });
  const bar = h('div', { class: 'docs-bar', role: 'toolbar', 'aria-label': 'Reading' });
  const frame = h('div', { class: 'docs' }, h('div', { class: 'docs-side' }, h('div', { class: 'docs-find' }, input), list), h('div', { class: 'docs-main' }, bar, progress, found, scroll));
  root.append(frame);

  /** @param {string} path @param {Record<string, string> | undefined} query @param {AbortSignal} signal */
  const get = (path, query, signal) => ctx.client._send('GET', PATH + path, query, undefined, 'json', signal);
  const current = () => String(ctx.store.getState().doc || '');
  /** @param {string} doc @param {string[]} [words] marked on the page */
  const go = (doc, words = []) => {
    wanted = words;
    peeks.hide();
    if (doc === current()) show(); else ctx.store.set({ doc });
  };
  /** A link to a document; also opens in a new browser tab. @param {string} doc @param {Record<string, any> & {words?: string[]}} attrs @param {...any} children */
  const docLink = (doc, { words, ...attrs }, ...children) => h('a', { href: `#/docs?doc=${encodeURIComponent(doc)}`, ...attrs, onclick: (/** @type {MouseEvent} */ e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
    e.preventDefault();
    go(doc, words);
  } }, ...children);
  /** @param {string} text @param {string} done */
  const copy = async (text, done) => { if (await copyText(text)) toast(done); else toast('The browser does not allow copying here; select the text instead', 'warn'); };
  /** @param {string} label @param {() => void} fn */
  const button = (label, fn) => h('button', { type: 'button', class: 'btn btn-sm', onclick: fn }, label);

  // ---- left: index or search hits
  /** @param {import('./docs_logic.js').Folder} f @param {number} [level] @returns {Node[]} */
  const branch = (f, level = 0) => [
    ...f.docs.map((d) => { const { no, text } = entryOf(d); return docLink(d.path, { class: 'docs-item', title: `${d.title}\n${d.path}`, 'data-path': d.path, 'aria-current': d.path === shown ? 'page' : null }, no ? h('i', null, no) : null, h('span', null, text)); }),
    ...f.folders.map((x) => part(x, level + 1)),
  ];
  /** @param {import('./docs_logic.js').Folder} x @param {number} level @returns {HTMLElement} */
  const part = (x, level) => h('details', { class: level ? null : 'docs-shelf', open: !!ts.open[x.path] || holds(x), ontoggle: (/** @type {Event} */ e) => { ts.open[x.path] = /** @type {HTMLDetailsElement} */ (e.target).open; } },
    h('summary', null, level ? folderLabel(x.name) : x.name), branch(x, level));
  /** @param {import('./docs_logic.js').Folder} x @returns {boolean} */
  const holds = (x) => x.docs.some((d) => d.path === shown) || x.folders.some(holds);
  function drawTree() {
    clear(list).append(...shelf.map((x) => part(x, 0)));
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
        ...r.hits.map((/** @type {any} */ x) => docLink(x.heading ? `${x.path}#${slugOf(x.heading)}${x.nth ? `-${x.nth}` : ''}` : x.path, { class: 'docs-item', title: x.path, 'data-path': x.path, words: q.toLowerCase().split(/\s+/), 'aria-current': x.path === shown ? 'page' : null },
          h('b', null, x.title), h('small', null, x.heading && x.heading !== x.title && x.heading !== x.snippet ? `${x.heading}: ` : '', x.snippet === x.title ? x.path : x.snippet))));
      if (!r.total) list.append(empty('Nothing found', 'Every word must occur in the document. Try fewer or shorter words.'));
    } catch (e) {
      if (!disposed && !isAbortError(e)) clear(list).append(errorBox(e, find));
    }
  }

  // ---- middle: start page or a document
  function drawStart() {
    dropFigures();
    diagrams = [];
    outline = [];
    page = null;
    tools = null;
    drawBar('');
    clear(scroll).append(docs.length ? startPage(docs, docLink) : empty('No documents here', 'The workbench runs without the docs folder of its repository.'));
    reading.page(false);
    scroll.scrollTop = ts.scroll[''] || 0;
  }

  /** @param {string} anchor */
  function jump(anchor) {
    const el = [...scroll.querySelectorAll('[data-anchor]')].find((x) => /** @type {HTMLElement} */ (x).dataset.anchor === anchor);
    if (!el) return false;
    tools?.reveal(el);
    el.scrollIntoView({ block: el.tagName === 'TR' ? 'center' : 'start' });
    el.classList.remove('docs-flash');
    void (/** @type {HTMLElement} */ (el).offsetWidth);             // starts the animation again
    el.classList.add('docs-flash');
    /** @type {HTMLElement} */ (el).focus({ preventScroll: true });
    return true;
  }

  /** A table that fits keeps its header in view; one that does not scrolls sideways. */
  function fitTables() {
    for (const t of scroll.querySelectorAll('.md-table')) t.classList.toggle('scrolls', t.scrollWidth > t.clientWidth + 1);
  }
  const resized = new ResizeObserver(debounce(fitTables, 100));
  resized.observe(scroll);

  /** Keeps the line at the top of the page in place while the page changes its shape. @param {() => void} change */
  function around(change) {
    const top = scroll.getBoundingClientRect().top;
    const el = scroll.scrollTop > 0 ? [...scroll.querySelectorAll('article :is(h1, h2, h3, h4, p, li, tr, pre, figure)')].find((x) => { const r = x.getBoundingClientRect(); return r.height > 0 && r.bottom > top; }) : null;
    const before = el?.getBoundingClientRect().top || 0;
    change();
    fitTables();
    if (el) scroll.scrollTop += el.getBoundingClientRect().top - before;
  }
  const redraw = () => { for (const d of [...figures, ...diagrams]) d.draw(); };
  const reading = readingControls(frame, { around, recolour: redraw });
  const entry = (/** @type {string} */ label, /** @type {() => void} */ fn) => h('button', { type: 'button', class: 'docs-choice', onclick: () => { more.close(); fn(); } }, label);
  const foldButton = entry('Fold all sections', () => {
    const on = foldButton.textContent === 'Fold all sections';
    tools?.foldAll(on);
    foldButton.textContent = on ? 'Unfold all sections' : 'Fold all sections';
    fitTables();
  });
  const address = (/** @type {string} */ doc) => `${location.origin}${location.pathname}#/docs?doc=${encodeURIComponent(doc)}`;
  const more = menu('More', 'More for this page', foldButton, entry('Copy link', () => { copy(address(shown), 'Link copied'); }), entry('Copy path', () => { copy(shown, 'Path copied'); }), entry('Copy page as Markdown', () => { if (page) copy(page.text, 'Page copied as Markdown'); }));
  frame.append(more.panel);
  bar.append(reading.index, where, ...reading.controls, reading.outline, more.button);
  /** @param {string} path '' = start page */
  function drawBar(path) {
    clear(where).append(path ? docLink('', { title: 'Start page' }, 'Documents') : h('b', null, `${docs.length} documents`), ...(path ? crumbs(path).flatMap((x) => [h('span', { 'aria-hidden': 'true' }, '›'), h('span', null, x)]) : []));
    more.button.toggleAttribute('disabled', !path);
    foldButton.textContent = 'Fold all sections';
    progress.style.transform = 'scaleX(0)';
  }

  /** Marks the words of the opened search hit and goes to the first one in its section. @param {string} anchor */
  function markFound(anchor) {
    const article = /** @type {HTMLElement | null} */ (scroll.querySelector('article'));
    marks = article ? markWords(article, wanted) : [];
    clear(found);
    if (!marks.length) return;
    const from = anchor ? [...scroll.querySelectorAll('[data-anchor]')].find((x) => /** @type {HTMLElement} */ (x).dataset.anchor === anchor) : null;
    at = Math.max(0, from ? marks.findIndex((r) => r.startContainer !== from && (from.compareDocumentPosition(r.startContainer) & (Node.DOCUMENT_POSITION_FOLLOWING | Node.DOCUMENT_POSITION_CONTAINED_BY))) : 0);
    const count = h('span', { role: 'status' });
    const show = (/** @type {number} */ step) => {
      at = (at + step + marks.length) % marks.length;
      const el = marks[at].startContainer.parentElement;
      if (el) { tools?.reveal(el); el.scrollIntoView({ block: 'center' }); }
      count.textContent = `${at + 1} of ${marks.length}`;
      /** @type {any} */ (CSS).highlights?.set('docs-hit-now', new /** @type {any} */ (globalThis).Highlight(marks[at]));
    };
    found.append(button('‹', () => show(-1)), count, button('›', () => show(1)));
    for (const [b, name] of [[found.firstElementChild, 'Previous match'], [found.lastElementChild, 'Next match']]) /** @type {Element} */ (b).setAttribute('aria-label', String(name));
    show(0);
  }
  function unmark() { marks = []; clear(found); for (const k of ['docs-hit', 'docs-hit-now']) /** @type {any} */ (CSS).highlights?.delete(k); }

  /** Marks the section on screen in the outline. */
  function markSection() {
    const top = scroll.getBoundingClientRect().top + 90;      // below the bar of filters, where a jump puts a card
    let now = outline[0], group = null, parent = null;
    let best = -Infinity;
    for (const x of outline) {
      const y = x.el.offsetParent ? x.el.getBoundingClientRect().top : Infinity;
      if (y <= top && y > best) { now = x; best = y; }               // cards of one row: the first
    }
    if (!now || now.link.hasAttribute('aria-current')) return;
    for (const x of outline) { if (x.level === 2) parent = x; if (x === now) group = parent; }
    for (const x of outline) {
      if (x.level === 2) parent = x;
      x.link.hidden = outline.length > LONG_OUTLINE && x.level > 2 && parent !== group;
      if (x === now) x.link.setAttribute('aria-current', 'true'); else x.link.removeAttribute('aria-current');
    }
    const list = now.link.parentElement;
    if (list && (now.link.offsetTop < list.scrollTop || now.link.offsetTop + now.link.offsetHeight > list.scrollTop + list.clientHeight)) list.scrollTop = now.link.offsetTop - list.clientHeight / 3;
  }

  /** @param {{path: string, title: string, modified: number, text: string}} doc */
  function drawPage(doc) {
    dropFigures();
    diagrams = [];
    page = doc;
    const own = ownIds(doc.text, (t) => slugOf(t.replace(/`|\*\*|\]\([^)]*\)|\[/g, '')));
    // ids of the improvement plans and findings mean the same everywhere in docs/; elsewhere the same letters may mean something else
    const target = (/** @type {string} */ id) => (own.has(id) ? `${doc.path}#${own.get(id)}` : doc.path.startsWith('docs/') && Object.hasOwn(refs, id) ? refs[id] : undefined);
    let drawn = 0;
    const names = diagramNames(doc.text);
    const { nodes, headings } = renderMarkdown(doc.text, {
      text: (s) => splitIds(s, target).map((x) => (typeof x === 'string' ? document.createTextNode(x) : docLink(x.doc, { class: 'docs-ref', 'data-doc': x.doc }, x.id))),
      link: (href, label) => {
        const to = resolveLink(doc.path, href, known);
        if (to.kind === 'doc') return docLink(to.target, { 'data-doc': to.target, class: /^[A-Z]{1,4}-?\d{1,3}$/.test(label.map((n) => n.textContent).join('')) ? 'docs-ref' : null }, label);
        if (to.kind === 'web') return h('a', { href: to.target, target: '_blank', rel: 'noopener noreferrer' }, label);
        return h('span', { class: 'md-file', title: `Not a document of this tab: ${to.target}` }, label);
      },
      inlineCode: (name) => {
        const to = namedDoc(doc.path, name, known);
        return to ? docLink(to, { 'data-doc': to, class: 'docs-name' }, h('code', null, name)) : null;
      },
      image: (src, alt, caption) => {
        const f = figureCard(resolveLink(doc.path, src, known).target, alt, caption, figures.length + 1, (path) => get('/image', { path }, /** @type {AbortController} */ (pageCtl).signal));
        figures.push(f);
        return f.el;
      },
      code: (text, lang) => {
        if (lang === 'mermaid') {
          const d = diagramCard(text, (t) => { copy(t, 'Copied'); }, names[drawn++], frame);
          diagrams.push(d);
          return d.el;
        }
        return h('div', { class: 'docs-code' },
        h('div', { class: 'docs-code-bar' }, h('span', null, LANG[lang] || lang), button('Copy', () => { copy(text, 'Copied'); })), h('pre', { tabindex: '0' }, h('code', null, colourCode(text, lang))));
      },
    });
    drawBar(doc.path);
    const toc = headings.filter((x) => x.level === 2 || x.level === 3);
    outline = toc.map((x) => ({ el: x.el, level: x.level, link: docLink(`${doc.path}#${x.slug}`, { class: `docs-item${x.level === 3 ? ' sub' : ''}` }, x.text) }));
    const facts = [`Updated ${new Date(doc.modified * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })}`,
      figures.length ? `${figures.length} figure${figures.length > 1 ? 's' : ''}` : '', diagrams.length ? `${diagrams.length} diagram${diagrams.length > 1 ? 's' : ''}` : ''].filter(Boolean).join(' · ');
    for (const x of toc) {
      x.el.append(h('button', { type: 'button', class: 'docs-anchor', title: 'Copy the link to this section', 'aria-label': `Copy the link to: ${x.text}`, onclick: () => { copy(address(`${doc.path}#${x.slug}`), 'Link to this section copied'); } }));
    }
    const head = h('header', { class: 'docs-head' }, h('div', { class: 'docs-kicker' }, crumbs(doc.path).join(' · ')));
    const first = nodes[0] === headings[0]?.el && headings[0].level === 1 ? nodes.shift() : null;
    head.append(first || h('h1', null, doc.title));
    const opening = /** @type {HTMLElement | undefined} */ (nodes[0]);
    if (opening?.tagName === 'P' && isOpening(opening.textContent || '')) { opening.classList.add('docs-lede'); head.append(opening); nodes.shift(); }
    head.append(h('div', { class: 'docs-facts' }, facts));
    const { before, after } = neighbours(shelf, doc.path);
    const step = (/** @type {import('./docs_logic.js').Doc | null} */ d, /** @type {string} */ label) => (d ? docLink(d.path, { class: `docs-item docs-${label.toLowerCase()}` }, h('small', null, label), d.title) : h('span'));
    const numbered = needsNumbers(toc.filter((x) => x.level === 2).map((x) => x.text));
    const article = h('article', { class: `docs-page${numbered ? ' numbered' : ''}` }, head, nodes.length ? nodes : empty('This document is empty'),
      before || after ? h('nav', { class: 'docs-steps', 'aria-label': 'Next pages' }, step(before, 'Previous'), step(after, 'Next')) : null);
    tools = dressPage(article, ts.filter[doc.path] ??= { state: '', text: '' });
    foldButton.hidden = tools.sections < 3;
    clear(scroll).append(article,
      toc.length > 1 ? h('nav', { class: `docs-toc${numbered ? ' numbered' : ''}`, 'aria-label': 'On this page' }, h('b', null, 'On this page'), outline.map((x) => x.link)) : '');
    reading.page(toc.length > 1);
    fitTables();
    keep();
    Promise.all([...figures, ...diagrams].map((d) => d.draw())).then(() => { if (!disposed && page === doc) markSection(); });
  }

  async function show() {
    if (!ready) return;                    // load() shows the page of the URL when the list is there
    pageCtl?.abort();
    const { path, anchor } = splitDoc(current());
    unmark();
    if (path === shown && path && scroll.querySelector('article')) { reading.settle(); jump(anchor) || (scroll.scrollTop = ts.scroll[path] || 0); markFound(anchor); return; }
    shown = path;
    if (!input.value.trim()) drawTree();
    else for (const a of list.querySelectorAll('.docs-item')) { if (/** @type {HTMLElement} */ (a).dataset.path === path) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); }
    if (!path) { drawStart(); return; }
    const ctl = pageCtl = new AbortController();
    const wait = setTimeout(() => { clear(scroll).append(loading('Opening…')); }, 200);
    try {
      const doc = await get('/page', { path }, ctl.signal);
      if (disposed || ctl.signal.aborted) return;
      drawPage(doc);
      if (!anchor || !jump(anchor)) scroll.scrollTop = ts.scroll[path] || 0;
      markFound(anchor);
      markSection();
    } catch (e) {
      if (disposed || isAbortError(e)) return;
      page = null;
      drawBar(path);
      reading.page(false);
      clear(scroll).append(errorBox(e, () => { show(); }));
    } finally { clearTimeout(wait); }
  }

  const peeks = peek(scroll, async (path, signal) => (await get('/page', { path }, signal)).text, () => page);
  const listCtl = new AbortController();
  async function load() {
    clear(scroll).append(loading('Loading the documents…'));
    try {
      const got = await get('', undefined, listCtl.signal);
      docs = got.documents;
      refs = got.refs || {};
      if (disposed) return;
      known = new Set(docs.map((d) => d.path));
      shelf = shelves(docs);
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
  /** Arrow keys walk through the hits, Enter in the field opens the first one. @param {KeyboardEvent} e */
  const walk = (e) => {
    const items = /** @type {HTMLElement[]} */ ([...list.querySelectorAll('a.docs-item')].filter((a) => /** @type {HTMLElement} */ (a).offsetParent));
    const i = items.indexOf(/** @type {HTMLElement} */ (document.activeElement));
    if (e.key === 'Enter' && e.target === input && input.value.trim()) { e.preventDefault(); findSoon.cancel(); find().then(() => /** @type {HTMLElement | null} */ (list.querySelector('a.docs-item'))?.click()); return; }
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    e.stopPropagation();
    if (e.key === 'ArrowUp' && i <= 0) input.focus(); else items[e.key === 'ArrowDown' ? i + 1 : i - 1]?.focus();
  };
  input.parentElement?.parentElement?.addEventListener('keydown', walk);
  /** The keys of this tab, before those of the workbench: "/" search, "[" index, "]" outline, and the keys that scroll. @param {KeyboardEvent} e */
  const keys = (e) => {
    const t = /** @type {HTMLElement} */ (e.target);
    const plain = !(e.ctrlKey || e.metaKey || e.altKey) || e.getModifierState?.('AltGraph');      // [ and ] need AltGr on some keyboards
    if (!plain || t.isContentEditable || (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) && /** @type {any} */ (t).type !== 'range') || document.querySelector('dialog[open]')) return;
    if (OWN_KEYS.includes(e.key)) {
      e.stopPropagation();
      if (!frame.contains(t) && !t.closest?.('button, a, summary')) scroll.focus({ preventScroll: true });      // so the key scrolls the page
      return;
    }
    if (e.key === '[' || e.key === ']') { e.preventDefault(); e.stopPropagation(); if (!e.repeat) (e.key === '[' ? reading.index : reading.outline).click(); return; }
    if (e.key !== '/') return;
    e.preventDefault();
    e.stopPropagation();
    if (frame.classList.contains('no-index')) reading.toggle('index', true);
    input.focus();
    input.select();
  };
  document.addEventListener('keydown', keys, true);
  const keep = debounce(() => {
    if (!page || disposed) return;
    const now = outline.find((x) => x.link.hasAttribute('aria-current'));
    const far = scroll.scrollTop > 200 && now;
    remember({ path: page.path, slug: far ? /** @type {HTMLElement} */ (now.el).dataset.anchor || '' : '', section: far ? now.link.textContent || '' : '' });
  }, 600);
  scroll.addEventListener('scroll', () => {
    if (scroll.querySelector('.docs-page')) ts.scroll[shown] = scroll.scrollTop;
    if (outline.length) markSection();
    if (page) { progress.style.transform = `scaleX(${Math.min(1, scroll.scrollTop / Math.max(1, scroll.scrollHeight - scroll.clientHeight))})`; keep(); }
  }, { passive: true });
  const themeWatch = new MutationObserver(redraw);
  themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  const unsub = ctx.store.subscribe(() => { show(); }, (s) => s.doc);
  load();
  return {
    unmount() {
      disposed = true;
      dropFigures();
      reading.close();
      themeWatch.disconnect();
      resized.disconnect();
      peeks.hide();
      unmark();
      document.removeEventListener('keydown', keys, true);
      document.querySelector('dialog.diagram-large')?.remove();
      unsub();
      findSoon.cancel();
      keep.cancel();
      for (const c of [listCtl, pageCtl, findCtl]) c?.abort();
    },
  };
}
