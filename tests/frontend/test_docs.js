// @ts-check
/** Docs tab: Markdown -> DOM (components/markdown.js), links and tree (tabs/ext/docs_logic.js), the document in the URL (core/router.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/components/markdown.js');
  const L = await import(base + 'js/tabs/ext/docs_logic.js');
  const R = await import(base + 'js/core/router.js');
  const S = await import(base + 'js/core/store.js');
  const html = (/** @type {string} */ md, /** @type {any} */ o = {}) => { const d = document.createElement('div'); d.append(...M.renderMarkdown(md, o).nodes); return d; };
  const out = (/** @type {string} */ md) => html(md).innerHTML;

  describe('markdown.inline', () => {
    it('emphasis, code and escapes', () => {
      expect(out('a **b `x*y`** *c* _d_ ~~e~~')).toBe('<p>a <strong>b <code>x*y</code></strong> <em>c</em> <em>d</em> <del>e</del></p>');
      expect(out('**a *b* c** ***d***')).toBe('<p><strong>a <em>b</em> c</strong> <strong><em>d</em></strong></p>');
      expect(out('snake_case_name 2 * 3 * 4 \\*x\\* a*')).toBe('<p>snake_case_name 2 * 3 * 4 *x* a*</p>');
      expect(out('`` a`b `` `open')).toBe('<p><code>a`b</code> `open</p>');
    });
    it('links: labels with code, addresses with brackets and titles, bare addresses', () => {
      const seen = /** @type {string[]} */ ([]);
      const d = html('[`a` b](x_(1).md "T") <https://e.org/a> see https://e.org/b. ![p](i.png)', { link: (/** @type {string} */ href, /** @type {Node[]} */ l) => { seen.push(href); const a = document.createElement('a'); a.append(...l); return a; } });
      expect(seen).toEqual(['x_(1).md', 'https://e.org/a', 'https://e.org/b']);
      expect(d.textContent).toBe('a b https://e.org/a see https://e.org/b. Picture: p');
    });
    it('formulas only when they look like one', () => {
      expect(out('cost $5 and $6, $x_i$')).toBe('<p>cost $5 and $6, <code class="md-math">x_i</code></p>');
    });
    it('no HTML of a document runs or gets an address of its own', () => {
      const d = html('<img src=x onerror=alert(1)> <script>x</script> [a](javascript:alert(1)) <a id="f-1"></a>b<br>c');
      expect(d.querySelectorAll('img,script').length).toBe(0);
      expect(d.querySelector('a').hasAttribute('href')).toBe(false);
      expect(d.querySelector('[data-anchor]').dataset.anchor).toBe('f-1');
      expect(d.querySelectorAll('br').length).toBe(1);
    });
  });

  /** Closes a large view and waits until it is gone: the browser says "close" a moment later. @param {HTMLDialogElement} dialog */
  const closed = (dialog) => new Promise((resolve) => { dialog.addEventListener('close', resolve, { once: true }); dialog.close(); });

  describe('docs.figure', () => {
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20" viewBox="0 0 40 20"><script>window.top.__ran=1</script><rect width="40" height="20" onload="window.top.__ran=1"/></svg>';
    it('a picture alone in its paragraph is a figure, an italic paragraph after it is its caption', () => {
      const seen = /** @type {any[]} */ ([]);
      const image = (/** @type {string} */ src, /** @type {string} */ alt, /** @type {Node[]} */ cap) => { seen.push([src, alt, cap.map((n) => n.textContent).join('')]); return document.createElement('figure'); };
      const d = html('![a car](../f/x.svg)\n\n*Look at **this**.*\n\nText\n\n![b](y.png)\n\n*one* and *two*\n\ninside ![c](z.png) text', { image });
      expect(seen).toEqual([['../f/x.svg', 'a car', 'Look at this.'], ['y.png', 'b', '']]);
      expect([...d.children].map((x) => x.tagName).join()).toBe('FIGURE,P,FIGURE,P,P');
      expect(d.textContent).toContain('one and two');
    });
    it('shows the picture without running it, opens it large, and names what is missing', async () => {
      const F = await import(base + 'js/tabs/ext/docs_figure.js');
      const asked = /** @type {string[]} */ ([]);
      const card = F.figureCard('docs/f/x.svg', 'a car', [], 2, async (/** @type {string} */ p) => { asked.push(p); return { type: 'svg', data: btoa(svg) }; });
      document.body.append(card.el);
      try {
        await card.draw();
        await card.draw();                                              // another theme: no second request
        expect(asked).toEqual(['docs/f/x.svg']);
        expect(card.el.querySelectorAll('svg, script').length).toBe(0);
        expect(card.el.querySelector('img').naturalWidth).toBe(40);
        expect(card.el.querySelector('figcaption').textContent).toBe('Figure 2 a car');
        card.el.querySelector('button').click();
        const large = /** @type {HTMLDialogElement} */ (document.querySelector('dialog.diagram-large'));
        expect(large.textContent).toContain('Save as PNG');
        await closed(large);
        expect(/** @type {any} */ (window.top).__ran).toBe(undefined);
      } finally { card.free(); card.el.remove(); }
      const gone = F.figureCard('docs/f/none.svg', 'x', [], 1, async () => { throw new Error('picture not found'); });
      await gone.draw();
      expect(gone.el.textContent).toContain('docs/f/none.svg cannot be shown: picture not found');
      expect(gone.el.querySelector('button').disabled).toBe(true);
    });
    it('a second drawing while the first still loads is no error', async () => {
      const F = await import(base + 'js/tabs/ext/docs_figure.js');
      const card = F.figureCard('docs/f/x.svg', 'a car', [], 1, async () => ({ type: 'svg', data: btoa(svg) }));
      document.body.append(card.el);
      try {
        const first = card.draw();
        await new Promise((r) => setTimeout(r, 0));
        await Promise.all([first, card.draw(), card.draw()]);
        expect(card.el.querySelector('.docs-figure-missing')).toBe(null);
        expect(card.el.querySelector('img').naturalWidth).toBe(40);
      } finally { card.free(); card.el.remove(); }
    });
    it('the theme goes into an svg, other types are refused', async () => {
      const F = await import(base + 'js/tabs/ext/docs_figure.js');
      expect((await F.pictureBlob({ type: 'svg', data: btoa(svg) }, 'light').text()).startsWith('<svg data-theme="light" xmlns')).toBe(true);
      expect(() => F.pictureBlob({ type: 'html', data: '' }, 'light')).toThrow();
    });
    it('page width and text size: odd values fall back, the right end is the whole width', async () => {
      const P = await import(base + 'js/tabs/ext/docs_reading.js');
      expect(P.readChoice('{"width":900,"size":18}')).toEqual({ width: 900, size: 18 });
      for (const odd of [null, 'x', '{"width":5,"size":"big"}', '7']) expect(P.readChoice(odd)).toEqual({ width: P.WIDTH.max, size: 15.5 });
      const kept = localStorage.getItem('gtwb.docs.reading.1');
      const frame = document.createElement('div');
      document.body.append(frame);
      try {
        localStorage.removeItem('gtwb.docs.reading.1');
        P.readingPanel(frame, () => {});
        const [width, size] = frame.querySelectorAll('input');
        width.value = '1000'; width.dispatchEvent(new Event('input'));
        size.value = '17'; size.dispatchEvent(new Event('input'));
        expect(frame.style.getPropertyValue('--docs-width')).toBe('1000px');
        expect(P.readChoice(localStorage.getItem('gtwb.docs.reading.1'))).toEqual({ width: 1000, size: 17 });
        frame.querySelector('button').click();
        expect(frame.style.getPropertyValue('--docs-width')).toBe('');
        expect(frame.style.getPropertyValue('--docs-size')).toBe('15.5px');
      } finally { frame.remove(); if (kept === null) localStorage.removeItem('gtwb.docs.reading.1'); else localStorage.setItem('gtwb.docs.reading.1', kept); }
    });
  });

  describe('docs.diagram', () => {
    it('draws a diagram, opens it large, and its labels run nothing', async () => {
      const D = await import(base + 'js/components/diagram.js');
      const card = D.diagramCard('flowchart LR\n A["one<br/>two <img src=x onerror=window.__ran=1>"] --> B\n click A "javascript:window.__ran=1"', () => {});
      document.body.append(card.el);
      try {
        await card.draw();
        expect(card.el.querySelectorAll('.diagram-view svg .node').length).toBe(2);
        expect(card.el.querySelectorAll('script, [onerror], a[href^="javascript"]').length).toBe(0);
        expect(/** @type {any} */ (window).__ran).toBe(undefined);
        card.el.querySelector('button').click();
        const large = /** @type {HTMLDialogElement} */ (document.querySelector('dialog.diagram-large'));
        expect(!!large.querySelector('svg')).toBe(true);
        await closed(large);
        expect(document.querySelector('dialog.diagram-large')).toBe(null);
      } finally { card.el.remove(); }
    });
    it('a chain too wide to read is laid out top down', async () => {
      const D = await import(base + 'js/components/diagram.js');
      const chain = `flowchart LR\n ${[...'ABCDEFGHIJKL'].map((c) => `${c}["a long label for ${c}"]`).join(' --> ')}`;
      const size = async (/** @type {number} */ w) => { const b = (await D.drawToFit(chain, w)).viewBox.baseVal; return b.width > b.height; };
      expect(await size(5000)).toBe(true);
      expect(await size(700)).toBe(false);
      expect(D.turned('graph TD\n A-->B')).toBe('graph LR\n A-->B');
      expect(D.turned('sequenceDiagram\n A->>B: x')).toBe('');
    });
    it('a diagram that cannot be drawn shows its source and the reason, and the next one still draws', async () => {
      const D = await import(base + 'js/components/diagram.js');
      const bad = D.diagramCard('flowchart LR\n A[[[ -->', () => {});
      const good = D.diagramCard('flowchart LR\n A --> B', () => {});
      document.body.append(bad.el, good.el);
      try {
        await Promise.all([bad.draw(), good.draw()]);
        expect(bad.el.querySelector('pre').hidden).toBe(false);
        expect(bad.el.textContent.includes('shown as source')).toBe(true);
        expect(good.el.querySelectorAll('.diagram-view svg').length).toBe(1);
      } finally { bad.el.remove(); good.el.remove(); }
    });
  });

  describe('docs.page', () => {
    /** @param {string} md @param {any} [keep] */
    const page = async (md, keep = { state: '', text: '' }) => {
      const P = await import(base + 'js/tabs/ext/docs_page.js');
      const el = html(md);
      return { el, P, tools: P.dressPage(el, keep) };
    };
    const entry = (/** @type {number} */ i, /** @type {string} */ state) => `### D${i} Name ${i}\n${state ? `- **State:** ${state}\n` : ''}- **Why:** reason ${i}\n`;
    it('a table sorts by number and text, a third click gives the order of the file, empty cells stay last', async () => {
      const { el } = await page('| N | T |\n|---|---|\n| 10 | b |\n| 9 | a10 |\n| | a9 |\n| 1,000 | c |');
      const col = (/** @type {number} */ i) => [...el.querySelectorAll('tbody tr')].map((r) => r.children[i].textContent);
      const [n, t] = el.querySelectorAll('.docs-sort');
      n.click();
      expect(col(0)).toEqual(['9', '10', '1,000', '']);
      n.click();
      expect(col(0)).toEqual(['1,000', '10', '9', '']);
      n.click();
      expect(col(0)).toEqual(['10', '9', '', '1,000']);
      t.click();
      expect(col(1)).toEqual(['a9', 'a10', 'b', 'c']);
      expect(el.querySelectorAll('[aria-sort]').length).toBe(1);
    });
    it('a long table filters by every word', async () => {
      const { el } = await page(`| A | State |\n|---|---|\n${Array.from({ length: 12 }, (_, i) => `| row ${i} | ${i ? 'open' : 'ready to run'} |`).join('\n')}`);
      const f = el.querySelector('input');
      f.value = 'row ready';
      f.dispatchEvent(new Event('input'));
      expect([...el.querySelectorAll('tbody tr')].filter((r) => !r.hidden).length).toBe(1);
      expect(el.querySelector('.docs-table-tools span').textContent).toBe('1 of 12 rows');
      expect(el.querySelectorAll('.docs-chip.ready').length).toBe(1);
    });
    it('entries become cards with a state; no state counts as open, an unknown one is shown', async () => {
      const keep = { state: '', text: '' };
      const { el, tools } = await page(`## Data\n${[1, 2, 3, 4].map((i) => entry(i, 'open')).join('')}${entry(5, '')}${entry(6, 'confirmed 2027-01-02')}## Other\n${entry(7, 'odd')}`, keep);
      const picks = [...el.querySelectorAll('.docs-pick')];
      expect(picks.map((b) => b.textContent)).toEqual(['All 7', 'Open 5', 'Confirmed 1', 'Odd 1']);
      expect(el.querySelectorAll('.docs-chip.found').length).toBe(1);
      picks[2].click();
      const seen = () => [...el.querySelectorAll('.docs-card')].filter((c) => !c.hidden).map((c) => c.querySelector('h3').textContent);
      expect(seen()).toEqual(['D6 Name 6']);
      expect(keep.state).toBe('confirmed');
      tools.reveal(el.querySelector('[data-anchor="d1-name-1"]'));                 // a link into a filtered card shows it
      expect(seen().length).toBe(7);
      tools.foldAll(true);
      expect(el.querySelectorAll('.folded').length).toBe(2);
      tools.reveal(el.querySelector('[data-anchor="d1-name-1"]'));
      expect(el.querySelectorAll('.folded').length).toBe(1);
    });
    it('a few entries, or lists without labels, stay a text', async () => {
      const { el } = await page(`${entry(1, 'open')}### Two\n- plain\n`);
      expect(el.querySelectorAll('.docs-card').length).toBe(0);
      expect(el.querySelectorAll('li').length).toBe(3);
    });
    it('marks words without changing the page', async () => {
      const { el, P } = await page('Lidar *points* and lidar time. `LIDAR`');
      const before = el.innerHTML;
      expect(P.markWords(el, ['lidar', 'x']).map(String)).toEqual(['Lidar', 'lidar', 'LIDAR']);
      expect(el.innerHTML).toBe(before);
      expect(P.markWords(el, []).length).toBe(0);
    });
  });

  describe('docs.references', () => {
    it('ids lead to their page only when known; not inside other words, dates or numbers', () => {
      const know = (/** @type {string} */ id) => ({ 'F-98': 'f.md#f-98', D3: 'c.md#d3' })[id];
      expect(L.splitIds('see F-98, D3 and D4', know)).toEqual(['see ', { id: 'F-98', doc: 'f.md#f-98' }, ', ', { id: 'D3', doc: 'c.md#d3' }, ' and D4']);
      expect(L.splitIds('UTF-98 F-981 xF-98 a/D3 D3.5 F-98-b', know)).toEqual(['UTF-98 F-981 xF-98 a/D3 D3.5 F-98-b']);
    });
    it('own ids come from headings, not from code', () => {
      expect([...L.ownIds('### D3 Crowded frames\n```\n### D4 no\n```\n## Data\n### FP-1: x', M.slugOf)]).toEqual([['D3', 'd3-crowded-frames'], ['FP-1', 'fp-1-x']]);
    });
    it('diagrams are named by the heading above; long titles are cut for the list only', () => {
      expect(L.diagramNames('```mermaid\nx\n```\n## A `b`\n```sh\n## no\n```\n```mermaid\ny\n```')).toEqual(['', 'A b']);
      expect(L.shortTitle('02 Configuration reference: a_very_long_model_name')).toBe('02 Configuration reference');
      expect(L.shortTitle('Short: title')).toBe('Short: title');
    });
    it('states', () => {
      expect(['ready to run', 'prompt ready, not built', 'confirmed', 'fixed', 'strange'].map(L.stateTone)).toEqual(['ready', 'wait', 'found', 'good', 'plain']);
    });
    it('the preview shows a section, a row of a register, and says when a section is gone', async () => {
      const K = await import(base + 'js/tabs/ext/docs_peek.js');
      const doc = '# T\nintro\n## S\ntext [l](x.md)\n```mermaid\nx\n```\n## R\n| ID | Cat | Title | Status |\n|---|---|---|---|\n| F-98 | BUG | Box limit | Confirmed |';
      const text = (/** @type {any} */ x) => x.body.map((/** @type {Node} */ n) => n.textContent).join('|');
      expect([K.excerpt(doc, 's').title, text(K.excerpt(doc, 's'))]).toEqual(['S', 'text l']);
      expect([K.excerpt(doc, 'f-98').title, text(K.excerpt(doc, 'f-98'))]).toEqual(['F-98 Box limit', 'CatBUGStatusConfirmed']);
      expect([K.excerpt(doc, 'gone').title, K.excerpt(doc, 'gone').missing]).toEqual(['T', true]);
    });
    it('GitHub notes', () => {
      expect(out('> [!WARNING]\n> careful')).toBe('<blockquote class="md-note warning"><b>Warning</b><p>careful</p></blockquote>');
    });
  });

  describe('docs.position', () => {
    it('folders above a page and the pages beside it', () => {
      expect(L.crumbs('docs/ground_truth/a.md')).toEqual(['Docs', 'Ground truth']);
      expect(L.crumbs('README.md')).toEqual(['Workspace']);
      const t = L.tree(['d/README.md', 'd/a.md', 'd/b.md', 'x.md'].map((path) => ({ path, title: path, modified: 0 })));
      const at = (/** @type {string} */ p) => { const n = L.neighbours(t, p); return [n.before?.path || null, n.after?.path || null]; };
      expect(at('d/a.md')).toEqual(['d/README.md', 'd/b.md']);
      expect(at('d/README.md')).toEqual([null, 'd/a.md']);
      expect(at('x.md')).toEqual([null, null]);
      expect(at('no/such.md')).toEqual([null, null]);
    });
  });

  describe('markdown.blocks', () => {
    it('headings get the anchors GitHub gives them', () => {
      const r = M.renderMarkdown('# A & b: `c_d` (1)\n## Same\n## Same ##\n```\n# no\n```');
      expect(r.headings.map((/** @type {any} */ x) => `${x.level}${x.slug}`)).toEqual(['1a--b-c_d-1', '2same', '2same-1']);
    });
    it('tables: bars in cells, alignment, missing cells', () => {
      const d = html('| a | b |\n|---|--:|\n| x \\| y | `1` |\n| z |\n\nafter');
      expect([...d.querySelectorAll('td')].map((c) => c.textContent)).toEqual(['x | y', '1', 'z', '']);
      expect(/** @type {HTMLElement} */ (d.querySelector('td:nth-child(2)')).style.textAlign).toBe('right');
      expect(d.querySelector('p').textContent).toBe('after');
    });
    it('lists: nested, numbered from any number, tasks, code inside, continued lines', () => {
      expect(out('- a\n  more\n  - b\n- c\n\ntext')).toBe('<ul><li>a\nmore<ul><li>b</li></ul></li><li>c</li></ul><p>text</p>');
      expect(out('3. a\n4. b')).toBe('<ol start="3"><li>a</li><li>b</li></ol>');
      expect(html('- [x] a\n- [ ] b').querySelectorAll('input:checked').length).toBe(1);
      expect(html('1. a\n   ```sh\n   x\n     y\n   ```\n2. b').querySelector('pre').textContent).toBe('x\n  y');
      expect(html('1. a\n\n   b\n\n2. c').querySelectorAll('ol').length).toBe(1);
    });
    it('code keeps its text and language; an open block ends with the document', () => {
      const got = /** @type {any[]} */ ([]);
      html('```SH\na **b**\n\n| c |\n```\n~~~\n```\n', { code: (/** @type {string} */ t, /** @type {string} */ l) => { got.push([t, l]); return document.createElement('pre'); } });
      expect(got).toEqual([['a **b**\n\n| c |', 'sh'], ['```\n', '']]);
    });
    it('quotes, rules, front matter, formulas', () => {
      expect(out('---\na: 1\n---\n> q\nlazy\n\n---\n$$ x $$')).toBe('<blockquote><p>q\nlazy</p></blockquote><hr><pre class="md-math">x</pre>');
    });
    it('never hangs on odd input', () => {
      const t = performance.now();
      for (const s of ['*'.repeat(3000), '['.repeat(3000), '> '.repeat(500), '`'.repeat(3001), '_a'.repeat(2000), '**a '.repeat(1000), '|'.repeat(2000), '- '.repeat(500), '$a'.repeat(2000)]) html(s);
      expect(performance.now() - t < 3000).toBe(true);
    });
  });

  describe('docs.logic', () => {
    const known = new Set(['README.md', 'docs/a.md', 'docs/x/README.md', 'docs/x/b c.md']);
    it('links between documents', () => {
      const to = (/** @type {string} */ h) => { const r = L.resolveLink('docs/x/README.md', h, known); return `${r.kind} ${r.target}`; };
      expect([to('../a.md#s'), to('b%20c.md'), to('#top'), to('../x/'), to('../../README.md'), to('/docs/a.md')]).toEqual(
        ['doc docs/a.md#s', 'doc docs/x/b c.md', 'doc docs/x/README.md#top', 'doc docs/x/README.md', 'doc README.md', 'doc docs/a.md']);
      expect([to('https://e.org'), to('../../run.py'), to('../../../out.md'), to('javascript:x'), to('//e.org')].map((x) => x.split(' ')[0])).toEqual(['web', 'file', 'file', 'file', 'file']);
    });
    it('the tree puts the README of a folder first', () => {
      const t = L.tree(['docs/a.md', 'docs/README.md', 'docs/x/b.md'].map((path) => ({ path, title: path, modified: 0 })));
      expect(t.folders[0].docs.map((/** @type {any} */ d) => d.path)).toEqual(['docs/README.md', 'docs/a.md']);
      expect(t.folders[0].folders[0].path).toBe('docs/x');
    });
  });

  describe('docs.tab', () => {
    it('a page of the URL waits for the list, so its links work; Back returns to the page before', async () => {
      const T = await import(base + 'js/tabs/ext/docs.js');
      const store = S.createStore();
      store.set({ tab: 'docs', doc: 'docs/a.md' });
      /** @type {(v: any) => void} */ let list = () => {};
      const asked = /** @type {string[]} */ ([]);
      const text = /** @type {any} */ ({ 'docs/a.md': '# A\n[to b](b.md#s) [code](x.py)', 'docs/b.md': '# B\n## S\ntext' });
      const client = { _send: async (/** @type {string} */ _m, /** @type {string} */ p, /** @type {any} */ q) => {
        if (p === '/api/x/docs') return new Promise((r) => { list = r; });
        asked.push(q.path);
        return { path: q.path, title: q.path, modified: 0, text: text[q.path] };
      } };
      const root = document.createElement('div'), ts = {};
      document.body.append(root);
      const tick = () => new Promise((r) => setTimeout(r, 10));
      const tab = T.mount(root, { store, client, tabState: () => ts });
      try {
        store.set({ doc: 'docs/a.md#x' });
        await tick();
        expect(asked).toEqual([]);
        list({ documents: ['docs/a.md', 'docs/b.md'].map((path) => ({ path, title: path, modified: 0 })) });
        await tick();
        const link = /** @type {HTMLElement} */ (root.querySelector('article a'));
        expect(root.querySelectorAll('article p a').length).toBe(1);
        expect(root.querySelector('.docs-next')?.textContent).toBe('Nextdocs/b.md');
        link.click();
        await tick();
        expect(store.getState().doc).toBe('docs/b.md#s');
        expect(root.querySelector('h1').textContent).toBe('B');
        store.set({ doc: 'docs/a.md' });
        await tick();
        expect(root.querySelector('h1').textContent).toBe('A');
        store.set({ doc: '' });
        expect(root.querySelector('h1').textContent).toBe('Documents');
      } finally { tab.unmount(); root.remove(); }
    });
  });

  describe('docs.url', () => {
    it('the open document is in the address of this tab only', () => {
      const s = { ...S.initialState(), tab: 'docs', doc: 'docs/a.md#s' };
      const u = R.buildHash(s);
      expect(R.parseHash(u, ['docs', 'overview'], 'overview').patch.doc).toBe('docs/a.md#s');
      expect(R.buildHash(s, 'overview').includes('doc=')).toBe(false);
      expect(R.parseHash('#/docs', ['docs'], 'docs').patch.doc).toBe('');
      expect('doc' in R.parseHash('#/overview', ['docs', 'overview'], 'overview').patch).toBe(false);
    });
  });
}
