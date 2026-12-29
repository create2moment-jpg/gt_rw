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
        large.close();
        await new Promise((r) => setTimeout(r, 50));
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
        expect(root.querySelector('.docs-next')?.getAttribute('title') || root.querySelector('.docs-next')?.textContent).toBe('Nextdocs/b.md');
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
