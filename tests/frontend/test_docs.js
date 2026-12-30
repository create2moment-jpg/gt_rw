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

  const KEYS = ['gtwb.docs.reading.1', 'gtwb.docs.reading.2', 'gtwb.docs.wide', 'gtwb.docs.recent.1'];
  /** Runs with nothing kept in this browser and puts back what was there. @param {() => Promise<void>} run */
  const kept = async (run) => {
    const was = KEYS.map((k) => localStorage.getItem(k));
    for (const k of KEYS) localStorage.removeItem(k);
    try { await run(); } finally { KEYS.forEach((k, i) => { const v = was[i]; if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); }); }
  };
  /** Contrast of two "#rrggbb" colours (WCAG). @param {string} a @param {string} b */
  const contrast = (a, b) => {
    const [x, y] = [a, b].map((c) => { const [r, g, l] = [1, 3, 5].map((i) => { const v = parseInt(c.trim().slice(i, i + 2), 16) / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * l; });
    return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
  };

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
    it('reading choice: odd values fall back, the choice of an older version is taken over', async () => {
      const P = await import(base + 'js/tabs/ext/docs_reading.js');
      const normal = { width: 1200, size: 16, face: 'sans', theme: 'auto', index: true, outline: true };
      for (const odd of [null, 'x', '7', '{"width":5,"size":"big","face":"toString","theme":3,"index":"no"}']) expect(P.readChoice(odd)).toEqual(normal);
      expect(P.readChoice('{"width":0,"size":18,"face":"serif","theme":"paper","index":false}')).toEqual({ width: 0, size: 18, face: 'serif', theme: 'paper', index: false, outline: true });
      expect(P.readChoice(null, { reading: '{"width":2400,"size":17}', wide: '1' })).toEqual({ ...normal, width: 0, size: 17, index: false, outline: false });
      expect(P.readChoice(null, { reading: '{"width":900,"size":15}' })).toEqual({ ...normal, width: 900, size: 15 });
    });
    it('width, text, theme and lists change the tab, are remembered, and leave the workbench alone', async () => kept(async () => {
      const P = await import(base + 'js/tabs/ext/docs_reading.js');
      const { injectDocsStyles } = await import(base + 'js/tabs/ext/docs_style.js');
      injectDocsStyles();
      const frame = document.createElement('div');
      frame.className = 'docs';
      frame.style.width = '1400px';                // the lists stand beside the page
      document.body.append(frame);
      let recoloured = 0, held = 0;
      const r = P.readingControls(frame, { around: (/** @type {() => void} */ f) => { held++; f(); }, recolour: () => { recoloured++; } });
      frame.append(...r.controls);
      try {
        const theme = document.documentElement.dataset.theme;
        const width = frame.querySelector('.docs-width input');
        width.value = '1000'; width.dispatchEvent(new Event('input'));
        expect(frame.style.getPropertyValue('--docs-width')).toBe('1000px');
        /** @type {HTMLElement} */ ([...frame.querySelectorAll('.btn')].find((b) => b.textContent === 'Full')).click();
        expect(frame.style.getPropertyValue('--docs-width')).toBe('none');
        frame.querySelector('[data-key="serif"]').click();
        expect(frame.dataset.face).toBe('serif');
        for (const [key, scheme] of [['paper', 'light'], ['night', 'dark'], ['white', 'light'], ['grey', 'dark']]) {
          /** @type {HTMLElement} */ (frame.querySelector(`[data-key="${key}"]`)).click();
          const css = getComputedStyle(frame);
          expect(css.colorScheme).toBe(scheme);
          for (const name of ['--text', '--text-dim', '--accent', '--ok', '--warn', '--err']) expect(contrast(css.getPropertyValue(name), css.getPropertyValue('--bg')) >= 4.5).toBe(true);
        }
        expect(recoloured).toBe(4);
        expect(held).toBe(7);
        expect(document.documentElement.dataset.theme).toBe(theme);
        expect(r.outline.hasAttribute('disabled')).toBe(true);
        r.page(true);
        expect(r.outline.hasAttribute('disabled')).toBe(false);
        r.index.click();
        expect(frame.classList.contains('no-index')).toBe(true);
        expect(P.readChoice(localStorage.getItem('gtwb.docs.reading.2'))).toEqual({ width: 0, size: 16, face: 'serif', theme: 'grey', index: false, outline: true });
      } finally { r.close(); frame.remove(); }
    }));
    it('a diagram and a picture take the colours of the place they stand in', async () => {
      const D = await import(base + 'js/components/diagram.js');
      const el = document.createElement('div');
      document.body.append(el);
      try {
        el.style.colorScheme = 'light';
        expect(D.isDark(el)).toBe(false);
        el.style.colorScheme = 'dark';
        expect(D.isDark(el)).toBe(true);
      } finally { el.remove(); }
      expect(D.isDark(document.createElement('i'))).toBe(document.documentElement.dataset.theme !== 'light');
    });
    it('colouring code never changes its text', async () => {
      const { colourCode } = await import(base + 'js/tabs/ext/docs_code.js');
      const draw = (/** @type {string} */ text, /** @type {string} */ lang) => { const el = document.createElement('code'); el.append(...colourCode(text, lang)); return el; };
      for (const [lang, text] of [['python', 'def f(x):  # say "hi"\n  return "a # b" + 3.5\n"""open'], ['sh', 'RUN=1 ./x.sh --all "$HOME" # go\necho \'a'], ['yaml', 'a: 1 # x\n- b.c: "t"'], ['json', '{"u": "http://x", "n": null}'], ['js', 'const a = `x`; // y'], ['sql', 'SELECT a FROM t -- c'], ['odd', '<b>']]) expect(draw(text, lang).textContent).toBe(text);
      const py = draw('x = "a # b"  # note', 'python');
      expect(py.querySelector('.code-string').textContent).toBe('"a # b"');
      expect(py.querySelector('.code-comment').textContent).toBe('# note');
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
    const docsOf = (/** @type {string[]} */ paths) => paths.map((path) => ({ path, title: path, modified: 0 }));
    it('every document stands on one shelf; the longest rule wins, "_" and the rest are working notes', () => {
      const on = (/** @type {string} */ p) => [L.shelfOf(p).title, ...L.shelfOf(p).groups].join('/');
      expect(on('docs/ground_truth/01_a.md')).toBe('How the GT model works');
      expect(on('docs/ground_truth/deep_dives/x.md')).toBe('How the GT model works/deep_dives');
      expect(on('docs/design_study/encoders/x.md')).toBe('How the GT model works/design_study/encoders');
      expect(on('docs/design_study/1v5r/x.md')).toBe('Online model (1v5r)/1v5r');
      expect(on('docs/improvement_plans/configs/1v5r_release/x.md')).toBe('Online model (1v5r)/1v5r_release');
      expect(on('docs/research/ROADMAP.md')).toBe('Improve the GT model');
      expect(on('features/remote_access.md')).toBe('Run on the machine');
      expect(on('docs/ground_truth/00_PLAN.md')).toBe('Working notes/ground_truth');
      expect(on('docs/improvement_plans/_template/x.md')).toBe('Working notes/improvement_plans/_template');
      expect(on('something/new.md')).toBe('Working notes/something');
      const paths = ['README.md', 'docs/a.md', 'docs/ground_truth/02_b.md', 'docs/ground_truth/README.md', 'docs/sensors/c.md', 'worklog/d.md'];
      const all = L.shelves(docsOf(paths));
      expect(all.flatMap(L.flat).map((/** @type {any} */ d) => d.path).sort()).toEqual([...paths].sort());
      expect(all[0].docs[0].path).toBe('docs/ground_truth/README.md');
    });
    it('where a page stands and the pages beside it, across the groups of a shelf', () => {
      expect(L.crumbs('docs/ground_truth/deep_dives/x.md')).toEqual(['How the GT model works', 'Deep dives']);
      const all = L.shelves(docsOf(['docs/ground_truth/01_a.md', 'docs/ground_truth/02_b.md', 'docs/sensors/c.md', 'worklog/d.md']));
      const near = (/** @type {string} */ p) => { const { before, after } = L.neighbours(all, p); return [before?.path, after?.path]; };
      expect(near('docs/ground_truth/02_b.md')).toEqual(['docs/ground_truth/01_a.md', 'docs/sensors/c.md']);
      expect(near('docs/sensors/c.md')).toEqual(['docs/ground_truth/02_b.md', undefined]);
      expect(near('nowhere.md')).toEqual([undefined, undefined]);
    });
    it('a file name leads to its page only when it can mean one page', () => {
      const known = new Set(['docs/gt/01_a.md', 'docs/gt/02_b.md', 'docs/on/01_a.md', 'docs/on/only.md', 'README.md', 'docs/on/README.md']);
      const to = (/** @type {string} */ s) => L.namedDoc('docs/gt/02_b.md', s, known);
      expect([to('01_a.md'), to('docs/on/01_a.md'), to('only.md')]).toEqual(['docs/gt/01_a.md', 'docs/on/01_a.md', 'docs/on/only.md']);
      expect([to('02_b.md'), to('nothing.md'), to('on/none.md'), to('model.py'), to('a b.md')]).toEqual(['', '', '', '', '']);
      expect(L.namedDoc('features/x.md', '01_a.md', known)).toBe('');
    });
    it('opening line, section numbers and page numbers', () => {
      expect(L.isOpening('A temporal, multimodal detector that is used to generate labels offline.')).toBe(true);
      for (const s of ['Too short.', 'Status: plan, written after the discovery phase and not yet reviewed by anyone.', 'Applies to (all models): every configuration that is listed in the table below here.', 'Updated 2026-12-30 after the first run over the whole dataset of the year.']) expect(L.isOpening(s)).toBe(false);
      expect(L.needsNumbers(['One', 'Two', 'Three'])).toBe(true);
      for (const t of [['One', 'Two'], ['1. One', 'Two', 'Three'], ['A', 'DC-5 Crowded', 'B'], ['Step 1', 'Step 2', 'Step 3']]) expect(L.needsNumbers(t)).toBe(false);
      expect(L.entryOf({ path: 'docs/x/01_a.md', title: '01 Architecture overview', modified: 0 })).toEqual({ no: '01', text: 'Architecture overview' });
      expect(L.entryOf({ path: 'docs/x/11_findings.md', title: 'Findings register', modified: 0 })).toEqual({ no: '11', text: 'Findings register' });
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
  });

  describe('docs.tab', () => {
    it('a page of the URL waits for the list, so its links work; Back returns to the page before', async () => kept(async () => {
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
      root.style.width = '1400px';                 // the lists stand beside the page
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
        store.set({ doc: 'docs/a.md' });
        await tick();
        const press = (/** @type {string} */ key, /** @type {any} */ more = {}) => { const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...more }); let out = false; const seen = () => { out = true; }; window.addEventListener('keydown', seen); (more.at || document.body).dispatchEvent(e); window.removeEventListener('keydown', seen); return out; };
        const frame = root.querySelector('.docs');
        expect(press('[')).toBe(false);                             // the decoder layer of the workbench stays as it is
        expect(frame.classList.contains('no-index')).toBe(true);
        press('/');
        expect(frame.classList.contains('no-index')).toBe(false);
        expect(press('[', { at: root.querySelector('input[type="search"]') })).toBe(true);
        expect(press('ArrowRight', { at: root.querySelector('.docs-width input') })).toBe(false);
        expect(press('t')).toBe(true);
      } finally { tab.unmount(); root.remove(); }
    }));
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
