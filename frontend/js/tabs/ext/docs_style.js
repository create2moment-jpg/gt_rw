// @ts-check
/** Styles of the Docs tab (docs.js), added to the page once. */
import { h } from '../../core/util.js';

const STYLE_ID = 'docs-styles';

export function injectDocsStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
.docs { display: grid; grid-template-columns: 270px minmax(0, 1fr); height: 100%; min-height: 0; container-type: inline-size; }
.docs-side { display: flex; flex-direction: column; min-height: 0; border-right: 0.5px solid var(--border); }
.docs-find { padding: 12px 12px 8px; }
.docs-find input { width: 100%; box-sizing: border-box; height: 30px; padding: 0 10px; border: 0.5px solid var(--border-strong); border-radius: var(--radius); background: var(--field); color: var(--text); font: inherit; }
.docs-list { flex: 1; min-height: 0; overflow: auto; padding: 0 8px 16px; font-size: var(--fs-md); }
.docs-list summary { padding: 5px 6px; border-radius: var(--radius-sm); cursor: pointer; font-weight: 600; }
.docs-list details details { margin-left: 10px; }
.docs-list details > .docs-item { margin-left: 14px; }
.docs-item { display: block; width: 100%; box-sizing: border-box; padding: 5px 8px; border: 0; border-radius: var(--radius-sm); background: none; color: var(--text); font: inherit; line-height: 1.35; text-align: left; text-decoration: none; cursor: pointer; overflow-wrap: anywhere; }
.docs-list details > .docs-item { width: calc(100% - 14px); }
.docs-item:hover, .docs-list summary:hover { background: var(--fill); }
.docs-item[aria-current] { background: var(--accent); color: var(--accent-ink); }
.docs-item small { display: block; color: var(--text-dim); font-size: var(--fs-sm); }
.docs-main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.docs-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 20px; border-bottom: 0.5px solid var(--border); }
.docs-bar a.btn { text-decoration: none; }
.docs-path { flex: 1; min-width: 120px; color: var(--text-dim); font-size: var(--fs-sm); overflow-wrap: anywhere; }
.docs-scroll { flex: 1; min-height: 0; overflow: auto; display: grid; grid-template-columns: minmax(0, 1fr) 210px; align-items: start; }
.docs-toc { position: sticky; top: 0; max-height: calc(100vh - 170px); overflow: auto; padding: 26px 12px 20px 0; font-size: var(--fs-sm); }
.docs-toc b { display: block; padding: 0 8px 4px; color: var(--text-dim); font-weight: 600; }
.docs-toc .docs-item { padding: 3px 8px; color: var(--text-dim); }
.docs-toc .docs-item.sub { padding-left: 20px; }
.docs-page { max-width: 860px; padding: 22px 36px 80px; font-size: 14.5px; line-height: 1.6; overflow-wrap: break-word; }
.docs-page h1 { margin: 0 0 14px; font-size: 26px; line-height: 1.2; letter-spacing: -.01em; }
.docs-page h2 { margin: 34px 0 10px; font-size: 19px; line-height: 1.3; }
.docs-page h3 { margin: 24px 0 8px; font-size: 16px; }
.docs-page h4, .docs-page h5, .docs-page h6 { margin: 18px 0 6px; font-size: 14.5px; }
.docs-page :is(h1, h2, h3, h4, h5, h6) { scroll-margin-top: 14px; outline: none; }
.docs-page p { margin: 0 0 12px; }
.docs-page ul, .docs-page ol { margin: 0 0 12px; padding-left: 24px; }
.docs-page li { margin: 3px 0; }
.docs-page li > ul, .docs-page li > ol { margin: 3px 0; }
.docs-page .md-task { list-style: none; margin-left: -20px; }
.docs-page .md-task input { margin: 0 8px 0 0; }
.docs-page a { color: var(--accent); text-decoration: none; }
.docs-page a:hover { text-decoration: underline; }
.docs-page a.docs-item { color: var(--text); text-decoration: none; }
.docs-page .md-file { border-bottom: 1px dotted var(--text-dim); }
.docs-page code { padding: 1px 5px; border-radius: 4px; background: var(--fill); font: 0.88em/1.5 var(--font-mono); }
.docs-page code.md-math, .docs-page pre.md-math { font-style: italic; }
.docs-page pre { margin: 0 0 14px; padding: 12px 14px; border-radius: var(--radius); background: var(--bg-2); font: 12.5px/1.55 var(--font-mono); overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.docs-page pre code { padding: 0; background: none; font: inherit; }
.docs-page blockquote { margin: 0 0 12px; padding: 2px 0 2px 14px; border-left: 3px solid var(--border-strong); color: var(--text-dim); }
.docs-page hr { margin: 26px 0; border: 0; border-top: 0.5px solid var(--border-strong); }
.docs-page .md-table { margin: 0 0 16px; overflow-x: auto; }
.docs-page table { border-collapse: collapse; font-size: 13.5px; line-height: 1.5; }
.docs-page th, .docs-page td { min-width: 60px; padding: 7px 12px 7px 0; border-bottom: 0.5px solid var(--border); text-align: left; vertical-align: top; }
.docs-page th { color: var(--text-dim); font-weight: 600; }
.docs-code { margin: 0 0 14px; border-radius: var(--radius); background: var(--bg-2); }
.docs-code pre { margin: 0; padding-top: 4px; background: none; }
.docs-code-bar { display: flex; align-items: center; justify-content: space-between; padding: 6px 8px 0 14px; color: var(--text-dim); font-size: var(--fs-sm); }
.docs-start { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; margin: 0 0 8px; }
.docs-start .docs-item { padding: 12px 14px; border-radius: var(--radius-lg); background: var(--bg-2); }
.docs-start .docs-item:hover { background: var(--bg-3); }
.docs-start b { display: block; margin-bottom: 2px; }
.docs :is(.docs-item, summary, a):focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
@container (max-width: 1050px) { .docs-scroll { grid-template-columns: minmax(0, 1fr); } .docs-toc { display: none; } }
@media (max-width: 760px) { .docs { grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(120px, 34%) minmax(0, 1fr); } .docs-side { border-right: 0; border-bottom: 0.5px solid var(--border); } .docs-page { padding: 16px 16px 60px; } }
`));
}
