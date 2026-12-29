// @ts-check
/** Styles of the Docs tab (docs.js), added to the page once. */
import { h } from '../../core/util.js';

const STYLE_ID = 'docs-styles';

export function injectDocsStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
.docs { display: grid; grid-template-columns: 270px minmax(0, 1fr); height: 100%; min-height: 0; container-type: inline-size; }
.docs.wide { grid-template-columns: minmax(0, 1fr); }
.docs.wide .docs-side, .docs.wide .docs-toc { display: none; }
.docs.wide .docs-scroll { grid-template-columns: minmax(0, 1fr); }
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
.docs-item[aria-current] small { color: inherit; }
.docs-main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.docs-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 20px; border-bottom: 0.5px solid var(--border); }
.docs-bar a.btn { text-decoration: none; }
.docs-path { flex: 1; min-width: 120px; color: var(--text-dim); font-size: var(--fs-sm); overflow-wrap: anywhere; }
.docs-scroll { flex: 1; min-height: 0; overflow: auto; display: grid; grid-template-columns: minmax(0, 1fr) 230px; align-items: start; background: var(--bg); }
.docs-scroll.no-toc { grid-template-columns: minmax(0, 1fr); }
.docs-toc { position: sticky; top: 0; max-height: calc(100vh - 170px); overflow: auto; scrollbar-width: thin; padding: 40px 16px 20px 0; font-size: var(--fs-md); }
.docs-toc b { display: block; padding: 0 12px 6px; font-weight: 600; }
.docs-toc .docs-item { padding: 4px 12px; border-left: 2px solid var(--border); border-radius: 0; color: var(--text-dim); }
.docs-toc .docs-item.sub { padding-left: 26px; }
.docs-toc .docs-item:hover { color: var(--text); }
.docs-toc .docs-item[aria-current] { border-left-color: var(--accent); background: none; color: var(--accent); font-weight: 600; }
.docs-page { min-width: 0; padding: 36px 48px 80px; font-size: var(--docs-size, 15.5px); line-height: 1.65; overflow-wrap: break-word; }
.docs-scroll > .docs-page { width: 100%; max-width: var(--docs-width, none); margin-inline: auto; box-sizing: border-box; }
.docs-page :is(p, ul, ol) { max-width: 118ch; }
.docs-page strong { font-weight: 600; }
.docs [hidden], .docs-large [hidden] { display: none !important; }
.docs-head { margin: 0 0 30px; padding: 0 0 22px; border-bottom: 1px solid var(--border); }
.docs-facts { color: var(--text-dim); font-size: 13px; }
.docs-found { display: inline-flex; align-items: center; gap: 6px; color: var(--text-dim); font-size: var(--fs-sm); font-variant-numeric: tabular-nums; }
.docs-found:empty { display: none; }
::highlight(docs-hit) { background-color: color-mix(in srgb, var(--warn) 38%, transparent); }
::highlight(docs-hit-now) { background-color: var(--warn); color: #000; }
.docs-flash { animation: docs-flash 1.6s ease-out; border-radius: 6px; }
@keyframes docs-flash { from { background: color-mix(in srgb, var(--accent) 35%, transparent); } }
@media (prefers-reduced-motion: reduce) { .docs-flash { animation-duration: .01s; } }
.docs-page h1 { margin: 0 0 10px; font-size: 34px; font-weight: 700; line-height: 1.15; letter-spacing: -.022em; text-wrap: balance; }
.docs-page h2 { margin: 52px 0 14px; font-size: 24px; font-weight: 650; line-height: 1.25; letter-spacing: -.015em; }
.docs-page h3 { margin: 34px 0 10px; font-size: 18.5px; font-weight: 650; line-height: 1.3; letter-spacing: -.01em; }
.docs-page :is(h4, h5, h6) { margin: 24px 0 8px; font-size: 15.5px; font-weight: 650; }
.docs-page :is(h1, h2, h3, h4, h5, h6) { scroll-margin-top: 20px; outline: none; }
.docs-page :is(h1, h2, h3, h4) code { padding: 0; background: none; font-size: .9em; font-weight: inherit; }
.docs-page p { margin: 0 0 14px; }
.docs-page ul, .docs-page ol { margin: 0 0 16px; padding-left: 24px; }
.docs-page li { margin: 5px 0; }
.docs-page li::marker { color: var(--text-dim); }
.docs-page li > ul, .docs-page li > ol { margin: 5px 0; }
.docs-page .md-task { list-style: none; margin-left: -20px; }
.docs-page .md-task input { margin: 0 8px 0 0; }
.docs-page a { color: var(--accent); text-decoration: none; }
.docs-page a:hover { text-decoration: underline; text-underline-offset: 3px; }
.docs-page a.docs-item { color: var(--text); text-decoration: none; }
.docs-page .md-file { border-bottom: 1px dotted var(--text-dim); }
.docs-page code { padding: 2px 5px; border-radius: 5px; background: var(--fill); font: 0.86em/1.5 var(--font-mono); overflow-wrap: anywhere; }
.docs-page code.md-math, .docs-page pre.md-math { font-style: italic; }
.docs-page pre { margin: 0 0 20px; padding: 14px 18px; border-radius: 12px; background: var(--bg-1); font: 13px/1.6 var(--font-mono); overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.docs-page pre code { padding: 0; background: none; font: inherit; }
.docs-page blockquote { margin: 0 0 20px; padding: 14px 18px; border-radius: 12px; background: color-mix(in srgb, var(--accent) 10%, transparent); }
.docs-page :is(.warning, .caution).md-note { background: color-mix(in srgb, var(--warn) 14%, transparent); }
.md-note > b { display: block; margin-bottom: 4px; }
.docs-page blockquote > :last-child { margin-bottom: 0; }
.docs-page hr { margin: 40px 0; border: 0; border-top: 1px solid var(--border); }
.docs-page .md-table { margin: 0 0 24px; border: 1px solid var(--border); border-radius: 12px; overflow: clip; }
.docs-page .md-table.scrolls { overflow-x: auto; }
.docs-page .md-table:not(.scrolls) thead th { position: sticky; top: 0; z-index: 1; }
.docs-page .wide table { font-size: 13px; }
.docs-page .wide :is(th, td) { min-width: 56px; padding: 8px 10px; }
.docs-page .wide th { white-space: normal; vertical-align: bottom; }
.docs-table-tools { display: flex; align-items: center; gap: 10px; margin: 0 0 8px; color: var(--text-dim); font-size: 13px; }
.docs-table-tools .grow { flex: 1; }
.docs-table-tools input, .docs-filter input { width: 240px; height: 30px; box-sizing: border-box; padding: 0 10px; border: 0.5px solid var(--border-strong); border-radius: 8px; background: var(--field); color: var(--text); font: inherit; font-size: 13px; }
.docs-sort { padding: 0; border: 0; background: none; color: inherit; font: inherit; text-align: inherit; cursor: pointer; }
.docs-sort::after { content: '↕'; margin-left: 5px; opacity: 0; font-size: .85em; }
.docs-sort:hover::after, .docs-sort:focus-visible::after { opacity: .5; }
[aria-sort="ascending"] .docs-sort::after { content: '↑'; opacity: 1; }
[aria-sort="descending"] .docs-sort::after { content: '↓'; opacity: 1; }
.docs-chip { display: inline-block; padding: 2px 9px; border-radius: 99px; background: var(--fill); color: var(--text); font-size: 12px; font-weight: 600; line-height: 1.5; white-space: nowrap; }
.docs-chip.ready { background: color-mix(in srgb, var(--accent) 24%, transparent); }
.docs-chip.good { background: color-mix(in srgb, var(--ok) 26%, transparent); }
.docs-chip.found { background: color-mix(in srgb, var(--err) 26%, transparent); }
.docs-chip.wait { color: var(--text-dim); }
.docs-ref { padding: 1px 4px; border-radius: 6px; background: color-mix(in srgb, var(--accent) 14%, transparent); font-size: .92em; white-space: nowrap; }
.docs-filter { position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 40px 0 -20px; padding: 10px 0; background: var(--bg); color: var(--text-dim); font-size: 13px; }
.docs-pick { padding: 5px 13px; border: 0; border-radius: 99px; background: var(--fill); color: var(--text); font: inherit; font-weight: 600; cursor: pointer; }
.docs-pick[aria-pressed="true"] { background: var(--accent); color: var(--accent-ink); }
.docs-filter input { margin-left: 8px; }
.docs-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 420px), 1fr)); gap: 16px; margin: 0 0 16px; }
.docs-card { position: relative; padding: 18px 20px 6px; border: 1px solid var(--border); border-radius: 14px; background: var(--bg-1); }
.docs-page .docs-card h3 { margin: 0 0 12px; padding-right: 84px; font-size: 16.5px; scroll-margin-top: 70px; }
.docs-card > .docs-chip { position: absolute; top: 18px; right: 18px; }
.docs-page dl { margin: 0; }
.docs-page dl > div { display: grid; grid-template-columns: 62px minmax(0, 1fr); gap: 10px; margin: 0 0 9px; }
.docs-page dt { color: var(--text-dim); font-size: 12.5px; font-weight: 600; line-height: 22px; overflow-wrap: anywhere; }
.docs-page dd { margin: 0; font-size: 14.5px; line-height: 1.55; }
.docs-section > h2 { position: relative; }
.docs-fold { position: absolute; left: -30px; top: .1em; width: 24px; height: 1.1em; padding: 0; border: 0; border-radius: 6px; background: none; color: var(--text-dim); font: inherit; font-size: 1em; cursor: pointer; opacity: 0; }
.docs-fold::before { content: '⌄'; display: block; font-size: .8em; line-height: 1; }
.docs-section > h2:hover .docs-fold, .docs-fold:focus-visible, .folded .docs-fold { opacity: 1; }
.folded .docs-fold::before { transform: rotate(-90deg); }
.docs-section.folded > :not(h2) { display: none; }
.docs-section.folded > h2 { margin: 18px 0; color: var(--text-dim); }
.docs-peek.docs-page { position: fixed; z-index: 1000; width: min(460px, 92vw); max-height: 340px; box-sizing: border-box; overflow: hidden; padding: 16px 18px; border-radius: 14px; background: var(--bg-2); color: var(--text); box-shadow: var(--shadow); font-size: 13.5px; line-height: 1.5; pointer-events: none; }
.docs-peek > b { display: block; margin-bottom: 8px; font-size: 14.5px; }
.docs-peek > small { display: block; margin-top: 8px; color: var(--text-dim); overflow-wrap: anywhere; }
.docs-peek dd { font-size: 13.5px; }
.docs-large > .docs-page { flex: 1; min-height: 0; padding: 20px 28px; overflow: auto; }
.docs-page table { width: 100%; border-collapse: collapse; font-size: 14px; line-height: 1.5; }
.docs-page th, .docs-page td { min-width: 72px; padding: 10px 16px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
.docs-page th { background: var(--bg-1); font-weight: 600; white-space: nowrap; }
.docs-page tbody tr:last-child td { border-bottom: 0; }
.docs-page tbody tr:hover { background: var(--fill); }
.docs-code, .docs-diagram { margin: 0 0 24px; border: 1px solid var(--border); border-radius: 12px; background: var(--bg-1); overflow: hidden; }
.docs-code pre, .docs-diagram pre { margin: 0; padding-top: 6px; background: none; }
.docs-code-bar { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 8px 10px 4px 18px; color: var(--text-dim); font-size: 12.5px; }
.docs-code-bar .grow, .diagram-tools .grow { flex: 1; }
.docs-diagram { background: var(--bg); }
.diagram-view { padding: 14px 20px 24px; text-align: center; overflow-x: auto; }
.diagram-view svg { display: inline-block; height: auto; }
:is(.diagram-view, .diagram-stage) svg :is(.node rect, .cluster rect, rect.actor, rect.note) { rx: 8px; ry: 8px; }
.docs-diagram p, .diagram-large p { margin: 0; }
.diagram-wait { padding: 50px 0; color: var(--text-dim); }
.diagram-large { width: 100vw; height: 100vh; max-width: none; max-height: none; box-sizing: border-box; padding: 0; border: 0; background: var(--bg); color: var(--text); }
.diagram-large[open] { display: flex; flex-direction: column; }
.diagram-tools { display: flex; align-items: center; gap: 8px; padding: 10px 16px; border-bottom: 1px solid var(--border); }
.diagram-level { min-width: 48px; text-align: center; font-variant-numeric: tabular-nums; }
.diagram-stage { flex: 1; min-height: 0; display: flex; padding: 24px; overflow: auto; cursor: grab; outline-offset: -3px; user-select: none; }
.diagram-stage:active { cursor: grabbing; }
.diagram-stage svg { flex: none; margin: auto; }
.docs-figure { margin: 8px 0 30px; }
.docs-figure-open { display: block; width: 100%; padding: 0; border: 0; background: none; text-align: left; cursor: zoom-in; }
.docs-figure-open:disabled { cursor: default; }
.docs-figure img { display: inline-block; width: 100%; height: auto; box-sizing: border-box; border: 1px solid var(--border); border-radius: 16px; }
.docs-figure figcaption { margin-top: 10px; color: var(--text-dim); font-size: .9em; line-height: 1.5; }
.docs-figure figcaption b { margin-right: 6px; color: var(--text); }
.docs-figure-missing { display: block; padding: 18px; border: 1px dashed var(--border-strong); border-radius: 12px; color: var(--text-dim); font-size: 14px; text-align: left; }
.diagram-stage img { flex: none; margin: auto; }
.docs-reading { position: fixed; z-index: 1000; width: 300px; box-sizing: border-box; margin: 0; padding: 16px 18px; border: 0.5px solid var(--border-strong); border-radius: 14px; background: var(--bg-2); color: var(--text); box-shadow: 0 12px 40px rgb(0 0 0 / .35); font-size: 13.5px; }
.docs-reading label { display: grid; grid-template-columns: 1fr auto; gap: 6px; margin-bottom: 14px; }
.docs-reading input { grid-column: 1 / -1; width: 100%; margin: 0; accent-color: var(--accent); }
.docs-reading output { color: var(--text-dim); font-variant-numeric: tabular-nums; }
.docs-steps { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 60px; }
.docs-steps .docs-item { padding: 14px 18px; border: 1px solid var(--border); border-radius: 12px; font-weight: 600; }
.docs-steps small { margin-bottom: 2px; font-weight: 400; }
.docs-steps .docs-next { text-align: right; }
.docs-start { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 28px; margin: 0 0 8px; }
.docs-page .docs-start h2 { margin: 6px 0 14px; font-size: 18px; }
.docs-start .docs-item { margin: 0 0 12px; padding: 16px 18px; border: 1px solid var(--border); border-radius: 14px; background: var(--bg-1); }
.docs-start .docs-item:hover { border-color: var(--accent); }
.docs-start b { display: block; margin-bottom: 4px; font-size: 16px; }
.docs-start small { font-size: 13.5px; line-height: 1.45; }
.docs :is(.docs-item, summary, a):focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
@container (max-width: 1050px) { .docs-page { padding: 28px 28px 60px; } .docs-scroll { grid-template-columns: minmax(0, 1fr); } .docs-toc { display: none; } }
@media (max-width: 760px) { .docs { grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(120px, 34%) minmax(0, 1fr); } .docs-side { border-right: 0; border-bottom: 0.5px solid var(--border); } .docs-page { padding: 16px 16px 60px; } .docs-page h1 { font-size: 27px; } }
`));
}
