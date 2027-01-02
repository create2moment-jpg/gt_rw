// @ts-check
/** Styles of the Docs tab (docs.js), added to the page once. */
import { h } from '../../core/util.js';

const STYLE_ID = 'docs-styles';

export function injectDocsStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
.docs { position: relative; display: grid; grid-template-columns: 300px minmax(0, 1fr); height: 100%; min-height: 0; background: var(--bg); color: var(--text); container-type: inline-size;
  --face: var(--font-ui); --blue: light-dark(#0062cc, #6cb2ff); --violet: light-dark(#7a3cc2, #c9a0ff); --green: light-dark(#166e32, #6fdc8c); --orange: light-dark(#985100, #ffb566); --red: light-dark(#c22f2f, #ff8f86); }
.docs[data-face="serif"] { --face: "Iowan Old Style", Charter, "Source Serif 4", "Noto Serif", Georgia, Cambria, serif; }
.docs[data-reading="white"], .docs-swatch[data-reading="white"] { color-scheme: light; --bg: #ffffff; --bg-1: #f6f7f9; --bg-2: #ffffff; --bg-3: #e9ebef; --text: #1b1d21; --text-dim: #5c616b; --text-faint: #8b909a; --accent: #0062cc; --accent-ink: #ffffff; --focus: #0062cc; --ok: #187a32; --warn: #9a6200; --err: #cc2f26; --border: rgba(0, 0, 0, 0.1); --border-strong: rgba(0, 0, 0, 0.2); --fill: rgba(0, 0, 0, 0.05); --fill-hover: rgba(0, 0, 0, 0.085); --field: #ffffff; --ring: color-mix(in srgb, var(--accent) 45%, transparent); --shadow: 0 10px 30px rgba(0, 0, 0, .14), 0 0 0 0.5px rgba(0, 0, 0, .1); --shadow-sm: 0 1px 2px rgba(0, 0, 0, .12); }
.docs[data-reading="paper"], .docs-swatch[data-reading="paper"] { color-scheme: light; --bg: #f7f1e3; --bg-1: #efe7d4; --bg-2: #fbf6ea; --bg-3: #e5dbc4; --text: #352c20; --text-dim: #6b5d49; --text-faint: #968770; --accent: #94480f; --accent-ink: #ffffff; --focus: #94480f; --ok: #35702a; --warn: #8d5b00; --err: #b2332a; --border: rgba(70, 45, 10, 0.1); --border-strong: rgba(70, 45, 10, 0.2); --fill: rgba(70, 45, 10, 0.05); --fill-hover: rgba(70, 45, 10, 0.085); --field: #fdf9f0; --ring: color-mix(in srgb, var(--accent) 45%, transparent); --shadow: 0 10px 30px rgba(0, 0, 0, .14), 0 0 0 0.5px rgba(70, 45, 10, .1); --shadow-sm: 0 1px 2px rgba(0, 0, 0, .12); }
.docs[data-reading="grey"], .docs-swatch[data-reading="grey"] { color-scheme: dark; --bg: #30343b; --bg-1: #3a3f47; --bg-2: #41464f; --bg-3: #4b515b; --text: #e9ebee; --text-dim: #b7bdc7; --text-faint: #8d949f; --accent: #8fc1ff; --accent-ink: #0b0d10; --focus: #8fc1ff; --ok: #6fdc8c; --warn: #ffc861; --err: #ff938a; --border: rgba(255, 255, 255, 0.1); --border-strong: rgba(255, 255, 255, 0.2); --fill: rgba(255, 255, 255, 0.075); --fill-hover: rgba(255, 255, 255, 0.12); --field: rgba(255, 255, 255, 0.06); --ring: color-mix(in srgb, var(--accent) 45%, transparent); --shadow: 0 10px 30px rgba(0, 0, 0, .5), 0 0 0 0.5px rgba(255, 255, 255, .1); --shadow-sm: 0 1px 2px rgba(0, 0, 0, .35); }
.docs[data-reading="night"], .docs-swatch[data-reading="night"] { color-scheme: dark; --bg: #07090c; --bg-1: #11151b; --bg-2: #181d25; --bg-3: #222933; --text: #d5dae1; --text-dim: #929ba8; --text-faint: #69727f; --accent: #6cb2ff; --accent-ink: #0b0d10; --focus: #6cb2ff; --ok: #4fd17a; --warn: #f0b050; --err: #ff7a70; --border: rgba(255, 255, 255, 0.1); --border-strong: rgba(255, 255, 255, 0.2); --fill: rgba(255, 255, 255, 0.075); --fill-hover: rgba(255, 255, 255, 0.12); --field: rgba(255, 255, 255, 0.05); --ring: color-mix(in srgb, var(--accent) 45%, transparent); --shadow: 0 10px 30px rgba(0, 0, 0, .5), 0 0 0 0.5px rgba(255, 255, 255, .1); --shadow-sm: 0 1px 2px rgba(0, 0, 0, .35); }
.docs.no-index { grid-template-columns: minmax(0, 1fr); }
.docs.no-index .docs-side, .docs.no-outline .docs-toc { display: none; }
.docs.no-outline .docs-scroll { grid-template-columns: minmax(0, 1fr); }
.docs.over-index { grid-template-columns: minmax(0, 1fr); }
.docs.over-index .docs-side { position: absolute; inset: 0 auto 0 0; z-index: 5; width: min(320px, 88%); background: var(--bg); box-shadow: var(--shadow); }
.docs.over-outline .docs-scroll { grid-template-columns: minmax(0, 1fr); }
.docs.over-outline .docs-toc { position: absolute; inset: 46px 0 0 auto; z-index: 4; width: min(300px, 88%); max-height: none; padding: 20px 12px; background: var(--bg-2); box-shadow: var(--shadow); }
.docs-side { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid var(--border); background: color-mix(in srgb, var(--bg-1) 45%, var(--bg)); }
.docs-find { padding: 12px 12px 8px; }
.docs-find input { width: 100%; box-sizing: border-box; height: 30px; padding: 0 10px; border: 0.5px solid var(--border-strong); border-radius: var(--radius); background: var(--field); color: var(--text); font: inherit; }
.docs-list { flex: 1; min-height: 0; overflow: auto; padding: 0 8px 16px; font-size: var(--fs-md); }
.docs-list summary { display: flex; align-items: center; gap: 6px; padding: 5px 8px; border-radius: var(--radius-sm); color: var(--text); cursor: pointer; font-weight: 600; list-style: none; }
.docs-list summary::before { content: ''; flex: none; width: 5px; height: 5px; border: solid var(--text-dim); border-width: 0 1.5px 1.5px 0; transform: rotate(-45deg); transition: transform .15s; }
.docs-list details[open] > summary::before { transform: rotate(45deg); }
.docs-list details details { margin-left: 10px; }
.docs-shelf { padding: 4px 0; }
.docs-shelf > summary { padding: 8px; font-size: 13.5px; font-weight: 650; }
.docs-item { display: block; width: 100%; box-sizing: border-box; padding: 5px 8px; border: 0; border-radius: var(--radius-sm); background: none; color: var(--text); font: inherit; line-height: 1.35; text-align: left; text-decoration: none; cursor: pointer; overflow-wrap: anywhere; }
.docs-list details > .docs-item { display: flex; gap: 8px; padding-left: 19px; }
.docs-list .docs-item i { flex: none; min-width: 17px; color: var(--text-dim); font-style: normal; font-variant-numeric: tabular-nums; }
.docs-item:hover, .docs-list summary:hover { background: var(--fill); }
.docs-item[aria-current] { background: color-mix(in srgb, var(--accent) 17%, transparent); color: var(--accent); font-weight: 600; }
.docs-list .docs-item[aria-current] i { color: inherit; }
.docs-item small { display: block; color: var(--text-dim); font-size: var(--fs-sm); }
.docs-item[aria-current] small { color: inherit; }
.docs-main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.docs-bar { display: flex; align-items: center; gap: 8px; min-height: 46px; box-sizing: border-box; padding: 7px 16px; border-bottom: 1px solid var(--border); font-size: var(--fs-md); }
.docs-bar .btn { flex: none; padding: 4px 11px; color: var(--text); font-size: 12.5px; }
.docs-bar .btn[aria-pressed="true"] { border-color: color-mix(in srgb, var(--accent) 55%, transparent); background: color-mix(in srgb, var(--accent) 16%, transparent); color: var(--accent); }
.docs-path { flex: 1; min-width: 0; display: flex; gap: 7px; margin: 0 8px; overflow: hidden; color: var(--text-dim); white-space: nowrap; }
.docs-path > :last-child { overflow: hidden; text-overflow: ellipsis; }
.docs-path a { color: var(--accent); text-decoration: none; }
.docs-path b { font-weight: 600; color: var(--text); }
.docs-width { flex: none; display: flex; align-items: center; gap: 8px; color: var(--text-dim); }
.docs-width input { width: 150px; margin: 0; accent-color: var(--accent); cursor: pointer; }
.docs-width output { min-width: 52px; color: var(--text); font-variant-numeric: tabular-nums; }
.docs-progress { flex: none; height: 2px; margin-top: -2px; z-index: 3; background: var(--accent); transform: scaleX(0); transform-origin: left; }
.docs-scroll { flex: 1; min-height: 0; overflow: auto; display: grid; grid-template-columns: minmax(0, 1fr) 240px; align-items: start; background: var(--bg); outline: none; }
.docs-toc { position: sticky; top: 0; max-height: calc(100vh - 170px); overflow: auto; scrollbar-width: thin; padding: 40px 16px 20px 0; font-size: var(--fs-md); }
.docs-toc b { display: block; padding: 0 12px 8px; color: var(--text-dim); font-size: 11.5px; font-weight: 700; letter-spacing: .055em; text-transform: uppercase; }
.docs-toc .docs-item { padding: 4px 12px; border-left: 2px solid var(--border); border-radius: 0; color: var(--text-dim); }
.docs-toc .docs-item.sub { padding-left: 26px; }
.docs-toc .docs-item:hover { color: var(--text); }
.docs-toc .docs-item[aria-current] { border-left-color: var(--accent); background: none; color: var(--accent); font-weight: 600; }
.docs-page { min-width: 0; padding: 44px 48px 96px; font-family: var(--face); font-size: var(--docs-size, 16px); line-height: 1.68; overflow-wrap: break-word; }
.docs-scroll > .docs-page { width: 100%; max-width: calc(var(--docs-width, 1200px) + 96px); margin-inline: auto; box-sizing: border-box; }
.docs-page :is(button, input, .docs-facts, .docs-kicker, .docs-chip, .docs-code-bar, .docs-table-tools, .docs-filter, .docs-steps, table, dt, figcaption) { font-family: var(--font-ui); }
.docs-page strong { font-weight: 600; }
.docs [hidden], .docs-large [hidden] { display: none !important; }
.docs-head { margin: 0 0 34px; padding: 0 0 24px; border-bottom: 1px solid var(--border); }
.docs-kicker { margin: 0 0 10px; color: var(--accent); font-size: 13.5px; font-weight: 650; }
.docs-page .docs-lede { margin: 0 0 16px; color: var(--text-dim); font-size: 1.2em; line-height: 1.55; text-wrap: pretty; }
.docs-facts { color: var(--text-dim); font-size: 13px; }
.docs-found { display: flex; align-items: center; justify-content: center; gap: 8px; padding: 6px; border-bottom: 1px solid var(--border); background: color-mix(in srgb, var(--warn) 12%, var(--bg)); font-size: var(--fs-md); font-variant-numeric: tabular-nums; }
.docs-found:empty { display: none; }
::highlight(docs-hit) { background-color: color-mix(in srgb, var(--warn) 38%, transparent); }
::highlight(docs-hit-now) { background-color: var(--warn); color: #000; }
.docs-flash { animation: docs-flash 1.6s ease-out; border-radius: 6px; }
@keyframes docs-flash { from { background: color-mix(in srgb, var(--accent) 35%, transparent); } }
@media (prefers-reduced-motion: reduce) { .docs-flash { animation-duration: .01s; } }
.docs-page h1 { margin: 0 0 14px; font-size: 2.5em; font-weight: 700; line-height: 1.12; letter-spacing: -.024em; text-wrap: balance; }
.docs-page h2 { margin: 2.4em 0 .7em; padding-top: 1.1em; border-top: 1px solid var(--border); font-size: 1.62em; font-weight: 680; line-height: 1.25; letter-spacing: -.017em; }
.docs-head + .docs-section > h2 { margin-top: 0; padding-top: 0; border-top: 0; }
.docs-page h3 { margin: 2em 0 .55em; font-size: 1.22em; font-weight: 660; line-height: 1.3; letter-spacing: -.01em; }
.docs-page :is(h4, h5, h6) { margin: 1.6em 0 .5em; font-size: 1em; font-weight: 660; }
.docs-page.numbered, .docs-toc.numbered { counter-reset: part; }
.docs-page.numbered .docs-section, .docs-toc.numbered .docs-item:not(.sub) { counter-increment: part; }
.docs-page.numbered h2::before, .docs-toc.numbered .docs-item:not(.sub)::before { content: counter(part) / ''; margin-right: .55em; color: var(--text-dim); font-weight: 500; font-variant-numeric: tabular-nums; }
.docs-anchor { margin-left: .35em; padding: 0 .25em; border: 0; border-radius: 5px; background: none; color: var(--text-dim); font: inherit; font-weight: 400; cursor: pointer; opacity: 0; }
.docs-anchor::before { content: '#' / ''; }
:is(h2, h3):hover > .docs-anchor, .docs-anchor:focus-visible { opacity: 1; }
.docs-anchor:hover { color: var(--accent); }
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
.docs-page .docs-name code { color: var(--accent); }
.docs-page .docs-name:hover code { background: color-mix(in srgb, var(--accent) 18%, transparent); }
.docs-page .md-file { border-bottom: 1px dotted var(--text-dim); }
.docs-page code { padding: 2px 5px; border-radius: 5px; background: var(--fill); font: 0.86em/1.5 var(--font-mono); overflow-wrap: anywhere; }
.docs-page code.md-math, .docs-page pre.md-math { font-style: italic; }
.docs-page pre { margin: 0 0 20px; padding: 14px 18px; border-radius: 12px; background: var(--bg-1); font: .84em/1.6 var(--font-mono); overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.docs-page pre code { padding: 0; background: none; font: inherit; }
.code-comment { color: var(--text-dim); font-style: italic; }
.code-string { color: var(--green); }
.code-word { color: var(--violet); }
.code-number { color: var(--orange); }
.code-name { color: var(--blue); }
.docs-page blockquote { --tone: var(--blue); margin: 0 0 1.4em; padding: 14px 20px; border-left: 4px solid var(--tone); border-radius: 0 12px 12px 0; background: color-mix(in srgb, var(--tone) 9%, transparent); }
.docs-page .md-note.tip { --tone: var(--green); }
.docs-page .md-note.important { --tone: var(--violet); }
.docs-page .md-note.warning { --tone: var(--orange); }
.docs-page .md-note.caution { --tone: var(--red); }
.md-note > b { display: block; margin-bottom: 4px; color: var(--tone); font: 700 12px/1.6 var(--font-ui); letter-spacing: .06em; text-transform: uppercase; }
.md-note > b::before { content: 'ⓘ' / ''; margin-right: 7px; font-size: 1.15em; letter-spacing: 0; }
.md-note:is(.warning, .caution) > b::before { content: '⚠' / ''; }
.md-note.tip > b::before { content: '✓' / ''; }
.md-note.important > b::before { content: '★' / ''; }
.docs-page blockquote > :last-child { margin-bottom: 0; }
.docs-page hr { margin: 40px 0; border: 0; border-top: 1px solid var(--border); }
.docs-page .md-table { margin: 0 0 24px; border: 1px solid var(--border); border-radius: 12px; overflow: clip; }
.docs-page .md-table.scrolls { overflow-x: auto; }
.docs-page .md-table:not(.scrolls) thead th { position: sticky; top: 0; z-index: 1; }
.docs-page .wide table { font-size: .82em; }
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
.docs-page .docs-card h3 { margin: 0 0 12px; padding-right: 84px; font-size: 1.05em; scroll-margin-top: 70px; }
.docs-card > .docs-chip { position: absolute; top: 18px; right: 18px; }
.docs-page dl { margin: 0; }
.docs-page dl > div { display: grid; grid-template-columns: 62px minmax(0, 1fr); gap: 10px; margin: 0 0 9px; }
.docs-page dt { color: var(--text-dim); font-size: 12.5px; font-weight: 600; line-height: 22px; overflow-wrap: anywhere; }
.docs-page dd { margin: 0; font-size: .92em; line-height: 1.55; }
.docs-section > h2 { position: relative; }
.docs-fold { position: absolute; left: -30px; top: 1.15em; width: 24px; height: 1.1em; padding: 0; border: 0; border-radius: 6px; background: none; color: var(--text-dim); font: inherit; font-size: 1em; cursor: pointer; opacity: 0; }
.docs-fold::before { content: '⌄'; display: block; font-size: .8em; line-height: 1; }
.docs-section > h2:hover .docs-fold, .docs-fold:focus-visible, .folded .docs-fold { opacity: 1; }
.folded .docs-fold::before { transform: rotate(-90deg); }
.docs-section.folded > :not(h2) { display: none; }
.folded .docs-fold { top: .6em; }
.docs-section.folded > h2 { margin: 0; padding: .55em 0; color: var(--text-dim); }
.docs-peek.docs-page { position: fixed; inset: auto; margin: 0; border: 1px solid var(--border-strong); width: min(460px, 92vw); max-height: 340px; box-sizing: border-box; overflow: hidden; padding: 16px 18px; border-radius: 14px; background: var(--bg-2); color: var(--text); box-shadow: var(--shadow); font-size: 13.5px; line-height: 1.5; pointer-events: none; }
.docs-peek > b { display: block; margin-bottom: 8px; font-size: 14.5px; }
.docs-peek > small { display: block; margin-top: 8px; color: var(--text-dim); overflow-wrap: anywhere; }
.docs-peek dd { font-size: 13.5px; }
.docs-large > .docs-page { flex: 1; min-height: 0; padding: 20px 28px; overflow: auto; }
.docs-page table { width: 100%; border-collapse: collapse; font-size: .89em; line-height: 1.5; }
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
.docs-menu { position: fixed; width: 290px; box-sizing: border-box; margin: 0; padding: 12px; border: 1px solid var(--border-strong); border-radius: 14px; background: var(--bg-2); color: var(--text); box-shadow: var(--shadow); font-size: 13.5px; }
.docs-menu label { display: grid; grid-template-columns: 1fr auto; gap: 8px; margin: 4px 6px 12px; }
.docs-menu label input { grid-column: 1 / -1; width: 100%; margin: 0; accent-color: var(--accent); }
.docs-menu output { color: var(--text-dim); font-variant-numeric: tabular-nums; }
.docs-menu-note { margin: 10px 6px; color: var(--text-dim); font-size: 12.5px; line-height: 1.45; }
.docs-menu-note:empty { display: none; }
.docs-choices { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.docs-choice { display: flex; align-items: center; gap: 12px; width: 100%; padding: 7px 8px; border: 0; border-radius: 9px; background: none; color: var(--text); font: inherit; text-align: left; cursor: pointer; }
.docs-choice:hover { background: var(--fill); }
.docs-choice[aria-pressed="true"] { background: color-mix(in srgb, var(--accent) 16%, transparent); font-weight: 600; }
.docs-choice[aria-pressed="true"]::after { content: '✓' / ''; margin-left: auto; color: var(--accent); }
.docs-swatch { flex: none; padding: 5px 9px; border-radius: 7px; font-weight: 600; line-height: 1.3; }
.docs-swatch.theme { border: 1px solid var(--border-strong); background: var(--bg); color: var(--text); }
.docs-swatch[data-reading="auto"] { border-style: dashed; background: none; }
[data-key="serif"] .docs-swatch { font-family: Georgia, "Noto Serif", serif; }
.docs-steps { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 60px; }
.docs-steps .docs-item { padding: 14px 18px; border: 1px solid var(--border); border-radius: 12px; font-weight: 600; }
.docs-steps small { margin-bottom: 2px; font-weight: 400; }
.docs-steps .docs-next { text-align: right; }
.docs-home .docs-head { border: 0; margin-bottom: 0; }
.docs-page.docs-home h2 { margin: 34px 0 14px; padding: 0; border: 0; font-size: 1.15em; }
.docs-home .docs-item { font-family: var(--font-ui); }
.docs-start { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 20px; margin-top: 30px; }
.docs-start section { --tone: var(--blue); padding: 22px 14px 12px; border: 1px solid var(--border); border-top: 3px solid var(--tone); border-radius: 14px; background: color-mix(in srgb, var(--tone) 5%, var(--bg)); }
.docs-start [data-tone="1"] { --tone: var(--green); }
.docs-start [data-tone="2"] { --tone: var(--violet); }
.docs-start [data-tone="3"] { --tone: var(--orange); }
.docs-start [data-tone="4"] { --tone: var(--text-dim); }
.docs-page .docs-start h2 { margin: 0 12px 10px; color: var(--tone); }
.docs-start .docs-item { padding: 10px 12px; border-radius: 10px; }
.docs-home b { display: block; margin-bottom: 2px; font-size: 15px; font-weight: 600; }
.docs-home small { font-size: 13px; line-height: 1.45; }
.docs-row { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 250px), 1fr)); gap: 14px; }
.docs-row .docs-item { padding: 14px 16px; border: 1px solid var(--border); border-radius: 12px; background: var(--bg-1); }
.docs-row .docs-item:hover { border-color: var(--accent); }
.docs-latest .docs-item { display: flex; justify-content: space-between; gap: 20px; padding: 9px 12px; border-bottom: 1px solid var(--border); border-radius: 0; font-size: 14px; }
.docs-latest small { flex: none; max-width: 50%; }
.docs :is(.docs-item, summary, a):focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
@container (max-width: 1000px) { .docs-width, .docs-width + .btn { display: none; } .docs-page { padding: 28px 28px 60px; } }
@container (max-width: 760px) { .docs-page { padding: 20px 16px 60px; } .docs-page h1 { font-size: 1.9em; } .docs-bar { padding: 7px 10px; gap: 5px; } .docs-path { margin: 0 2px; } }
`));
}
