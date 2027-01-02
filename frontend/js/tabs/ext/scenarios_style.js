// @ts-check
/** Styles of the page "Scenarios": tokens of the design layer, the cards and tables of the metrics pages (metrics_style.js), and what only this page has. */
import { h } from '../../core/util.js';

const ID = 'scenarios-style';
const CSS = `
.sc { display: flex; flex-direction: column; gap: 12px; padding: 0 14px 28px; container-type: inline-size; }
.sc p { margin: 0; } .sc-dim { color: var(--text-dim); font-size: var(--fs-sm); line-height: 1.5; max-width: 110ch; }
.sc-intro { color: var(--text-dim); max-width: 96ch; }
.sc-form { display: flex; flex-direction: column; gap: 12px; }
.sc-fields { display: grid; grid-template-columns: repeat(auto-fill, minmax(178px, 1fr)); gap: 10px 18px; }
.sc-field { display: flex; flex-direction: column; gap: 4px; min-width: 0; border: 0; margin: 0; padding: 0; font-size: var(--fs-sm); }
.sc-field > :first-child { color: var(--text-dim); padding: 0; font-size: var(--fs-sm); }
.sc-field > legend { margin-bottom: 4px; } .sc-wide { grid-column: span 2; }
.sc-range { display: flex; align-items: center; gap: 6px; color: var(--text-dim); } .sc-range .num { width: 58px; font-family: var(--font-ui); font-variant-numeric: tabular-nums; }
.sc-field .select, .sc-field .input { width: 100%; max-width: none; } .sc-field .chips { gap: 5px; }
.sc-field .chip.on { --chip-color: var(--accent); font-weight: 600; }
.sc-bad { color: var(--err); font-size: var(--fs-xs); } .sc-bad:empty { display: none; } .sc [aria-invalid=true] { border-color: var(--err); }
.sc-more > summary { color: var(--text-dim); font-size: var(--fs-sm); } .sc-more .mx-sql { margin-top: 6px; }
.sc-models { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; padding-top: 12px; border-top: 0.5px solid var(--border); }
.sc-model { display: inline-flex; align-items: center; gap: 6px; min-width: 0; } .sc-model .select { max-width: 230px; min-width: 0; }
.sc-go { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; } .sc-go .btn-primary { min-width: 84px; justify-content: center; }
.sc-key { --model: var(--dark); display: inline-block; flex: none; width: 10px; height: 10px; border-radius: 50%; background: var(--model); } [data-theme=light] .sc-key { --model: var(--light); }
.sc-title { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; } .sc-title h3 { margin: 0; font-size: var(--fs-lg); font-weight: 650; }
.sc-out { display: flex; flex-direction: column; gap: 12px; min-width: 0; } .sc-out.mx-old { opacity: 0.55; }
.sc-two { display: grid; grid-template-columns: minmax(0, 1fr); gap: 12px; align-items: start; }
@container (min-width: 1000px) { .sc-two.n1, .sc-two.n2 { grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); } .sc-two.n3, .sc-two.n4 { grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); } .sc-two > :last-child { position: sticky; top: 12px; } }
.sc-scroll { overflow-x: auto; } .sc-scroll:focus-visible { outline: 3px solid var(--ring); outline-offset: 2px; }
.sc-tbl { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); font-variant-numeric: tabular-nums; }
.sc-tbl th, .sc-tbl td { padding: 5px 6px; border-bottom: 0.5px solid var(--border); text-align: right; vertical-align: top; font-weight: 400; }
.sc-tbl th:first-child { text-align: left; padding-left: 2px; min-width: 118px; }
.sc-tbl thead th { color: var(--text-dim); font-size: var(--fs-xs); vertical-align: bottom; border-bottom-color: var(--border-strong); }
.sc-who { display: inline-flex; align-items: center; justify-content: flex-end; gap: 5px; max-width: 320px; color: var(--text); font-weight: 600; } .sc-who > span:last-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sc-tbl .sc-who { max-width: 128px; } .sc-tbl .mx-link { font-size: var(--fs-xs); } .sc-tbl thead .mx-link { display: block; margin-left: auto; }
.sc-short { width: auto; min-width: min(100%, 420px); } .sc-short td { min-width: 130px; }
.sc-warn { font-size: var(--fs-sm); line-height: 1.5; border-left: 3px solid var(--warn); padding-left: 9px; margin: 8px 0 2px !important; }
.sc-group th { padding-top: 14px; color: var(--text); font-weight: 650; } .sc-group small { color: var(--text-dim); font-weight: 400; margin-left: 6px; } .sc-group .mx-link { margin-left: 10px; font-weight: 400; }
.sc-quiet th, .sc-quiet td { color: var(--text-dim); } .sc-quiet .sc-group th { font-weight: 500; color: var(--text-dim); }
.sc-pick { background: none; border: 0; margin: -3px -6px; padding: 3px 6px; font: inherit; color: inherit; text-align: left; cursor: pointer; border-radius: var(--radius-sm); } .sc-pick:hover { background: var(--fill); }
.sc-tbl tr.on > * { background: color-mix(in srgb, var(--accent) 11%, transparent); } .sc-tbl tr.on .sc-pick { font-weight: 650; }
.sc-v { background: none; border: 0; margin: -2px -5px; padding: 2px 5px; font: inherit; font-weight: 600; color: inherit; cursor: pointer; border-radius: var(--radius-sm); white-space: nowrap; } .sc-v:hover { background: var(--fill-hover); } .sc-v.on { background: color-mix(in srgb, var(--accent) 24%, transparent); }
.sc-v:disabled, span.sc-v { cursor: default; background: none; } .sc-none { color: var(--text-faint); } .sc-few .sc-v { font-weight: 400; color: var(--text-dim); } .sc-few th small { display: block; color: var(--text-dim); }
.sc-d { display: block; color: var(--text-dim); font-size: var(--fs-xs); line-height: 1.4; white-space: nowrap; } .sc-d.sure { color: var(--text); font-weight: 600; } .sc-d:has(small) { white-space: normal; } .sc-d small { display: inline-block; white-space: nowrap; margin-left: 4px; font-size: inherit; font-weight: 400; color: var(--text-dim); }
.sc-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 3px 16px; min-height: 20px; margin: 6px 0 2px; font-size: var(--fs-sm); font-variant-numeric: tabular-nums; } .sc-legend > span { display: inline-flex; align-items: center; gap: 6px; min-width: 0; } .sc-legend b { font-weight: 600; }
.sc-chart { height: 210px; overflow: hidden; } .sc-chart svg { display: block; }
.sc-chart g.m { --model: var(--dark); } [data-theme=light] .sc-chart g.m { --model: var(--light); }
.sc-chart .l { fill: none; stroke: var(--model); stroke-width: 2; stroke-linejoin: round; } .sc-chart .i { stroke: var(--model); stroke-width: 2; opacity: 0.45; }
.sc-chart .p { fill: var(--model); stroke: var(--bg-1); stroke-width: 2; } .sc-chart .p.open { fill: var(--bg-1); stroke: var(--model); }
.sc-chart .zero { stroke: var(--text-dim); stroke-width: 1; }
.sc-cases { display: grid; grid-template-columns: minmax(220px, 320px) minmax(0, 1fr); gap: 14px; margin-top: 10px; }
.sc-list { list-style: none; margin: 0; padding: 0; max-height: 390px; overflow-y: auto; }
.sc-list button { display: block; width: 100%; text-align: left; background: none; border: 0; color: inherit; font: inherit; font-size: var(--fs-sm); padding: 7px 9px; border-radius: var(--radius-sm); cursor: pointer; } .sc-list button:hover { background: var(--fill); }
.sc-list button[aria-current=true] { background: color-mix(in srgb, var(--accent) 16%, transparent); } .sc-list b { font-weight: 600; } .sc-list small { display: block; color: var(--text-dim); font-size: var(--fs-xs); }
.sc-show { display: flex; flex-direction: column; gap: 8px; min-width: 0; } .sc-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; } .sc-bar .spacer { flex: 1; }
.sc .lr-path { height: 320px; } .lr-path .lp-wide { stroke: color-mix(in srgb, var(--text) 30%, transparent); stroke-width: 7; }
.lr-path .lp-label .lp-dot { stroke: var(--text); fill: var(--text); stroke-width: 1.5; } .lr-path .lp-model .lp-dot { stroke: var(--model); fill: var(--model); stroke-width: 2; }
.lr-path .lp-missed { stroke: var(--model); stroke-width: 2; stroke-dasharray: 3 3; fill: none; } .sc .lr-path text { font-size: var(--fs-sm); }
.sc-read ul { margin: 6px 0 0; padding-left: 18px; max-width: 110ch; } .sc-read li { margin: 4px 0; } .sc-read > summary { font-weight: 600; }
@container (max-width: 640px) { .sc-wide { grid-column: span 1; } .sc-cases { grid-template-columns: minmax(0, 1fr); } .sc-list { max-height: 220px; } :not(.sc-quiet) > .sc-group small { display: none; } .sc .lr-path { height: 260px; } }
`;

export function injectScenariosStyles() {
  if (!document.getElementById(ID)) document.head.append(h('style', { id: ID }, CSS));
}
