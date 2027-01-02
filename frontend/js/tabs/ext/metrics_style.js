// @ts-check
/** Styles of the metrics view (Query & Cohorts, sensor state). Tokens of the design layer only; no colour carries a meaning alone. */
import { h } from '../../core/util.js';

const ID = 'metrics-view-style';
const CSS = `
:root[data-metrics-view] .app { --inspector-w: 0px; }
:root[data-metrics-view] .inspector { display: none; }            /* nothing is selected here: its room goes to the numbers, as on the player's stage */
.mx { display: grid; grid-template-columns: 236px minmax(0, 1fr); gap: 14px; padding: 12px 14px 28px; align-items: start; }
.mx-side { position: sticky; top: 12px; display: flex; flex-direction: column; gap: 8px; max-height: calc(100vh - 170px); }
.mx-side .seg { align-self: stretch; } .mx-side .seg-btn { flex: 1; }
.mx-find { width: 100%; }
.mx-listing { overflow: auto; margin: 0 -6px; padding: 0 6px; }
.mx-sub { font-size: var(--fs-xs); color: var(--text-dim); font-weight: 600; margin: 10px 8px 3px; }
.mx-q { display: flex; align-items: center; border-radius: var(--radius-sm); }
.mx-q:hover { background: var(--fill); } .mx-q.on { background: color-mix(in srgb, var(--accent) 16%, transparent); }
.mx-q > button { background: none; border: 0; color: var(--text); font: inherit; font-size: var(--fs-sm); text-align: left; cursor: pointer; padding: 5px 8px; border-radius: var(--radius-sm); }
.mx-q > button:first-child { flex: 1; min-width: 0; }
.mx-q .mx-and { opacity: 0; color: var(--accent); font-size: var(--fs-xs); flex: none; }
.mx-q:hover .mx-and, .mx-and:focus-visible { opacity: 1; }
.mx-fact { display: flex; gap: 6px; align-items: baseline; width: 100%; background: none; border: 0; color: var(--text); font: var(--fs-xs) var(--font-mono); text-align: left; padding: 3px 8px; cursor: pointer; border-radius: var(--radius-sm); }
.mx-fact:hover { background: var(--fill); } .mx-fact span { flex: 1; overflow: hidden; text-overflow: ellipsis; }
.mx-fact small { font: var(--fs-xs) var(--font-ui); color: var(--text-dim); }
.mx-main { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.mx-card { background: var(--bg-1); border: 0.5px solid var(--border-strong); border-radius: var(--radius-lg); box-shadow: var(--shadow-sm); padding: 12px 14px; min-width: 0; }
.mx-card > h3 { margin: 0 0 8px; font-size: var(--fs-md); font-weight: 650; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.mx-card > h3 small { font-weight: 400; color: var(--text-dim); font-size: var(--fs-sm); }
.mx-purpose { color: var(--text-dim); font-size: var(--fs-sm); margin: 0 0 7px; min-height: 1.3em; }
.mx-purpose b { color: var(--text); font-weight: 600; }
.mx-sql { width: 100%; box-sizing: border-box; min-height: 48px; height: 48px; resize: vertical; font: var(--fs-md)/1.45 var(--font-mono); padding: 8px 10px; border-radius: var(--radius); border: 0.5px solid var(--border-strong); background: var(--field); color: var(--text); }
.mx-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; } .mx-knobs { gap: 8px 10px; } .mx-knobs .seg-btn { padding: 2px 8px; }
.mx-row .grow { flex: 1; }
.mx-field { display: inline-flex; align-items: center; gap: 6px; font-size: var(--fs-sm); color: var(--text-dim); }
.mx-field .select { max-width: 185px; }
.mx-field .range { width: 90px; } .mx-field .num { width: 60px; }
.mx-knobs { margin-top: 10px; padding-top: 10px; border-top: 0.5px solid var(--border); }
.mx-prog { height: 2px; border-radius: 1px; overflow: hidden; margin: -6px 0 -8px; }
.mx-prog.on::after { content: ''; display: block; height: 100%; width: 30%; background: var(--accent); animation: mx-slide 1.1s ease-in-out infinite; }
@keyframes mx-slide { from { margin-left: -30%; } to { margin-left: 100%; } }
@media (prefers-reduced-motion: reduce) { .mx-prog.on::after { animation: none; width: 100%; opacity: .5; } }
.mx-old { opacity: .45; } .mx-main > div:empty:not(.mx-prog) { display: none; }
.mx-out { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.mx-identity { margin: 0 0 4px; font-size: var(--fs-sm); user-select: text; overflow-wrap: anywhere; }
.mx-truth { font-size: var(--fs-sm); color: var(--text-dim); display: flex; flex-wrap: wrap; gap: 3px 0; align-items: center; margin-bottom: 12px; }
.mx-truth > span:not(:last-child)::after { content: '·'; margin: 0 7px; color: var(--text-faint); }
.mx-truth b { color: var(--text); font-weight: 600; }
.mx-tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0; }
.mx-tile { padding: 2px 16px; border-left: 0.5px solid var(--border); min-width: 0; } .mx-tile:first-child { border-left: 0; padding-left: 2px; }
.mx-tile > header { font-size: var(--fs-sm); color: var(--text-dim); }
.mx-tiles-four { grid-template-columns: repeat(4, minmax(0, 1fr)); } div > p.mx-tilehead { margin: 14px 0 4px; font-size: var(--fs-sm); font-weight: 600; } div > p.mx-tilehead:first-child { margin-top: 4px; }
.mx-big { font-size: 30px; font-weight: 600; letter-spacing: -0.02em; line-height: 1.2; font-variant-numeric: tabular-nums; }
.mx-big.none { color: var(--text-faint); font-weight: 400; }
.mx-tile small { display: block; font-size: var(--fs-xs); color: var(--text-dim); line-height: 1.4; }
.mx-range { position: relative; height: 5px; border-radius: 3px; background: var(--fill-hover); margin: 4px 0 5px; }
.mx-range-band { position: absolute; top: 0; bottom: 0; border-radius: 3px; background: color-mix(in srgb, var(--text) 32%, transparent); }
.mx-range-tick { position: absolute; top: -2px; bottom: -2px; width: 3px; margin-left: -1.5px; border-radius: 1.5px; background: var(--text); }
.mx-edge { margin-top: 12px; padding-top: 9px; border-top: 0.5px solid var(--border); font-size: var(--fs-sm); color: var(--text-dim); display: flex; flex-wrap: wrap; gap: 4px 14px; }
.mx-edge b { color: var(--text); }
.mx-link { background: none; border: 0; padding: 0; font: inherit; color: var(--accent); cursor: pointer; } .mx-link:hover { text-decoration: underline; }
.mx-two { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 12px; }
.mx-even { grid-template-columns: repeat(2, minmax(0, 1fr)); } .mx-tiles-one { grid-template-columns: 1fr 4fr; }
.mx-names { margin: 0 0 6px; font-size: var(--fs-sm); color: var(--text-dim); } .mx-names b { color: var(--text); font-weight: 600; } .mx-names span { margin-left: 18px; } .mx-names small { margin-left: 18px; }
.mx-why { display: flex; gap: 2px; height: 22px; margin-bottom: 8px; }
.mx-why button { border: 0; padding: 0; cursor: pointer; min-width: 4px; background: var(--c); border-radius: 2px; }
.mx-why button:first-child { border-radius: 6px 2px 2px 6px; } .mx-why button:last-child { border-radius: 2px 6px 6px 2px; } .mx-why button:only-child { border-radius: 6px; }
.mx-why.pick button:not(.on) { opacity: .3; }
.mx-keys { display: flex; flex-wrap: wrap; gap: 4px 6px; }
.mx-keys button { display: inline-flex; gap: 6px; align-items: center; background: none; border: 0; font: inherit; font-size: var(--fs-sm); color: var(--text); cursor: pointer; padding: 2px 6px; border-radius: var(--radius-sm); }
.mx-keys button:hover { background: var(--fill); } .mx-keys button.on { background: var(--fill-hover); }
.mx-keys i { width: 10px; height: 10px; border-radius: 3px; background: var(--c); } .mx-keys span { color: var(--text-dim); }
.mx-errs { display: grid; grid-template-columns: auto auto auto; gap: 4px 18px; font-size: var(--fs-sm); justify-content: start; font-variant-numeric: tabular-nums; }
.mx-errs .dim { color: var(--text-dim); } .mx-errs > :nth-child(3n+2), .mx-errs > :nth-child(3n) { text-align: right; }
.mx-readout { display: flex; flex-wrap: wrap; gap: 3px 16px; font-size: var(--fs-sm); color: var(--text-dim); font-variant-numeric: tabular-nums; min-height: 19px; }
.mx-readout b { color: var(--text); font-weight: 600; } .mx-readout svg { vertical-align: middle; margin-right: 5px; }
.mx-plots { display: flex; gap: 14px; margin-top: 8px; } .mx-plot { flex: 1 1 0; min-width: 0; }
.mx-plot-title { font-size: var(--fs-xs); color: var(--text-dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; } .mx-plot-svg { height: 146px; overflow: hidden; }
.mx-grid { stroke: var(--border); stroke-width: 1; } .mx-axis { stroke: var(--border-strong); stroke-width: 1; }
.mx-tick { fill: var(--text-dim); font-size: 10.5px; } .mx-tick.on { fill: var(--text); font-weight: 650; } .mx-name { fill: var(--text); font-size: 11.5px; }
.mx-chosen { fill: color-mix(in srgb, var(--accent) 14%, transparent); } .mx-hit { cursor: pointer; } .mx-hit:hover { fill: color-mix(in srgb, var(--text) 5%, transparent); }
.mx-tbl { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); font-variant-numeric: tabular-nums; }
.mx-tbl th { text-align: left; font-weight: 600; font-size: var(--fs-xs); color: var(--text-dim); padding: 4px 8px; border-bottom: 0.5px solid var(--border-strong); white-space: nowrap; position: sticky; top: 0; background: var(--bg-1); }
.mx-tbl td { padding: 4px 8px; border-bottom: 0.5px solid var(--border); white-space: nowrap; }
.mx-tbl .r { text-align: right; } .mx-tbl th button { all: unset; cursor: pointer; } .mx-tbl th button:focus-visible { outline: 3px solid var(--ring); }
.mx-tbl tr.go { cursor: pointer; } .mx-tbl tr.go:hover td { background: var(--fill); } .mx-tbl tr.go:focus-visible { outline: 3px solid var(--ring); outline-offset: -3px; }
.mx-tbl tr.last td { background: color-mix(in srgb, var(--accent) 14%, transparent); }
.mx-scroll { overflow: auto; max-height: 430px; }
.mx-bar { display: inline-block; vertical-align: middle; width: 64px; height: 5px; border-radius: 3px; background: var(--fill-hover); margin-right: 8px; } .mx-bar i { display: block; height: 100%; border-radius: 3px; background: var(--text-dim); }
.mx-pair { display: inline-block; vertical-align: middle; width: 160px; height: 14px; }
.mx-setfield .select { max-width: 150px; } .st-sethelp { flex-basis: 100%; max-width: 90ch; margin: 0; } .st-sethelp[hidden] { display: none; }
.st-chip { cursor: help; } .st-setnote { font-size: var(--fs-xs); } .mx-selset small { color: var(--text-dim); } .st-oldstore { max-width: 90ch; line-height: 1.4; flex-wrap: wrap; }
.st-border { max-width: 90ch; }
.mx-field .mx-add { width: 108px; color: var(--accent); } .mx-field .btn-icon { margin-left: -2px; }
.mx-many-say { margin: 0 0 4px; font-size: var(--fs-sm); } .mx-many { max-height: none; margin-top: 8px; } .mx-many:focus-visible { outline: 3px solid var(--ring); outline-offset: 2px; border-radius: var(--radius-sm); }
.mx-many .mx-tbl th, .mx-many .mx-tbl td { vertical-align: top; padding: 7px 8px; } .mx-many .mx-tbl thead th { white-space: normal; vertical-align: bottom; } .mx-many .mx-tbl thead td { border-bottom: 0.5px solid var(--border-strong); }
.mx-many .mx-tbl th:first-child { left: 0; z-index: 1; } .mx-many .mx-tbl tbody th { top: auto; font-size: var(--fs-sm); font-weight: 400; color: var(--text); border-bottom: 0.5px solid var(--border); }
.mx-many-name { display: block; min-width: 92px; max-width: 150px; white-space: normal; overflow-wrap: anywhere; } .mx-many-v { font-size: var(--fs-md); font-weight: 600; } .mx-many-v.none { color: var(--text-faint); font-weight: 400; }
.mx-many small { display: block; font-size: var(--fs-xs); font-weight: 400; color: var(--text-dim); line-height: 1.4; } .mx-many .mx-many-note { white-space: normal; max-width: 120px; margin-left: auto; }
.mx-many-do .mx-link { display: block; margin-left: auto; line-height: 1.6; } .mx-many-do .mx-link:disabled { color: var(--text-faint); cursor: default; text-decoration: none; }
.mx-better { font-weight: 650; } .mx-foot { color: var(--text-dim); font-size: var(--fs-xs); margin: 8px 0 0; line-height: 1.5; }
.mx-note { padding: 18px 20px; } .mx-note h3 { margin: 0 0 6px; font-size: var(--fs-lg); font-weight: 650; }
.mx-note p { margin: 0 0 10px; color: var(--text-dim); max-width: 74ch; line-height: 1.5; }
.mx-note code { display: block; font: var(--fs-sm) var(--font-mono); background: var(--fill); border-radius: var(--radius-sm); padding: 8px 10px; margin: 0 0 10px; overflow-wrap: anywhere; user-select: all; }
.mx-need { list-style: none; padding: 0; margin: 0 0 12px; display: grid; gap: 5px; } .mx-need li { display: flex; gap: 8px; } .mx-need .ok { color: var(--ok); } .mx-need .no { color: var(--text-faint); }
.mx-save { display: grid; grid-template-columns: 1fr 2fr auto auto; gap: 8px; margin-top: 10px; align-items: end; } .mx-save label { display: grid; gap: 3px; font-size: var(--fs-xs); color: var(--text-dim); }
.mx-save p { grid-column: 1 / -1; margin: 0; font-size: var(--fs-sm); color: var(--text-dim); }
.mx-job { display: flex; gap: 10px; align-items: center; font-size: var(--fs-sm); }
.mx details > summary { cursor: pointer; color: var(--text-dim); font-size: var(--fs-sm); margin-top: 6px; }
.mx-page { container-type: inline-size; }
@container (max-width: 960px) { .mx { grid-template-columns: 176px minmax(0, 1fr); gap: 12px; padding: 10px 12px 24px; } .mx-tile { padding: 2px 9px; } .mx-big { font-size: 24px; } .mx-field .select { max-width: 150px; } }
`;

export function injectMetricsStyles() {
  if (!document.getElementById(ID)) document.head.appendChild(h('style', { id: ID }, CSS));
}
