// @ts-check
/** Styles of the judging bar below the Sensor Player, added to the page once. Large on purpose: the page is often looked at through a scaled-down remote view. */
import { h } from '../../core/util.js';

const STYLE_ID = 'label-review-styles';

export function injectLabelReviewStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
/* the bar stands below the scrolling part of the tab, so it is always there and covers nothing */
.tab.player.judging { overflow: hidden; }
.tab.player.judging .player-body { flex: 1; min-height: 0; overflow-y: auto; }
.lr-bar { flex: none; display: grid; grid-template-columns: minmax(0, 1fr); gap: 10px 20px; padding: 12px 16px 14px; background: var(--bg-1); border-top: 1px solid var(--border-strong); }
.lr-text { grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 18px; min-width: 0; }
.lr-case { margin: 0; font-size: 20px; line-height: 1.35; font-weight: 600; overflow-wrap: anywhere; }
.lr-more { margin: 0; font-size: 17px; line-height: 1.4; color: var(--text-dim); }
.lr-said { margin: 0 0 0 auto; font-size: 17px; line-height: 1.4; color: var(--text-dim); font-variant-numeric: tabular-nums; }
.lr-why { flex-basis: 100%; margin: 0; font-size: 17px; line-height: 1.4; max-width: 110ch; }
.lr-keys { display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; min-width: 0; }
.lr-keys[hidden], .lr-note[hidden], .lr-path[hidden], .lr-text > [hidden] { display: none; }
.lr-bar .btn { display: inline-flex; align-items: center; min-height: 56px; padding: 0 18px; font-size: 18px; gap: 10px; }
.lr-bar .btn kbd { font-size: 15px; min-width: 1.5em; text-align: center; }
.lr-bar .lr-answer { min-width: 168px; font-weight: 600; justify-content: center; border-color: var(--border-strong); }
.lr-bar .btn[aria-disabled=true] { opacity: 0.45; cursor: default; }
.lr-bar .btn:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
.lr-file { grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; margin: 0; font-size: 15px; color: var(--text-dim); }
.lr-file[hidden] { display: none; }
.lr-bar .lr-file .btn { min-height: 36px; padding: 0 12px; font-size: 15px; }
.lr-file code { overflow-wrap: anywhere; user-select: all; }
.lr-gap { width: 12px; }
.lr-note { grid-column: 1 / -1; display: flex; align-items: center; gap: 10px; font-size: 17px; }
.lr-note input { flex: 1; min-width: 0; height: 44px; font-size: 17px; }
/* the path of the object: beside the text, and where there is room beside the buttons too; it takes its height from them */
.lr-path { position: relative; min-height: 84px; border-radius: var(--radius); overflow: hidden; }
.lr-path:has(svg) { background: var(--canvas-bg); box-shadow: inset 0 0 0 1px var(--border-strong); }
.lr-path > svg { position: absolute; inset: 0; }
.lr-path p { margin: 0; padding: 8px 12px; font-size: 17px; line-height: 1.4; color: var(--text-dim); }
.lr-path polyline, .lr-path polygon, .lr-path path { fill: none; stroke-linejoin: round; stroke-linecap: round; }
.lr-path .lp-other { stroke: var(--text-faint); stroke-width: 2; fill: none; }
.lr-path .lp-box { stroke: var(--text-dim); stroke-width: 1.5; fill: none; }
.lr-path .lp-line { stroke: var(--text); stroke-width: 3; }
.lr-path .lp-second { stroke-dasharray: 7 6; }
.lr-path .lp-now { stroke: var(--accent); stroke-width: 4; fill: color-mix(in srgb, var(--accent) 22%, transparent); }
.lr-path .lp-now.lp-second { stroke: var(--text); stroke-width: 3; fill: none; }
.lr-path .lp-expected { stroke: var(--text-dim); stroke-width: 2.5; stroke-dasharray: 2 6; }
.lr-path .lp-gap { stroke: var(--accent); stroke-width: 5; stroke-dasharray: 1 10; }
.lr-path .lp-mark { stroke: var(--accent); stroke-width: 5; }
/* a case without a label: the boxes of each model in its colour */
.lr-path .lp-model { --model: var(--dark); }
[data-theme=light] .lr-path .lp-model { --model: var(--light); }
.lr-path .lp-model .lp-box { stroke: var(--model); opacity: 0.55; }
.lr-path .lp-model .lp-line { stroke: var(--model); stroke-width: 2; }
.lr-path .lp-model .lp-now { stroke: var(--model); fill: color-mix(in srgb, var(--model) 18%, transparent); }
.lr-path text { font-size: 18px; fill: var(--text); }
.lr-path .lp-text { font-weight: 600; }
.lr-path path.lp-scale { stroke: var(--text-dim); stroke-width: 2.5; }
.lr-path text.lp-scale { fill: var(--text-dim); }
.lr-bar:has(.lr-path:not([hidden])) { grid-template-columns: minmax(0, 1fr) minmax(300px, 420px); }
.lr-bar:has(.lr-path:not([hidden])) .lr-text { grid-column: 1; align-content: start; }
.lr-path { grid-column: 2; grid-row: 1; }
.lr-path ~ .lr-keys, .lr-bar > .lr-keys { grid-column: 1 / -1; }
@media (min-width: 1680px) {
  .lr-bar:has(.lr-path:not([hidden])) { grid-template-columns: auto minmax(300px, 1fr); }
  .lr-bar:has(.lr-path:not([hidden])) .lr-text { width: 0; min-width: 100%; }
  .lr-path { grid-row: 1 / span 2; min-height: 94px; }
  .lr-bar:has(.lr-path:not([hidden])) > .lr-keys, .lr-bar:has(.lr-path:not([hidden])) > .lr-note { grid-column: 1; }
}
@media (max-width: 1300px) { .lr-bar .btn { padding: 0 12px; } .lr-bar .lr-answer { min-width: 140px; } .lr-gap { width: 0; } }
/* narrow: the camera and the bird's-eye view stay side by side, so that the object is seen in both without scrolling */
@media (max-width: 1100px) {
  .judging .player-main.player-stage:not(.player-split) { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); grid-template-areas: "cam bev" "orbit bev" "side side"; }
  .judging .player-stage .stage-bev { height: 340px; align-self: start; }
  .judging .player-stage .stage-orbit { height: 240px; }
}
`));
}
