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
.lr-bar { flex: none; display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px 20px; padding: 12px 16px 14px; background: var(--bg-1); border-top: 1px solid var(--border-strong); }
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
/* room for the path of the object (docs/improvement_plans/topics/designs/DQ-2_review_queue.md, step 4) */
.lr-path { min-width: 320px; }
@media (max-width: 1300px) { .lr-bar { grid-template-columns: minmax(0, 1fr); } .lr-path { grid-row: 2; } .lr-bar .btn { padding: 0 12px; } .lr-bar .lr-answer { min-width: 140px; } .lr-gap { width: 0; } }
/* narrow: the camera and the bird's-eye view stay side by side, so that the object is seen in both without scrolling */
@media (max-width: 1100px) {
  .judging .player-main.player-stage:not(.player-split) { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); grid-template-areas: "cam bev" "orbit bev" "side side"; }
  .judging .player-stage .stage-bev { height: 340px; align-self: start; }
  .judging .player-stage .stage-orbit { height: 240px; }
}
`));
}
