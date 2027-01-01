// @ts-check
/** Styles of the sensor player (tabs/ext/player.js), added to the page once. */
import { h } from '../../core/util.js';
import { HEALTH_CSS } from './player_health.js';

const STYLE_ID = 'player-ext-styles';
export function injectStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const css = `
.tab.player { overflow: auto; }
.player .tab-head { flex-wrap: wrap; }
.player-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; }
.player-title { font-weight: 600; margin-right: 4px; }
.player-filters { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.player-filter { display: inline-flex; align-items: center; gap: 3px; padding: 1px 4px; border: 1px solid var(--border); border-radius: var(--radius); }
.player-body { padding: 8px; display: flex; flex-direction: column; gap: 8px; position: relative; }
.player-main { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(300px, 380px); gap: 8px; height: 520px; }
.player-main.one-view { grid-template-columns: minmax(0, 1fr) minmax(300px, 380px); }
.player-main.player-split { display: block; }
.player-views { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; height: 100%; padding-right: 4px; box-sizing: border-box; }
.player-main.player-split.one-view .player-views { grid-template-columns: minmax(0, 1fr); }
.player-main.player-split .player-side { padding-left: 4px; }
.player-main { position: relative; }
.player-buffering { position: absolute; left: 50%; top: 45%; transform: translate(-50%, -50%); z-index: 6; padding: 8px 14px; border-radius: 999px; background: color-mix(in srgb, var(--canvas-bg) 88%, transparent);
  border: 0.5px solid var(--border-strong); color: var(--text); font-size: var(--fs-sm); font-variant-numeric: tabular-nums; }
.player-view { position: relative; min-width: 0; min-height: 0; }
.player-view[hidden] { display: none; }
.player-main.swapped .stage-orbit { order: 1; }
.player-main.swapped .stage-bev { order: 2; }
.player-main.swapped .player-side { order: 3; }
.view-fs-btn.view-swap-btn { right: 38px; }
.player-main.one-view .view-swap-btn, .is-maximized > .view-swap-btn { display: none; }
.player-view > .bev { height: 100%; }
.player-side { overflow-y: auto; min-width: 0; }
.player-side .kv { font-size: var(--fs-xs); }
.player-legends { display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: center; font-size: var(--fs-xs); }
.player-legend { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; }
.player-legend-title { font-family: var(--font-mono); color: var(--text-dim); }
.player-ramp { display: inline-block; width: 160px; height: 10px; border-radius: 2px; border: 1px solid var(--border); }
.player-cams { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 6px; }
.player-cams[data-size="S"] { grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); }
.player-cams[data-size="L"] { grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); }
.player-cams.focused { grid-template-columns: minmax(0, 1fr); }
.player-cams .cam[hidden] { display: none; }
.player-cams.hero-layout { align-items: start; }
.player-cams.free-layout { display: flex; flex-wrap: wrap; align-items: flex-start; }
.player-cams.free-layout .cam { flex: none; max-width: 100%; }
.player-cams.cam-grid-surround { align-items: start; }
.player-cams.cam-grid-surround .cam-grip { display: none; }
.player-cams-rest { margin-top: 6px; }
.player-cambar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; font-size: var(--fs-sm); }
.player-cambar[hidden] { display: none; }
.player-cambar .cam-sep { width: 1px; height: 16px; background: var(--border); }
.player-cambar .cam-hint { font-size: var(--fs-xs); margin-left: auto; }
.cam-toggle { gap: 3px; cursor: pointer; }
.player-main { resize: vertical; overflow: hidden; min-height: 260px; }
.view-fs-btn { position: absolute; top: 6px; right: 6px; z-index: 3; border: 1px solid var(--border); background: color-mix(in srgb, var(--bg-1) 80%, transparent);
  color: var(--text-dim); border-radius: 6px; width: 24px; height: 22px; cursor: pointer; font-size: 13px; line-height: 1; opacity: .6; }
.view-fs-btn:hover, .view-fs-btn:focus-visible { opacity: 1; color: var(--text); }

.player-cams[hidden] { display: none; }
.player-stats-head, .player-stats-sub { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin-bottom: 4px; }
.player-stats-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 10px; }
.player-chart { position: relative; min-width: 0; }
.player-hint { border-left: 3px solid var(--warn); background: var(--bg-2); padding: 4px 8px; margin: 6px 0; border-radius: var(--radius-sm); font-size: var(--fs-sm); }
.player-hint summary { cursor: pointer; }
.player-hint-sub { margin-top: 3px; color: var(--text-dim); font-size: var(--fs-xs); }
.player-warn { color: var(--warn); font-size: var(--fs-xs); margin-bottom: 4px; }
.player-notice[hidden] { display: none; }
.player-table-wrap { max-height: 320px; overflow: auto; }
.orbit-canvas { display: block; cursor: grab; }
@media (max-width: 1100px) { .player-main, .player-main.one-view { grid-template-columns: minmax(0, 1fr); height: auto; } .player-view { height: 420px; } .player-stats-grid { grid-template-columns: minmax(0, 1fr); } }
`;
  document.head.append(h('style', { id: STYLE_ID }, css + HEALTH_CSS));
}
