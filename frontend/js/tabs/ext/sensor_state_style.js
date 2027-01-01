// @ts-check
/** Styles of the sensor state layer and of the stage arrangement of the Sensor Player, added to the page once. */
import { h } from '../../core/util.js';

const STYLE_ID = 'sensor-state-styles';

export function injectSensorStateStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
/* stage: camera over 3D, the bird's-eye view beside them, the facts on the right; everything else below in one section */
.player.stage .tab-toolbar { display: none; }
.player.stage.show-controls .tab-toolbar { display: flex; }
.player.stage:not(.show-controls) .player-toolbar .adv { display: none; }
.player.stage .player-body { overflow-y: auto; min-height: 0; flex: 1; padding: 8px 10px 10px; }
.player-main.player-stage { display: grid; resize: none; gap: 8px; grid-template-columns: minmax(0, var(--stage-cam, 1.55fr)) minmax(0, 1fr) var(--stage-side, 340px);
  grid-template-rows: var(--stage-row, auto) minmax(0, 1fr); grid-template-areas: "cam bev side" "orbit bev side"; flex: none; }
.player-main.player-stage.one-view .stage-orbit { grid-area: bev; }
.player-main.player-stage.player-split { display: block; }
.player-main.player-stage.player-split .player-views { grid-template-columns: minmax(0, var(--stage-cam, 1.55fr)) minmax(0, 1fr); grid-template-rows: var(--stage-row, auto) minmax(0, 1fr); grid-template-areas: "cam bev" "orbit bev"; }
.stage-tag { font-size: var(--fs-xs); color: var(--text-dim); border: 0.5px solid var(--border-strong); border-radius: 999px; padding: 1px 8px; white-space: nowrap; }
.stage-tag.on { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 45%, transparent); }
/* dividers: they lie in the gaps of the grid */
.pane-grip { display: none; z-index: 4; touch-action: none; border-radius: 4px; outline: none; position: relative; }
.player-stage .pane-grip { display: block; }
.pane-grip::after, .player-stage > .split-pane > .split-handle::after { content: ''; position: absolute; inset: 0; margin: auto; width: 3px; height: 36px; border-radius: 2px; background: var(--border-strong); transition: background .12s; }
.pane-grip-row::after { width: 36px; height: 3px; }
.pane-grip:hover::after, .pane-grip:focus-visible::after, .pane-grip.dragging::after { background: var(--accent); }
.pane-grip:focus-visible { box-shadow: 0 0 0 2px var(--focus); }
.pane-grip-cam { grid-area: 1 / 1 / -1 / 2; justify-self: end; width: 8px; margin-right: -8px; cursor: col-resize; }
.pane-grip-row { grid-area: cam; align-self: end; height: 8px; margin-bottom: -8px; cursor: row-resize; }
.pane-grip-side { grid-area: side; justify-self: start; width: 8px; margin-left: -8px; cursor: col-resize; }
.player-stage.one-view .pane-grip-row { display: none; }
.player-stage > .split-pane > .split-handle { position: relative; background: transparent; }
.player-stage > .split-pane > .split-handle:hover::after, .player-stage > .split-pane > .split-handle:focus-visible::after, .player-stage > .split-pane.dragging > .split-handle::after { background: var(--accent); }
.stage-cam > .cam:not(.is-maximized) { max-width: var(--stage-image, none); margin-inline: auto; }
.player.stage .player-focus .field { display: none; }
.player-stage .stage-cam { grid-area: cam; min-width: 0; position: relative; }
.player-stage .stage-bev { grid-area: bev; }
.player-stage .stage-orbit { grid-area: orbit; }
.player-stage .player-side { grid-area: side; }
.player-stage.swapped:not(.one-view) .stage-bev { grid-area: orbit; }
.player-stage.swapped:not(.one-view) .stage-orbit { grid-area: bev; }
.player-stage .player-view.panel, .player-stage .stage-cam .cam-viewport { border-radius: 10px; overflow: hidden; }
.player-stage .bev-hud { opacity: 0; transition: opacity .15s; }
.player-stage .player-view:hover .bev-hud { opacity: 1; }
.stage-cam[hidden] { display: none; }
.stage-cam .cam { width: auto !important; }
.stage-cam .cam-title { position: absolute; z-index: 3; right: 6px; bottom: 6px; padding: 0; min-height: 0; }
.stage-cam .cam-title-text { display: none; }
.stage-cam .cam-tools { background: color-mix(in srgb, var(--canvas-bg) 78%, transparent); border-radius: 7px; padding: 2px; }
.stage-cam .cam-grip { display: none; }
.stage-ring { display: grid; gap: 4px; align-items: center; max-width: var(--stage-image, none); margin-inline: auto; }
.stage-ring[hidden] { display: none; }
.stage-ring .cam { min-width: 0; }
.stage-ring .cam:not(.is-maximized) { position: relative; width: var(--ring-share, 100%) !important; justify-self: center; }
.stage-ring .cam:not(.is-maximized)::before { content: attr(data-side); position: absolute; z-index: 2; left: 6px; bottom: 6px; padding: 2px 6px; border-radius: 6px; font: 500 var(--fs-xs)/1.2 var(--font-ui); color: var(--text); background: color-mix(in srgb, var(--canvas-bg) 78%, transparent); pointer-events: none; }
.stage-ring .cam-tools { opacity: 0; transition: opacity .15s; }
.stage-ring .cam:hover .cam-tools, .stage-ring .cam:focus-within .cam-tools, .stage-ring .cam.is-maximized .cam-tools { opacity: 1; }
@media (hover: none) { .stage-ring .cam-tools { opacity: 1; } }
.stage-ring:not([hidden]) ~ .stage-cams { max-width: 30%; }
.stage-ring:not([hidden]) ~ .stage-cams .stage-fc1 { flex-wrap: wrap; margin-left: 0; padding-left: 0; border-left: 0; }
.stage-cams { position: absolute; z-index: 3; left: 8px; top: 8px; display: flex; gap: 2px; background: color-mix(in srgb, var(--canvas-bg) 78%, transparent); border-radius: 8px; padding: 2px; }
.stage-cams button { border: 0; background: transparent; color: var(--text-dim); font: 500 var(--fs-xs)/1 var(--font-ui); padding: 5px 8px; border-radius: 6px; cursor: pointer; }
.stage-cams button:hover { color: var(--text); }
.stage-cams button.on { background: var(--fill-hover); color: var(--text); }
.stage-cams button.auto::before { content: ""; display: inline-block; width: 5px; height: 5px; border-radius: 50%; background: var(--accent); margin-right: 5px; vertical-align: 1px; }
.stage-cams { flex-wrap: wrap; max-width: calc(100% - 16px); box-sizing: border-box; }
.stage-fc1 { display: inline-flex; gap: 2px; margin-left: 4px; padding-left: 6px; border-left: 1px solid var(--border); }
.stage-cams button:focus-visible { outline: 2px solid var(--focus); }
.player-more > summary { cursor: pointer; color: var(--text-dim); font-size: var(--fs-sm); padding: 5px 2px; width: max-content; }
.player-more > summary:hover { color: var(--text); }
.player-more:not([open]) { flex: none; }
.player-more-body { display: flex; flex-direction: column; gap: 8px; }
:root[data-player-stage] .app { --inspector-w: 0px; }
:root[data-player-stage] .inspector { display: none; }

/* bar */
.ss-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; min-height: 30px; font-size: var(--fs-sm); flex: none; }
.ss-part { display: contents; }
.ss-bar[hidden], .ss-setup[hidden], .ss-card-host[hidden], .ss-table-host[hidden] { display: none; }
.ss-bar .btn.active { background: color-mix(in srgb, var(--accent) 24%, transparent); }
.ss-note { color: var(--text-dim); }
.ss-chip { --chip-color: var(--accent); }
.ss-switch { cursor: pointer; }
.ss-legend { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 2px; }
.ss-key { display: inline-flex; align-items: center; gap: 6px; height: 24px; padding: 0 8px; border: 0; border-radius: 7px; background: transparent; color: var(--text); font: 400 var(--fs-sm)/1 var(--font-ui); cursor: pointer; }
.ss-key:not(.ss-key-static):hover { background: var(--fill); }
.ss-key.on { background: var(--fill-hover); }
.ss-key.off, .ss-key.none { color: var(--text-dim); }
.ss-key.off .ss-swatch { opacity: .4; }
.ss-judged { font-size: var(--fs-xs); margin-left: 4px; white-space: nowrap; }
.ss-hidden-note { display: inline-flex; align-items: center; gap: 8px; color: var(--text-dim); }
.ss-retry { display: flex; align-items: center; gap: 10px; }
.ss-key b { font-weight: 600; font-variant-numeric: tabular-nums; color: var(--text-dim); }
.ss-key:focus-visible { outline: 2px solid var(--focus); }
.ss-swatch { display: inline-block; flex: none; width: 11px; height: 11px; border-radius: 3px; border: 1.6px solid var(--c); background: color-mix(in srgb, var(--c) 45%, transparent); box-sizing: border-box; }
.ss-swatch.dashed { border-style: dashed; background: color-mix(in srgb, var(--c) 14%, transparent); }
.ss-ramp { display: inline-block; width: 150px; height: 8px; border-radius: 4px; margin: 0 6px; }

/* facts card */
.ss-card-host { display: flex; flex-direction: column; gap: 12px; padding: 12px 14px; background: var(--bg-1); border-radius: 10px; font-size: var(--fs-sm); }
.ss-title { display: flex; align-items: baseline; gap: 8px; font-size: var(--fs-lg); font-weight: 650; letter-spacing: -.01em; }
.ss-sub { font-size: var(--fs-xs); font-weight: 400; color: var(--text-dim); margin-left: auto; }
.ss-head { display: flex; flex-direction: column; gap: 8px; }
.ss-verdict { display: flex; align-items: center; gap: 8px; font-size: var(--fs-md); }
.ss-verdict .dim { margin-left: auto; font-variant-numeric: tabular-nums; }
.ss-hider { display: flex; justify-content: space-between; border: 0; border-radius: 7px; background: var(--fill); color: var(--text); padding: 6px 10px; font: 400 var(--fs-sm)/1.3 var(--font-ui); cursor: pointer; text-align: left; }
.ss-hider:hover { background: var(--fill-hover); }
.ss-ext { color: var(--text-dim); font-size: var(--fs-xs); border-left: 2px dashed var(--border-strong); padding-left: 8px; }
.ss-tiles { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 12px; margin-top: 2px; }
.ss-tile { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.ss-tile span { color: var(--text-dim); font-size: var(--fs-xs); }
.ss-tile b { font-size: var(--fs-md); font-weight: 600; font-variant-numeric: tabular-nums; }
.ss-tile i, .ss-kv i { font-style: normal; font-weight: 400; color: var(--text-dim); margin-left: 3px; }
.ss-unknown, .ss-tile b.ss-unknown { color: var(--text-faint); font-style: italic; font-weight: 400; }
.ss-sec { color: var(--text-dim); font-size: var(--fs-xs); margin-bottom: 6px; }
.ss-claim { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.ss-claim th { font-weight: 400; color: var(--text-dim); font-size: var(--fs-xs); text-align: right; padding: 0 0 4px; }
.ss-claim th:first-child, .ss-claim td:first-child { text-align: left; }
.ss-claim td { text-align: right; padding: 3px 0; border-top: 0.5px solid var(--border); }
.ss-ok { color: var(--ok); }
.ss-diff { color: var(--warn); }
.ss-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 7px; background: var(--text); }
.ss-dot-radar { background: #ffb347; }
.ss-why { margin-top: 6px; color: var(--text-dim); font-size: var(--fs-xs); }
.ss-why summary { cursor: pointer; }
.ss-why ul { margin: 4px 0 0; padding-left: 16px; }
.ss-strip-canvas { display: block; cursor: pointer; }
.ss-strip-info { color: var(--text-dim); font-size: var(--fs-xs); margin-top: 4px; min-height: 14px; font-variant-numeric: tabular-nums; }
.ss-facts { display: flex; flex-direction: column; }
.ss-set { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; padding: 6px 0; } .ss-set .select { max-width: 130px; }
.ss-slines { display: grid; gap: 2px; padding: 2px 0 6px; font-size: var(--fs-sm); } .ss-sline { display: grid; grid-template-columns: 112px minmax(0, 1fr); gap: 8px; } .ss-sline span:first-child { color: var(--text-dim); } .ss-sline.off { opacity: .6; }
.ss-chg { font-weight: 650; }
.ss-group { border-top: 0.5px solid var(--border); padding: 7px 0; }
.ss-group summary { cursor: pointer; font-weight: 600; display: flex; list-style: none; }
.ss-group summary::after { content: "›"; color: var(--text-faint); margin-left: 8px; transition: transform .15s; }
.ss-group[open] summary::after { transform: rotate(90deg); }
.ss-group summary .dim { margin-left: auto; font-weight: 400; font-size: var(--fs-xs); }
.ss-group summary:not(:has(.dim))::after { margin-left: auto; }
.ss-kv { display: grid; grid-template-columns: minmax(0, auto) minmax(0, 1fr); gap: 4px 12px; margin: 6px 0 0; }
.ss-kv dt { color: var(--text-dim); cursor: help; }
.ss-kv dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
.ss-kv dd small { display: block; font-size: var(--fs-xs); font-style: normal; }
.ss-link { border: 0; background: none; padding: 0; color: var(--accent); font: inherit; cursor: pointer; }
.ss-link:hover { text-decoration: underline; }
.ss-hint { color: var(--text-dim); margin: 0; line-height: 1.6; }
.ss-hint kbd { font: var(--fs-xs)/1 var(--font-mono); border: 0.5px solid var(--border-strong); border-radius: 4px; padding: 1px 5px; }
.ss-sidebox { margin-top: 8px; }
.ss-sidebox > summary { cursor: pointer; color: var(--text-dim); font-size: var(--fs-sm); padding: 4px 2px; }
.ss-sidebox.plain > summary { display: none; }

/* table */
.ss-table-host { flex: none; height: var(--ss-table-h, 280px); display: flex; flex-direction: column; background: var(--bg-1); border-radius: 10px; overflow: hidden; }
.ss-table-head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; padding: 7px 10px; border-bottom: 0.5px solid var(--border); font-size: var(--fs-sm); flex: none; }
.ss-filters { display: flex; flex-basis: 100%; flex-wrap: wrap; align-items: center; gap: 6px; }
.ss-facet { height: 24px; font-size: var(--fs-sm); max-width: 150px; color: var(--text-dim); }
.ss-facet.set { color: var(--text); border-color: var(--accent); }
.ss-num { width: 60px; height: 24px; }
.ss-pages { display: inline-flex; align-items: center; gap: 4px; color: var(--text-dim); font-variant-numeric: tabular-nums; }
.ss-table-scroll { overflow: auto; flex: 1; min-height: 0; outline: none; }
.ss-table-scroll:focus-visible { box-shadow: inset 0 0 0 2px var(--ring); }
.ss-table-scroll > .ss-hint { padding: 14px; }
.ss-table { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); }
.ss-table th { position: sticky; top: 0; z-index: 1; background: var(--bg-1); text-align: left; font-weight: 500; color: var(--text-dim); padding: 5px 10px; cursor: pointer; white-space: nowrap; box-shadow: inset 0 -0.5px 0 var(--border-strong); }
.ss-table th:hover { color: var(--text); }
.ss-table .r { text-align: right; font-variant-numeric: tabular-nums; }
.ss-table td { padding: 3px 10px; height: 24px; white-space: nowrap; border-bottom: 0.5px solid var(--border); box-sizing: border-box; }
.ss-table td .ss-swatch { margin-right: 7px; vertical-align: -1px; }
.ss-table tbody tr { cursor: pointer; }
.ss-table tbody tr:hover { background: var(--fill); }
.ss-table tbody tr.on { background: color-mix(in srgb, var(--accent) 26%, transparent); }
.ss-table tbody tr.cursor { box-shadow: inset 2px 0 0 var(--accent); }
.ss-sort { display: inline-block; width: 10px; margin-left: 3px; }

/* first start and settings */
.player.setting-up .player-body > :not(.ss-setup), .player.setting-up > :not(.player-body) { display: none !important; }
.player.setting-up .ss-setup { padding-top: 8vh; }
.ss-setup { flex: none; display: grid; justify-items: center; padding: 18px 0; }
.ss-form { width: min(640px, 100%); display: flex; flex-direction: column; gap: 12px; background: var(--bg-1); border-radius: 12px; box-shadow: var(--shadow); padding: 20px 22px; box-sizing: border-box; }
.ss-form p { margin: 0; }
.ss-form-row { display: flex; flex-direction: column; gap: 5px; }
.ss-form-row small { color: var(--text-dim); margin-left: 8px; font-size: var(--fs-xs); }
.ss-form-row .input { width: 100%; box-sizing: border-box; height: 30px; font-family: var(--font-mono); font-size: var(--fs-sm); }
.ss-form-msg { color: var(--warn); min-height: 16px; font-size: var(--fs-sm); }
.ss-form code { display: block; margin-top: 6px; padding: 8px; border-radius: 6px; background: var(--field); font-size: var(--fs-xs); overflow-wrap: anywhere; user-select: all; }
.ss-form-actions { display: flex; justify-content: flex-end; gap: 8px; }
@media (max-width: 1100px) {
  .player-main.player-stage { grid-template-columns: minmax(0, 1fr); grid-template-areas: "cam" "bev" "orbit" "side"; grid-template-rows: auto; height: auto !important; }
  .player-stage .player-view { height: 420px; }
}
`));
}
