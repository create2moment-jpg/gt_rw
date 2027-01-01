// @ts-check
/** Styles of the result layers in the Sensor Player (result_layers.js, result_layers_panel.js), added to the page once. */
import { h } from '../../core/util.js';

const STYLE_ID = 'result-layers-styles';

export function injectResultLayersStyles() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, `
.rl-chip { --chip-color: var(--accent); }
.rl-bar[hidden], .rl-panel[hidden], .rl-strip-host[hidden], .rl-card[hidden], .rl-note[hidden] { display: none; }
/* the models take the place of the stored facts: one legend at a time */
.player.layers-on .ss-bar { display: none; }
.player.layers-on .ss-card-host { padding-top: 10px; }

.rl-bar { display: flex; flex-direction: column; gap: 6px; font-size: var(--fs-sm); flex: none; }
.rl-which, .rl-how { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; min-height: 28px; }
.rl-which { background: var(--bg-1); border-radius: 10px; padding: 6px 10px; }
.rl-how { padding: 0 2px; }
.rl-only { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.rl-only > .rl-hint { margin-right: 2px; }
.rl-who { display: inline-flex; align-items: stretch; height: 26px; box-sizing: border-box; border: 1px solid var(--border-strong); border-radius: 999px; overflow: hidden; transition: background-color .15s, border-color .15s; }
.rl-who button { display: inline-flex; align-items: center; gap: 6px; border: 0; background: none; color: var(--text); font: inherit; cursor: pointer; white-space: nowrap; }
.rl-who button:hover { background: color-mix(in srgb, var(--rl) 12%, transparent); }
.rl-who button:focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; border-radius: 999px; }
.rl-who b { font-weight: 600; font-variant-numeric: tabular-nums; }
.rl-who-has { padding: 0 6px 0 8px; }
.rl-who .rl-who-not { padding: 0 10px 0 6px; color: var(--text-dim); font-size: var(--fs-xs); }
.rl-tick { flex: none; width: 15px; height: 15px; box-sizing: border-box; border: 1.6px solid var(--rl); border-radius: 4.5px; display: grid; place-content: center; }
.rl-tick::after { content: ''; width: 9px; height: 9px; background: var(--bg-1); clip-path: polygon(14% 44%, 0 62%, 42% 100%, 100% 16%, 82% 2%, 39% 66%); transform: scale(0); transition: transform .12s; }
.rl-who.has .rl-tick { background: var(--rl); }
.rl-who.has .rl-tick::after { transform: none; }
.rl-who.has { background: color-mix(in srgb, var(--rl) 16%, transparent); border-color: color-mix(in srgb, var(--rl) 70%, transparent); }
.rl-who.not { border-style: dashed; border-color: var(--text-dim); }
.rl-who.not .rl-who-not { background: var(--text); color: var(--bg-1); font-weight: 650; }
.rl-who.not .rl-who-has span, .rl-who.not .rl-who-has b { text-decoration: line-through; color: var(--text-dim); }
.rl-empty { border: 0; background: none; padding: 2px 6px; font: inherit; color: var(--accent); cursor: pointer; border-radius: 6px; }
.rl-empty[hidden] { display: none; }
.rl-empty:hover { text-decoration: underline; }
.rl-words { color: var(--text-dim); white-space: nowrap; font-variant-numeric: tabular-nums; }
.rl-analyse { width: 100%; margin-top: 8px; }
.rl-words b { color: var(--text); }
@media (prefers-reduced-motion: reduce) { .rl-who, .rl-tick::after { transition: none; } }
@media (forced-colors: active) { .rl-who.has .rl-tick { background: Highlight; forced-color-adjust: none; } .rl-who.not .rl-who-not { border: 2px solid Highlight; } }
.rl-layers { display: inline-flex; gap: 6px; }
.rl-bar .select { height: 24px; font-size: var(--fs-sm); }
.rl-dialog { width: min(1080px, 92vw); max-height: 84vh; padding: 14px 18px 16px; border: 0.5px solid var(--border-strong); border-radius: 14px; background: var(--bg-1); color: var(--text); box-shadow: var(--shadow); font-size: var(--fs-sm); overflow: auto; }
.rl-dialog::backdrop { background: rgba(0, 0, 0, .5); }
.rl-dialog-body { margin-top: 8px; }
.rl-steps { display: inline-flex; align-items: center; gap: 2px; font-variant-numeric: tabular-nums; }
.rl-steps span { min-width: 92px; text-align: center; }
.rl-steps .btn { font-size: 16px; line-height: 1; }
.rl-legend { display: inline-flex; flex-wrap: wrap; gap: 4px 14px; color: var(--text-dim); }
.rl-key { display: inline-flex; align-items: center; gap: 6px; }
.rl-hint { color: var(--text-dim); font-size: var(--fs-xs); }
.rl-hint kbd { font: var(--fs-xs)/1 var(--font-mono); border: 0.5px solid var(--border-strong); border-radius: 4px; padding: 1px 5px; }

.rl-pip { display: inline-block; flex: none; width: 9px; height: 9px; box-sizing: border-box; border-radius: 50%; border: 1.6px solid var(--rl, var(--text)); }
.rl-pip.full { background: var(--rl, var(--text)); }
.rl-pip.half { background: linear-gradient(90deg, var(--rl, var(--text)) 50%, transparent 50%); }
.rl-pip.other { background: radial-gradient(circle, var(--rl, var(--text)) 0 1.7px, transparent 2.2px); }
.rl-pip.none { height: 0; border-width: 0 0 1.6px; border-radius: 0; opacity: .7; }
.rl-pip.cross { border: 0; border-radius: 0; background: linear-gradient(45deg, transparent 42%, var(--text) 42% 58%, transparent 58%), linear-gradient(-45deg, transparent 42%, var(--text) 42% 58%, transparent 58%); }

.rl-panel { display: flex; flex-direction: column; gap: 8px; margin-bottom: 8px; font-size: var(--fs-sm); }
.rl-panel > section, .rl-card { background: var(--bg-1); border-radius: 10px; padding: 10px 12px; }
.rl-head { display: flex; align-items: center; gap: 6px; min-height: 26px; }
.rl-head b, .rl-card-title b { font-size: var(--fs-md); font-weight: 650; }
.rl-head .select { height: 24px; font-size: var(--fs-sm); }
.rl-line { display: grid; grid-template-columns: minmax(0, 1fr) 34px 42px 38px 24px; align-items: center; gap: 4px; min-height: 28px; }
.rl-cols { min-height: 20px; color: var(--text-dim); font-size: var(--fs-xs); }
.rl-n { text-align: right; font-variant-numeric: tabular-nums; }
.rl-row { border-top: 0.5px solid var(--border); }
.rl-row.solo { background: color-mix(in srgb, var(--accent) 12%, transparent); }
.rl-name { display: flex; align-items: center; gap: 6px; min-width: 0; cursor: pointer; }
.rl-name b { direction: rtl; text-align: left; font-weight: 550; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rl-name input { margin: 0; flex: none; }
.rl-no { flex: none; min-width: 8px; color: var(--text-dim); font-size: var(--fs-xs); font-variant-numeric: tabular-nums; }
.rl-tag { flex: none; color: var(--warn); font-size: var(--fs-xs); font-variant-numeric: tabular-nums; }
.rl-gone { --rl: var(--warn); opacity: 1; }
.rl-gone[hidden] { display: none; }
.rl-swatch { flex: none; }
.rl-line .rl-swatch { width: 18px; }
.rl-details { padding: 2px 0 10px 20px; display: flex; flex-direction: column; gap: 4px; }
.rl-full { font-weight: 600; overflow-wrap: anywhere; }
.rl-base { display: flex; align-items: center; gap: 8px; margin-top: 8px; color: var(--text-dim); font-size: var(--fs-xs); font-variant-numeric: tabular-nums; }
.rl-groups { display: flex; gap: 6px; margin-top: 6px; }
.rl-group { flex: 1; display: flex; align-items: baseline; justify-content: center; gap: 6px; padding: 5px 6px; border: 1px solid var(--border-strong); border-radius: 8px; background: none; color: var(--text); font: inherit; cursor: pointer; }
.rl-group b { font-weight: 650; font-variant-numeric: tabular-nums; }
.rl-group span { color: var(--text-dim); font-size: var(--fs-xs); }
.rl-group:hover:enabled { background: color-mix(in srgb, var(--accent) 8%, transparent); }
.rl-group.on { background: color-mix(in srgb, var(--accent) 20%, transparent); border-color: var(--accent); }
.rl-group:disabled { opacity: .5; cursor: default; }
.rl-group:focus-visible { outline: 2px solid var(--focus); outline-offset: 1px; }
.rl-groups[hidden] { display: none; }
.rl-row-limit { display: flex; align-items: center; gap: 8px; color: var(--text-dim); font-size: var(--fs-xs); min-height: 24px; }
.rl-row-limit input { flex: 1; min-width: 60px; max-width: 150px; height: 14px; margin: 0; accent-color: var(--rl); }
.rl-limit-value { color: var(--text); font-variant-numeric: tabular-nums; min-width: 26px; }
.rl-row.off .rl-line, .rl-row.gone .rl-name b { color: var(--text-dim); }
.rl-row.off .rl-swatch, .rl-row.gone .rl-swatch { opacity: .45; }
.rl-note { color: var(--text-dim); padding: 8px 0 2px; line-height: 1.45; }
.rl-tracks { margin-top: 10px; padding-top: 8px; border-top: 0.5px solid var(--border); }
.rl-track-title { color: var(--text-dim); font-size: var(--fs-xs); }
.rl-track { margin-top: 6px; }
.rl-track-say { line-height: 1.4; }
.rl-track-say b { display: block; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rl-track-say.none { color: var(--text-dim); }
.rl-track-bar { position: relative; display: flex; gap: 1px; height: 12px; margin-top: 4px; border-radius: 4px; overflow: hidden; background: var(--bg-3, rgba(128, 128, 128, .18)); }
.rl-track-part { flex: 1 1 0; min-width: 2px; padding: 0; border: 0; background: transparent; cursor: pointer; }
.rl-track-part.track { background: var(--rl); }
.rl-track-part.far { background: repeating-linear-gradient(90deg, var(--rl) 0 2px, transparent 2px 4px); }
.rl-track-part.odd { opacity: .5; }
.rl-track-part.new { box-shadow: inset 0 0 0 1.5px var(--rl); }
.rl-track-part.gap { background: repeating-linear-gradient(135deg, transparent 0 3px, var(--text-faint) 3px 4px); }
.rl-track-part:hover, .rl-track-part:focus-visible { filter: brightness(1.25); outline: 1px solid var(--text); outline-offset: -1px; }
.rl-track-now { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--text); pointer-events: none; }
.rl-more { width: 100%; margin-top: 8px; }
.rl-others { margin-top: 10px; padding-top: 8px; border-top: 0.5px solid var(--border); }
.rl-others[hidden] { display: none; }
.rl-others-head { color: var(--text-dim); font-size: var(--fs-sm); }
button.rl-others-head { width: 100%; padding: 0; border: 0; background: none; font: inherit; text-align: left; cursor: pointer; }
button.rl-others-head::after { content: ' ›'; }
button.rl-others-head[aria-expanded='true']::after { content: ' ⌄'; }
button.rl-others-head:hover { color: var(--text); }
.rl-other { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; align-items: center; padding: 5px 0; }
.rl-other b, .rl-other small { display: block; overflow-wrap: anywhere; }
.rl-other b { font-weight: 600; font-size: var(--fs-sm); }
.rl-other small { color: var(--text-dim); font-size: var(--fs-xs); }
.rl-edit { display: flex; flex-direction: column; gap: 8px; padding: 8px 0 4px; }
.rl-edit .input { width: 100%; box-sizing: border-box; }
.rl-edit-row { display: flex; gap: 6px; }
.rl-edit .ss-kv { font-size: var(--fs-xs); margin: 0; }
.rl-slots { display: flex; gap: 7px; }
.rl-slots button { width: 18px; height: 18px; border-radius: 50%; border: 0; padding: 0; cursor: pointer; }
.rl-slots button:disabled { opacity: .25; cursor: not-allowed; }
.rl-row-config { color: var(--text-dim); font-size: var(--fs-xs); overflow-wrap: anywhere; }
.rl-slots button.on { box-shadow: 0 0 0 2px var(--bg-1), 0 0 0 3.5px var(--text); }
.rl-slots button:focus-visible { outline: 2px solid var(--focus); outline-offset: 3px; }

.rl-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; table-layout: auto; }
.rl-table thead th { font-weight: 400; color: var(--text-dim); font-size: var(--fs-xs); text-align: right; padding: 4px 0 4px 8px; }
.rl-table tbody th { font-weight: 400; text-align: left; padding: 4px 0; border-top: 0.5px solid var(--border); max-width: 128px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rl-table tbody th .rl-swatch { width: 18px; margin-right: 6px; vertical-align: -1px; }
.rl-table-host { overflow-x: auto; }
.rl-table td { text-align: right; padding: 4px 0 4px 5px; border-top: 0.5px solid var(--border); }
.rl-ground { margin: 6px 0 0; color: var(--text-dim); font-size: var(--fs-xs); line-height: 1.45; }
.rl-card-title { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.rl-card-title span, .rl-card-lead { color: var(--text-dim); }
.rl-card-lead { margin: 2px 0 4px; }
.rl-closeup { display: block; border-radius: 7px; }
.rl-facts tbody th { max-width: 160px; }
.rl-facts .rl-pip { margin-right: 7px; vertical-align: -0.5px; }
.rl-facts .rl-pip.none { vertical-align: 3px; }
.rl-facts small { display: block; margin-left: 16px; color: var(--text-dim); font-size: var(--fs-xs); }
.rl-between { display: flex; flex-direction: column; gap: 3px; margin-top: 8px; padding-top: 7px; border-top: 0.5px solid var(--border); }
.rl-between > span { color: var(--text-dim); font-size: var(--fs-xs); }
.rl-between > div { display: flex; align-items: center; gap: 6px; font-variant-numeric: tabular-nums; }
.rl-between b { font-weight: 550; min-width: 56px; text-align: right; }
.rl-between b:first-of-type { margin-left: auto; }

.rl-fix { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 8px; padding: 8px 10px; border-radius: 8px; background: color-mix(in srgb, var(--warn) 14%, transparent); line-height: 1.4; }
.rl-fix[hidden] { display: none; }
.rl-found-list { max-height: 260px; overflow-y: auto; margin-top: 6px; }
.rl-found-list button { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 0 8px; width: 100%; padding: 5px 6px; border: 0; border-top: 0.5px solid var(--border); background: none; color: var(--text); font: inherit; text-align: left; cursor: pointer; }
.rl-found-list button:hover, .rl-found-list button.on { background: color-mix(in srgb, var(--accent) 16%, transparent); }
.rl-found-list button:focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
.rl-found-list b { font-weight: 550; overflow-wrap: anywhere; }
.rl-found-list span { color: var(--text-dim); font-size: var(--fs-xs); text-align: right; }
.rl-found-list span:last-child { grid-column: 1 / -1; text-align: left; }
.rl-link { margin-top: 4px; background: none; border: 0; padding: 2px 0; font: inherit; font-size: var(--fs-xs); color: var(--accent); cursor: pointer; }

.rl-strip-host { flex: none; background: var(--bg-1); border-radius: 10px; padding: 8px 12px 6px; }
.rl-strip { display: block; cursor: pointer; }
.rl-strip-info { color: var(--text-dim); font-size: var(--fs-xs); margin-top: 4px; min-height: 14px; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
`));
}
