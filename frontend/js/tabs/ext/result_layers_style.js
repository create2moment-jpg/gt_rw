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
.rl-who { display: inline-flex; align-items: center; gap: 7px; max-width: 230px; height: 26px; box-sizing: border-box; padding: 0 11px 0 7px; border: 1px solid var(--border-strong); border-radius: 999px; cursor: pointer; transition: background-color .15s, border-color .15s; }
.rl-who:hover { background: color-mix(in srgb, var(--rl) 9%, transparent); }
.rl-who input { appearance: none; flex: none; width: 15px; height: 15px; margin: 0; border: 1.6px solid var(--rl); border-radius: 4.5px; display: grid; place-content: center; cursor: pointer; outline: none; }
.rl-who input::after { content: ''; width: 9px; height: 9px; background: var(--bg-1); clip-path: polygon(14% 44%, 0 62%, 42% 100%, 100% 16%, 82% 2%, 39% 66%); transform: scale(0); transition: transform .12s; }
.rl-who input:checked { background: var(--rl); }
.rl-who input:checked::after { transform: none; }
.rl-who span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rl-who.on { background: color-mix(in srgb, var(--rl) 16%, transparent); border-color: color-mix(in srgb, var(--rl) 70%, transparent); font-weight: 550; }
.rl-who.not { border-style: dashed; color: var(--text-dim); }
.rl-who:focus-within:has(:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
.rl-empty { border: 0; background: none; padding: 2px 6px; font: inherit; color: var(--accent); cursor: pointer; border-radius: 6px; }
.rl-empty[hidden] { display: none; }
.rl-empty:hover { text-decoration: underline; }
.rl-words { color: var(--text-dim); max-width: 420px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
@media (prefers-reduced-motion: reduce) { .rl-who, .rl-who input::after { transition: none; } }
@media (forced-colors: active) { .rl-who input { appearance: auto; } .rl-who input::after { display: none; } }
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
.rl-panel > section:has(> .rl-table-host:empty) { display: none; }
.rl-head { display: flex; align-items: center; gap: 6px; min-height: 26px; }
.rl-head b, .rl-card-title b { font-size: var(--fs-md); font-weight: 650; }
.rl-head .select { height: 24px; font-size: var(--fs-sm); }
.rl-row { padding: 7px 0 6px; border-top: 0.5px solid var(--border); }
.rl-list .rl-row:first-child { margin-top: 6px; }
.rl-row-top { display: flex; align-items: center; gap: 6px; min-height: 22px; }
.rl-name { display: inline-flex; align-items: center; gap: 7px; min-width: 0; cursor: pointer; }
.rl-name span { overflow-wrap: anywhere; font-weight: 550; }
.rl-name input { margin: 0; flex: none; }
.rl-swatch { flex: none; }
.rl-role { flex: none; color: var(--text-dim); font-size: var(--fs-xs); border: 0.5px solid var(--border-strong); border-radius: 999px; padding: 0 6px; line-height: 15px; }
.rl-row .btn-icon { min-width: 22px; padding: 0 4px; }
.rl-solo { opacity: 0; }
.rl-row:hover .rl-solo, .rl-solo:focus-visible, .rl-solo.active { opacity: 1; }
.rl-solo.active { background: color-mix(in srgb, var(--accent) 26%, transparent); }
.rl-row-limit { display: flex; align-items: center; gap: 8px; color: var(--text-dim); font-size: var(--fs-xs); padding-left: 21px; min-height: 18px; }
.rl-row-limit input { flex: 1; min-width: 60px; max-width: 150px; height: 14px; margin: 0; accent-color: var(--rl); }
.rl-limit-value { color: var(--text); font-variant-numeric: tabular-nums; min-width: 26px; }
.rl-here { margin-left: auto; color: var(--warn); }
.rl-synthetic { margin-left: auto; }
.rl-row.gone .rl-synthetic { display: none; }
.rl-row.off .rl-name span, .rl-row.off .rl-limit-value, .rl-row.gone .rl-name span { color: var(--text-dim); }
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
.rl-other { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; align-items: center; padding: 5px 0; }
.rl-other b, .rl-other small { display: block; overflow-wrap: anywhere; }
.rl-other b { font-weight: 600; font-size: var(--fs-sm); }
.rl-other small { color: var(--text-dim); font-size: var(--fs-xs); }
.rl-edit { display: flex; flex-direction: column; gap: 8px; padding: 8px 0 4px 21px; }
.rl-edit .input { width: 100%; box-sizing: border-box; }
.rl-edit-row { display: flex; gap: 6px; }
.rl-edit .ss-kv { font-size: var(--fs-xs); margin: 0; }
.rl-slots { display: flex; gap: 7px; }
.rl-slots button { width: 18px; height: 18px; border-radius: 50%; border: 0; padding: 0; cursor: pointer; }
.rl-slots button:disabled { opacity: .25; cursor: not-allowed; }
.rl-row-config { color: var(--text-dim); font-size: var(--fs-xs); padding-left: 21px; overflow-wrap: anywhere; }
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
.rl-combos table { width: 100%; table-layout: fixed; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.rl-combos th { font-weight: 400; color: var(--text-dim); font-size: var(--fs-xs); padding: 4px 3px; text-align: center; }
.rl-combos th:first-child { width: 20px; }
.rl-combos th.n { width: 48px; }
.rl-combos th span { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rl-combos td { padding: 5px 6px; text-align: center; border-top: 0.5px solid var(--border); }
.rl-combos td:first-child { width: 18px; padding-left: 0; }
.rl-combos input { margin: 0; vertical-align: middle; cursor: pointer; }
.rl-combos tbody tr { cursor: pointer; }
.rl-combos tbody tr:hover, .rl-combos tr.on { background: color-mix(in srgb, var(--accent) 10%, transparent); }
.rl-combos .n { text-align: right; padding-right: 2px; }
.rl-found-list { max-height: 260px; overflow-y: auto; margin-top: 6px; }
.rl-found-list button { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 0 8px; width: 100%; padding: 5px 6px; border: 0; border-top: 0.5px solid var(--border); background: none; color: var(--text); font: inherit; text-align: left; cursor: pointer; }
.rl-found-list button:hover, .rl-found-list button.on { background: color-mix(in srgb, var(--accent) 16%, transparent); }
.rl-found-list button:focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
.rl-found-list b { font-weight: 550; overflow-wrap: anywhere; }
.rl-found-list span { color: var(--text-dim); font-size: var(--fs-xs); text-align: right; }
.rl-found-list span:last-child { grid-column: 1 / -1; text-align: left; }
.rl-combos-more { margin-top: 4px; background: none; border: 0; padding: 2px 0; font: inherit; font-size: var(--fs-xs); color: var(--accent); cursor: pointer; }

.rl-strip-host { flex: none; background: var(--bg-1); border-radius: 10px; padding: 8px 12px 6px; }
.rl-strip { display: block; cursor: pointer; }
.rl-strip-info { color: var(--text-dim); font-size: var(--fs-xs); margin-top: 4px; min-height: 14px; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
`));
}
