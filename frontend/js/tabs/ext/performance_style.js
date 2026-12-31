// @ts-check
/** Styles of the page "Performance". Four kinds of time have a colour each (tested for colour-blindness in this order); a name always stands beside it. */
import { h } from '../../core/util.js';

const ID = 'performance-style';
const CSS = `
.pf { --pf-model: #338ced; --pf-main: #e76624; --pf-copy: #00a888; --pf-wait: #d28e05; display: flex; flex-direction: column; gap: 12px; padding: 0 14px 28px; }
[data-theme="light"] .pf { --pf-model: #257de0; --pf-main: #f47230; --pf-copy: #00b894; --pf-wait: #f2a600; }
.pf-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; }
.pf-bar label { display: flex; align-items: center; gap: 6px; color: var(--text-dim); font-size: var(--fs-sm); }
.pf-bar label { min-width: 0; max-width: 100%; } .pf-bar select { max-width: 320px; min-width: 0; flex: 1; } .pf-bar .spacer { flex: 1; }
.pf-answer { font-size: 19px; line-height: 1.4; font-weight: 600; margin: 0 0 4px; max-width: 76ch; }
.pf-dim { color: var(--text-dim); font-size: var(--fs-sm); margin: 0; }
.pf-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 14px; }
.pf-tile { background: var(--bg-2); border-radius: var(--radius-lg, 12px); padding: 10px 12px; }
.pf-tile b { display: block; font-size: 24px; font-weight: 650; line-height: 1.2; } .pf-tile b small { font-size: var(--fs-md); font-weight: 500; color: var(--text-dim); }
.pf-tile span { color: var(--text-dim); font-size: var(--fs-sm); }
.pf-next { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 8px; }
.pf-next li { display: flex; gap: 12px; align-items: center; } .pf-next li > span { flex: 1; max-width: 96ch; } .pf-next .btn { flex: none; }
.pf-two { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 12px; }
.pf-card-head { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; } .pf-card-head h3 { margin: 0; font-size: var(--fs-md); font-weight: 650; }
.pf-model { --k: var(--pf-model); } .pf-main { --k: var(--pf-main); } .pf-copy { --k: var(--pf-copy); } .pf-wait { --k: var(--pf-wait); }
.pf-stack { display: flex; gap: 2px; height: 30px; } .pf-stack > span { background: var(--k); border-radius: 3px; min-width: 2px; }
.pf-legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 8px 0 10px; font-size: var(--fs-sm); } .pf-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; background: var(--k); margin-right: 6px; }
.pf-table { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); } .pf-table th { text-align: left; color: var(--text-dim); font-weight: 500; padding: 4px 8px 4px 0; }
.pf-table td { padding: 5px 8px 5px 0; border-top: 0.5px solid var(--border); vertical-align: top; overflow-wrap: anywhere; } .pf-table .pf-num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.pf-table small { display: block; color: var(--text-dim); font-size: var(--fs-xs); }
.pf-wide { overflow-x: auto; }
.pf-hbar { display: grid; grid-template-columns: minmax(110px, 34%) 1fr 104px; gap: 10px; align-items: center; padding: 4px 0; font-size: var(--fs-sm); } .pf-hbar > span:first-child { overflow-wrap: anywhere; }
.pf-hbar .t { height: 14px; display: flex; gap: 2px; } .pf-hbar .t > i { background: var(--k, var(--pf-model)); border-radius: 0 4px 4px 0; min-width: 2px; } .pf-hbar .t > i.open { background: repeating-linear-gradient(135deg, var(--k) 0 4px, transparent 4px 8px); }
.pf-hbar .v { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; } .pf-hbar.on { font-weight: 650; }
.pf-ice { position: relative; } .pf-ice button { position: absolute; height: 24px; border: 0; border-radius: 3px; background: color-mix(in srgb, var(--k, var(--border-strong)) var(--mix, 40%), var(--bg-1)); color: var(--text); font: var(--fs-xs) var(--font-ui); text-align: left; padding: 0 6px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; cursor: zoom-in; }
.pf-ice button.lib { font-style: italic; } .pf-ice button:hover, .pf-ice button:focus-visible { outline: 2px solid var(--focus); outline-offset: -1px; z-index: 1; }
.pf-path { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; min-height: 26px; font-size: var(--fs-sm); } .pf-path button { background: none; border: 0; color: var(--accent); cursor: pointer; font: inherit; padding: 2px; }
.pf-read { min-height: 34px; font-size: var(--fs-sm); overflow-wrap: anywhere; margin-top: 6px; } .pf-read small { color: var(--text-dim); display: block; }
.pf-line { position: relative; margin-bottom: 12px; } .pf-line > div:first-child { display: flex; justify-content: space-between; font-size: var(--fs-sm); margin-bottom: 3px; } .pf-line svg { display: block; width: 100%; height: 64px; background: var(--bg-2); border-radius: 6px; }
.pf-line path { fill: none; stroke: var(--k, var(--pf-model)); stroke-width: 2; vector-effect: non-scaling-stroke; stroke-linejoin: round; } .pf-line .cross { position: absolute; bottom: 0; height: 64px; width: 1px; background: var(--text-dim); pointer-events: none; }
.pf-line b { font-variant-numeric: tabular-nums; font-weight: 600; }
.pf-better { color: var(--ok); } .pf-worse { color: var(--err); }
@media (max-width: 620px) { .pf-next li { flex-direction: column; align-items: flex-start; } .pf-hbar { grid-template-columns: 1fr auto; } .pf-hbar .t { grid-column: 1 / -1; grid-row: 2; } }
`;
export const addStyle = () => { if (!document.getElementById(ID)) document.head.append(h('style', { id: ID }, CSS)); };
