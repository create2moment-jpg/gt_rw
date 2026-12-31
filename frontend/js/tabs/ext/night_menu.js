// @ts-check
/**
 * The overnight runs in the run menu of the top bar. A night writes no capture: its results are in a store, and the Scorecard reads that. So choosing
 * one opens the Scorecard, as "Show results" in Run Control does, and the run on screen stays. No list without Run Control (its routes answer an error).
 */
import { LauncherApi } from './launcher_api.js';
import { nightOpen } from './overnight_logic.js';
import { createNightNext } from './overnight_open.js';

const PREFIX = 'night:';
const MOST = 8;

/** @typedef {{value: string, label: string, group: string, run: any, use: import('./overnight_logic.js').NightUse}} NightEntry */

/** Local date and time, "2026-12-31 17:58". @param {number} s seconds since 1970 */
function when(s) {
  const d = new Date(s * 1000), two = (/** @type {number} */ n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

/** The finished nights and rehearsals to choose from, newest first, one entry for each result: a night that was continued is one. @param {any[]} rows of Run Control @returns {NightEntry[]} */
export function nightEntries(rows) {
  /** @type {NightEntry[]} */ const out = [];
  const seen = new Set();
  for (const run of [...(rows || [])].sort((a, b) => (b.started || 0) - (a.started || 0))) {
    const use = nightOpen(run);
    const key = use && JSON.stringify([use.store, use.runs]);
    if (!use || seen.has(key)) continue;
    seen.add(key);
    const model = String(run.facts.config || '') || use.runs[0];
    out.push({ value: PREFIX + run.name, group: 'Overnight runs (open the Scorecard)', run, use,
      label: [run.started ? when(run.started) : run.name, model, run.facts.mode === 'rehearse' ? 'rehearsal' : ''].filter(Boolean).join(' · ') });
    if (out.length === MOST) break;
  }
  return out;
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {() => void} changed the list is another one: draw the menu again
 * @param {Pick<LauncherApi, 'runs' | 'log'>} [api]
 */
export function createNightMenu(ctx, changed, api = new LauncherApi(ctx.client.base || '')) {
  /** @type {NightEntry[]} */ let entries = [];
  const never = () => { throw new Error('the run menu starts nothing'); };
  const next = createNightNext(ctx, { canStart: () => ({ ok: false, why: '' }), night: never, useTuning: never, showLine: never, openFile: never,
    logText: async (name) => (await api.log(name, -1)).text || '' });
  return {
    options: () => entries,
    async refresh() {
      const rows = await api.runs().then((/** @type {any} */ d) => d.runs || [], () => []);
      const now = nightEntries(rows);
      const same = now.map((e) => e.value + e.label).join() === entries.map((e) => e.value + e.label).join();
      entries = now;
      if (!same) changed();
    },
    /** Opens a night; false = this value is a run. @param {string} value */
    open(value) {
      const e = entries.find((x) => x.value === value);
      if (!e) return false;
      void next.openRow(e.run, e.use);
      return true;
    },
  };
}
