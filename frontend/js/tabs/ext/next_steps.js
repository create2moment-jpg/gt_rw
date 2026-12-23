// @ts-check
/**
 * Run Control: the next step after a run, for the commands that have one (scene facts, the night). One place for the three things the tab shows:
 * the bar at the end of the log, the status pill of the row and the open icon of the row. What they say and do is in scene_facts_* and overnight_*.
 */
import { FACTS_COMMAND, factsDone, factsNext, factsOpen, factsPill } from './scene_facts_logic.js';
import { createFactsNext } from './scene_facts_open.js';
import { NIGHT_COMMAND, nightNext, nightOpen, nightPill } from './overnight_logic.js';
import { createNightNext } from './overnight_open.js';

/** @typedef {{status: string, kind: string, said: string, sig: string, actions: () => (HTMLElement | null)[]}} Step ``status`` '' = the usual badge; ``sig`` changes when the bar must be drawn again */

/** @param {import('../registry.js').AppContext} ctx @param {Parameters<typeof createFactsNext>[1] & Parameters<typeof createNightNext>[1]} host */
export function createNextSteps(ctx, host) {
  const facts = createFactsNext(ctx, host), night = createNightNext(ctx, host);
  return {
    /** The tab closes. */
    unmount: () => night.unmount(),
    /** @param {any} run @param {() => string} text its log (read only for these commands) @param {any[]} rows @returns {Step | null} */
    of(run, text, rows) {
      if (run && run.command === FACTS_COMMAND && run.status === 'ok') {
        const log = text(), next = factsNext(run, log, rows), done = factsDone(log);
        return next && { status: next.status, kind: next.mode === 'check' ? 'neutral' : 'tp', said: done || next.status, sig: JSON.stringify([next, done]), actions: () => facts.actions(run, next) };
      }
      if (run && run.command === NIGHT_COMMAND) {
        const next = nightNext(run, text(), rows);
        return next && { status: next.status, kind: next.kind, said: next.said, sig: JSON.stringify(next), actions: () => night.actions(run, next) };
      }
      return null;
    },
    /** @param {any} run */
    pill: (run) => factsPill(run) || nightPill(run),
    /** @param {any} run @returns {{title: string, go: () => void} | null} */
    icon(run) {
      const stored = factsOpen(run), results = nightOpen(run);
      return stored ? { title: 'open these scene facts in the Sensor Player', go: () => { facts.open(stored); } }
        : results ? { title: 'show the results of this run in Query & Cohorts', go: () => { night.openRow(run, results); } } : null;
    },
  };
}
