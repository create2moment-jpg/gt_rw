// @ts-check
/**
 * Run Control: the next step after a run, for the commands that have one (scene facts, the night). One place for the three things the tab shows:
 * the bar at the end of the log, the status pill of the row and the open icon of the row. What they say and do is in scene_facts_* and overnight_*.
 */
import { factsDone, factsEnded, factsNext, factsOpen, factsPill } from './scene_facts_logic.js';
import { createFactsNext } from './scene_facts_open.js';
import { NIGHT_COMMAND, nightNext, nightOpen, nightPill } from './overnight_logic.js';
import { createNightNext } from './overnight_open.js';
import { TAKE_COMMAND, takeNext, takeOpen } from './take_run_logic.js';
import { h } from '../../core/util.js';
import { statusInfo } from './launcher_logic.js';
import { needsProject, openPaths } from '../settings_paths_logic.js';

/** @typedef {{status: string, kind: string, said: string, sig: string, actions: () => (HTMLElement | null)[]}} Step ``status`` '' = the usual badge; ``sig`` changes when the bar must be drawn again */

/** @param {import('../registry.js').AppContext} ctx @param {Parameters<typeof createFactsNext>[1] & Parameters<typeof createNightNext>[1]} host */
export function createNextSteps(ctx, host) {
  const facts = createFactsNext(ctx, host), night = createNightNext(ctx, host);
  /** @param {any} run @param {() => string} text @param {any[]} rows @returns {Step | null} */
  const stepOf = (run, text, rows) => {
    if (factsEnded(run)) {
      const log = text(), next = factsNext(run, log, rows), done = factsDone(log);
      return next && { status: next.status, kind: run.status !== 'ok' ? 'warn' : next.mode === 'check' ? 'neutral' : 'tp', said: done || next.status, sig: JSON.stringify([next, done]), actions: () => facts.actions(run, next) };
    }
    if (run && run.command === NIGHT_COMMAND) {
      const next = nightNext(run, text(), rows);
      return next && { status: next.status, kind: next.kind, said: next.said, sig: JSON.stringify(next), actions: () => night.actions(run, next) };
    }
    if (run && run.command === TAKE_COMMAND) {
      const next = takeNext(run, text());
      return next && { status: next.status, kind: next.kind, said: next.said, sig: JSON.stringify(next), actions: () => night.actions(run, next) };
    }
    return null;
  };
  return {
    /** The tab closes. */
    unmount: () => night.unmount(),
    /** @param {any} run @param {() => string} text its log @param {any[]} rows @returns {Step | null} */
    of(run, text, rows) {
      const step = stepOf(run, text, rows);
      if (!run || run.status === 'ok' || statusInfo(run.status).live || !needsProject(text())) return step;
      const base = step || { status: '', kind: 'warn', said: '', sig: '', actions: () => [] };
      return { ...base, said: base.said || 'The model project folder is missing or wrong', sig: `${base.sig}|paths`,
        actions: () => [h('button', { type: 'button', class: 'btn btn-primary', onclick: () => openPaths(ctx) }, 'Set the model project'), ...base.actions()] };
    },
    /** @param {any} run */
    pill: (run) => factsPill(run) || nightPill(run),
    /** @param {any} run @returns {{title: string, go: () => void} | null} */
    icon(run) {
      const stored = factsOpen(run), results = nightOpen(run) || takeOpen(run);
      return stored ? { title: 'open these scene facts in the Sensor Player', go: () => { facts.open(stored); } }
        : results ? { title: 'show the results of this run in Weak spots & queries', go: () => { night.openRow(run, results); } } : null;
    },
  };
}
