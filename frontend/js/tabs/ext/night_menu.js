// @ts-check
/**
 * The overnight runs of the run menu in the top bar (run_menu.js): which ones have results, what each evaluated and where its folder is, and what
 * the menu does with one. A night writes no capture: its results are in a store. "Play" shows them in the Sensor Player on the original data,
 * "Scorecard" opens the Scorecard as "Show results" in Run Control does, and the run on screen stays. No list without Run Control (its routes
 * answer an error); without the routes of the results folders (an older backend) the list has no numbers and no Delete.
 */
import { LauncherApi } from './launcher_api.js';
import { nightOpen } from './overnight_logic.js';
import { createNightNext } from './overnight_open.js';

/** @typedef {import('./run_menu_logic.js').Night} Night */
/** @typedef {import('./run_menu_logic.js').NightInfo} NightInfo */

/** The finished nights and rehearsals, newest first, one for each result: a night that was continued is one. @param {any[]} rows of Run Control @returns {Night[]} */
export function nightList(rows) {
  /** @type {Night[]} */ const out = [];
  const seen = new Set();
  for (const run of [...(rows || [])].sort((a, b) => (b.started || 0) - (a.started || 0))) {
    const use = nightOpen(run);
    const key = use && JSON.stringify([use.store, use.runs]);
    if (!use || seen.has(key)) continue;
    seen.add(key);
    out.push({ name: String(run.name), started: run.started || null, config: String(run.facts.config || '') || use.runs[0], rehearsal: run.facts.mode === 'rehearse', run, use });
  }
  return out;
}

/** A route that is not there (an older backend, Run Control off) or may not be read from this machine: the menu goes on without it. @param {any} err */
const absent = (err) => [403, 404, 405].includes(err && err.status);

/**
 * @param {import('../registry.js').AppContext} ctx @param {() => void} changed the list is another one: draw the menu again
 * @param {Pick<LauncherApi, 'runs' | 'log'> & Partial<Pick<LauncherApi, 'nights' | 'nightTrash' | 'nightRestore' | 'nightTrashList'>>} [api]
 */
export function createNightMenu(ctx, changed, api = new LauncherApi(ctx.client.base || '')) {
  /** @type {Night[]} */ let list = [];
  /** @type {Record<string, NightInfo> | null} */ let infos = null;
  /** @type {string[]} */ let trashed = [];
  let sig = '[]';
  let problem = '';
  const never = () => { throw new Error('the run menu starts nothing'); };
  const next = createNightNext(ctx, { canStart: () => ({ ok: false, why: '' }), night: never, useTuning: never, showLine: never, openFile: never,
    logText: async (name) => (await api.log(name, -1)).text || '' });
  return {
    list: () => list,
    /** What each night evaluated, by run name; null = the backend does not say. */
    infos: () => infos,
    /** Why the numbers of the nights are not there; '' = they are. */
    problem: () => problem,
    /** Results folders that are in the trash. */
    trashed: () => trashed,
    async refresh() {
      const rows = await api.runs().then((/** @type {any} */ d) => d.runs || [], () => []);
      const now = nightList(rows);
      /** @type {Record<string, NightInfo> | null} */ let facts = null;
      /** @type {string[]} */ let bin = [];
      if (now.length && api.nights) {
        try { facts = (await api.nights()).nights || {}; problem = ''; } catch (err) {
          problem = `The numbers of the nights cannot be read: ${[404, 405].includes(/** @type {any} */ (err)?.status) ? 'restart the workbench, it still runs an older version' : String((/** @type {any} */ (err)).message || err)}`;
          if (!absent(err)) console.warn('run menu: the results folders of the nights cannot be read', err);
        }
        if (facts && api.nightTrashList) bin = await api.nightTrashList().then((/** @type {any} */ d) => (d.items || []).map((/** @type {any} */ x) => String(x.folder)), () => []);
      }
      const s = JSON.stringify([now.map((n) => [n.name, n.started, n.config, n.rehearsal]), facts, bin, problem]);
      list = now; infos = facts; trashed = bin;
      if (s !== sig) { sig = s; changed(); }
    },
    /** The Scorecard of this night. @param {Night} n */
    scorecard: (n) => next.openRow(n.run, n.use),
    /** The Sensor Player on a recording of this night, with the sensor state and the boxes of this run. @param {Night} n */
    play: (n) => next.playRow(n.run, n.use),
    /** Its size (dryRun), or its results folder to the trash. @param {string} name @param {boolean} dryRun @returns {Promise<any>} */
    trash: (name, dryRun) => /** @type {any} */ (api).nightTrash(name, dryRun),
    /** @param {string} name @param {string} trashId @returns {Promise<any>} */
    restore: (name, trashId) => /** @type {any} */ (api).nightRestore(name, trashId),
  };
}
