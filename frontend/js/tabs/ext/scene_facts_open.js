// @ts-check
/**
 * The buttons after a finished "Build scene facts" run (what they are: factsNext in scene_facts_logic.js). "Open in player" sets the store, the
 * dataset folder and the split, then shows the original data at the first sequence that has facts in this store (a build of a few sequences
 * leaves the others empty). Every failure says why.
 */
import { h } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { SensorStateApi } from './sensor_state_api.js';
import { firstWithFacts, useSettings, withFacts } from './scene_facts_logic.js';

/** @typedef {import('./scene_facts_logic.js').FactsUse} FactsUse */

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{canStart: () => {ok: boolean, why: string}, build: (run: any) => Promise<void>}} host Run Control: may commands be started, and start the build
 */
export function createFactsNext(ctx, host) {
  let busy = false;   // one click, one action: a second click while the first is on its way does nothing (it would start a second build)
  /** @param {() => Promise<any>} fn */
  const once = async (fn) => { if (busy) return; busy = true; try { await fn(); } finally { busy = false; } };
  /** @param {FactsUse} use */
  const open = (use) => once(() => openFactsInPlayer(ctx, use));
  /** @param {FactsUse} use */
  const useStore = (use) => once(async () => {
    try {
      await new SensorStateApi(ctx.client.base || '').saveSettings(useSettings(use));
      ctx.bus.emit('reload-data');
      toast(`Results store: ${use.store}`, 'info');
    } catch (err) { toast(String(/** @type {any} */ (err).message || err), 'error'); }
  });
  return {
    open,
    /** @param {any} run @param {import('./scene_facts_logic.js').FactsNext} next @returns {(HTMLElement | null)[]} */
    actions(run, next) {
      const { open: store, build, use, hint } = next;
      const can = host.canStart();
      return [
        store ? h('button', { type: 'button', class: 'btn btn-sm btn-primary', title: `Shows the original data with the facts of ${store.store}, at the first sequence that has facts`, onclick: () => open(store) }, 'Open in player') : null,
        build ? h('button', { type: 'button', class: `btn btn-sm ${store ? '' : 'btn-primary'}`, disabled: !can.ok, title: can.ok ? 'Starts the build with the options of this run' : can.why, onclick: () => once(() => host.build(run)) }, build) : null,
        store && use ? h('button', { type: 'button', class: 'lc-more', title: `Sets the results store to ${store.store}, the original data folder and the split, as the folder form does`, onclick: () => useStore(store) }, 'Use this store') : null,
        hint ? h('span', { class: 'lc-why' }, hint) : null];
    },
  };
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {FactsUse} use @param {SensorStateApi} [api]
 * @returns {Promise<boolean>} true = the player was asked to open
 */
export async function openFactsInPlayer(ctx, use, api = new SensorStateApi(ctx.client.base || '')) {
  try {
    await api.saveSettings(useSettings(use));
    const target = await firstFacts(ctx, api);
    // the player opens a stored recording this way already (a row of the metrics view does): first frame with facts, the layer switched on
    ctx.tabState('player').sensorStateOpen = { recording_key: target.recording };
    ctx.bus.emit('runs-refresh', { run: target.run, seq: target.seq, tab: 'player', fresh: true });
    return true;
  } catch (err) {
    toast(`Cannot open the facts in the player: ${/** @type {any} */ (err).message || err}`, 'error');
    return false;
  }
}

/** The run of the original data and its first sequence with facts; throws the reason when there is none. @param {import('../registry.js').AppContext} ctx @param {SensorStateApi} api */
async function firstFacts(ctx, api) {
  const never = new AbortController().signal;
  const st = await api.status(never);
  if (!st.store || st.store.state !== 'ok') throw new Error((st.store && st.store.message) || 'the store cannot be read');
  if (!st.original_run) throw new Error((st.dataset && st.dataset.state !== 'set' && st.dataset.message) || 'the original data is not on offer: set its folder and split in the Sensor state settings of the player');
  const { recordings } = await api.recordings('', never);
  ctx.data.clearCaches();          // the run original.<split> may have been another dataset a moment ago
  ctx.client.invalidate();
  const manifest = await ctx.data.manifest(st.original_run);
  const hit = firstWithFacts(manifest.sequences, withFacts(recordings));
  if (!hit) throw new Error(`no sequence of ${st.original_run} has facts in this store. Check that the store was built from this dataset folder and split`);
  return { run: st.original_run, ...hit };
}
