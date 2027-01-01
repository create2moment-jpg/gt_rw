// @ts-check
/**
 * The buttons after a finished "Build scene facts" run (what they are: factsNext in scene_facts_logic.js). "Open in player" sets the store, the
 * dataset folder and the split, then shows the original data at the first sequence that has facts in this store (a build of a few sequences
 * leaves the others empty). "Add a model" fills the form of the night and starts nothing. Every failure says why.
 */
import { h } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { SensorStateApi } from './sensor_state_api.js';
import { firstWithFacts, useSettings, withFacts } from './scene_facts_logic.js';
import { setShown } from './shown_model.js';

/** @typedef {import('./scene_facts_logic.js').FactsUse} FactsUse */

/** One click, one action: a second click while the first is on its way does nothing (it would start a second run). */
export function oneAtATime() {
  let busy = false;
  return async (/** @type {() => Promise<any>} */ fn) => { if (busy) return; busy = true; try { await fn(); } finally { busy = false; } };
}

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{canStart: () => {ok: boolean, why: string}, build: (run: any) => Promise<void>, addModel?: (run: any, use: FactsUse) => void}} host
 * Run Control: may commands be started, start the build, and fill the form of a model run
 */
export function createFactsNext(ctx, host) {
  const once = oneAtATime();
  /** @param {FactsUse} use */
  const open = (use) => once(() => openFactsInPlayer(ctx, use));
  return {
    open,
    /** @param {any} run @param {import('./scene_facts_logic.js').FactsNext} next @returns {(HTMLElement | null)[]} */
    actions(run, next) {
      const { open: store, build, hint } = next;
      const can = host.canStart();
      return [
        store ? h('button', { type: 'button', class: 'btn btn-primary', title: `Shows the original data with the facts of ${store.store}, at the first sequence that has facts`, onclick: () => open(store) }, 'Open in player') : null,
        build ? h('button', { type: 'button', class: `btn ${store ? '' : 'btn-primary'}`, disabled: !can.ok, title: can.ok ? 'Starts the build with the options of this run' : can.why, onclick: () => once(() => host.build(run)) }, build) : null,
        hint ? h('span', { class: 'lc-why' }, hint) : null,
        store && next.model && host.addModel ? h('button', { type: 'button', class: 'btn', title: 'Fills the form of a model run on these facts, set to Rehearse. Nothing is started',
          onclick: () => /** @type {any} */ (host).addModel(run, store) }, 'Add a model') : null];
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
    await toPlayer(ctx, api);
    return true;
  } catch (err) {
    toast(`Cannot open the facts in the player: ${/** @type {any} */ (err).message || err}`, 'error');
    return false;
  }
}

/**
 * The player on a stored recording of the current store (null: the first one that has facts). Nothing is saved.
 * @param {import('../registry.js').AppContext} ctx @param {string | null} [recording] @param {SensorStateApi} [api] @param {any} [shown] @param {number | null} [frame] its stored index, null: the first one with facts
 * @param {string} [object] stored key of an object to select there
 * @returns {Promise<boolean>}
 */
export async function showRecording(ctx, recording = null, api = new SensorStateApi(ctx.client.base || ''), shown = null, frame = null, object = '') {
  try {
    await toPlayer(ctx, api, recording, shown, frame, object);
    return true;
  } catch (err) {
    toast(`Cannot open it in the player: ${/** @type {any} */ (err).message || err}`, 'error');
    return false;
  }
}

/** @param {import('../registry.js').AppContext} ctx @param {SensorStateApi} api @param {string | null} [recording] @param {import('./shown_model.js').Shown | null} [shown] @param {number | null} [frame] @param {string} [object] */
async function toPlayer(ctx, api, recording = null, shown = null, frame = null, object = '') {
  const target = await findSequence(ctx, api, recording);
  // the player opens a stored recording this way already (a row of the metrics view does): first frame with facts, the layer switched on
  ctx.tabState('player').sensorStateOpen = { recording_key: target.recording, ...(frame === null ? {} : { frame_index: frame }), ...(object ? { object_key: object } : {}) };
  setShown(shown);
  ctx.bus.emit('runs-refresh', { run: target.run, seq: target.seq, tab: 'player', fresh: true });
}

/** The run of the original data and the sequence of a recording (null: the first with facts); throws the reason when there is none. @param {import('../registry.js').AppContext} ctx @param {SensorStateApi} api @param {string | null} recording */
async function findSequence(ctx, api, recording) {
  const never = new AbortController().signal;
  const st = await api.status(never);
  if (!st.store || st.store.state !== 'ok') throw new Error((st.store && st.store.message) || 'the store cannot be read');
  if (!st.original_run) throw new Error((st.dataset && st.dataset.state !== 'set' && st.dataset.message) || 'the original data is not on offer: set its folder and split in the Sensor state settings of the player');
  const { recordings } = recording ? { recordings: [{ recording_key: recording, objects: 1 }] } : await api.recordings('', never);
  ctx.data.clearCaches();          // the run original.<split> may have been another dataset a moment ago
  ctx.client.invalidate();
  const manifest = await ctx.data.manifest(st.original_run);
  const hit = firstWithFacts(manifest.sequences, withFacts(recordings));
  if (!hit) throw new Error(`no sequence of ${st.original_run} has facts in this store. Check that the store was built from this dataset folder and split`);
  return { run: st.original_run, ...hit };
}
