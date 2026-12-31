// @ts-check
/**
 * Lidar for looking only: a run whose model has no lidar (1v5r) can show the lidar of the same recording from the original data. It is never an
 * input of the model and nothing is written into the run. Off (setting `player.ref_lidar`): nothing is asked for, so it costs nothing.
 *
 * The recording is found by the split hash of the sequence, the frame by the nearest time. For the player it is one more sensor (`REF_LIDAR`);
 * only its address differs: `address()` gives the run, sequence and frame of the original data where the player asks the backend for this sensor.
 */
import { h } from '../../core/util.js';
import { settings } from '../../core/settings.js';
import { SensorStateApi } from './sensor_state_api.js';

export const REF_LIDAR = 'ref_lidar';
export const SETTING = 'player.ref_lidar';
const MAX_APART_NS = 50e6;       // the same moment, as for the stored facts (service.py LINK_MS)
const SET_DATA = 'Set the dataset folder and split in the Sensor state settings of the player.';

/**
 * Where the frames of a sequence are in the original data. @param {any} manifest of the run @param {string} seq @param {any} original its manifest
 * @returns {{seq: string, frames: Map<number, number>, back: Map<number, number>} | {reason: string}}
 */
export function matchRecording(manifest, seq, original) {
  const mine = (manifest.sequences || []).find((/** @type {any} */ s) => s.id === seq);
  if (!mine || !mine.split_sha) return { reason: 'This run does not say which recording the sequence is (captured before the workbench stored that). Capture it again to see its lidar.' };
  const theirs = (original.sequences || []).find((/** @type {any} */ s) => s.split_sha === mine.split_sha);
  if (!theirs) return { reason: `This recording is not in the original data that is set (${original.run_id || 'dataset'}). ${SET_DATA}` };
  const frames = new Map(), back = new Map();
  for (const f of mine.frames || []) {
    let best = null, apart = MAX_APART_NS;
    for (const g of theirs.frames || []) {
      const d = Math.abs(g.timestamp_ns - f.timestamp_ns);
      if (d <= apart && (best === null || d < apart)) { best = g; apart = d; }
    }
    if (best) { frames.set(f.index, best.index); back.set(best.index, f.index); }
  }
  return frames.size ? { seq: theirs.id, frames, back } : { reason: 'The recording is in the original data, but none of its frames has the time of a frame of this run.' };
}

/** Is the switch of use here: a run with sensor points or cameras of its own, without lidar, that is not the original data itself. @param {any} bundle @param {any} meta */
export function offered(bundle, meta) {
  const kind = bundle && bundle.manifest && bundle.manifest.source && bundle.manifest.source.kind;
  return !!meta && kind !== 'original' && !(meta.sensors || []).some((/** @type {any} */ s) => s.kind === 'lidar');
}

/**
 * @param {{ctx: import('../registry.js').AppContext, api?: {status(signal: AbortSignal): Promise<any>}, reload: () => void}} o reload: load the frame on screen again
 */
export function createRefLidar(o) {
  const { ctx } = o;
  const api = o.api || new SensorStateApi(ctx.client.base || '');
  /** @type {{key: string, run: string, hit: any, spec: any} | null} */
  let link = null;
  let reason = '';
  let show = false;
  let clicked = false;           // switched on just now: a reason is said aloud once
  const on = () => settings.get(SETTING, false) === true;

  /** @param {any} b @param {AbortSignal} signal */
  async function find(b, signal) {
    const st = await api.status(signal);
    if (!st.original_run) return { reason: (st.dataset && st.dataset.state !== 'set' && st.dataset.message) || `The original data is not set. ${SET_DATA}` };
    const original = await ctx.data.manifest(st.original_run);
    const spec = ((original.model && original.model.sensors) || []).find((/** @type {any} */ s) => s.kind === 'lidar');
    if (!spec) return { reason: 'The original data has no lidar.' };
    const hit = matchRecording(b.manifest, b.seq, original);
    return 'reason' in hit ? hit : { run: st.original_run, hit, spec };
  }

  return {
    /** Before the clouds of a frame are loaded. Never throws except for an abort: without the lidar the frame still shows. @param {any} b @param {any} meta @param {AbortSignal} signal */
    async sync(b, meta, signal) {
      show = offered(b, meta);
      const key = `${b.run}/${b.seq}`;
      if (!show || !on()) { link = null; reason = ''; return; }
      if (link && link.key === key) return;
      link = null;
      let got;
      try { got = await find(b, signal); } catch (e) {
        if (signal.aborted) throw e;
        got = { reason: `The original data cannot be read: ${/** @type {Error} */ (e).message}` };
      }
      if (signal.aborted) return;
      if ('hit' in got) { link = { key, run: /** @type {string} */ (got.run), hit: got.hit, spec: got.spec }; reason = ''; } else reason = String(got.reason);
      if (clicked && reason) ctx.bus.emit('toast', { kind: 'error', message: `No lidar for this run. ${reason}` });
      clicked = false;
    },
    /** The sensors to add for the player: none or the lidar. */
    specs: () => (link ? [{ ...link.spec, id: REF_LIDAR, kind: 'lidar', notes: 'from the original data, not an input of the model' }] : []),
    /** The address of a sensor's data in the backend; null: this frame has none. @param {string} run @param {string} seq @param {number} index @param {string} sensor */
    address(run, seq, index, sensor) {
      if (sensor !== REF_LIDAR) return { run, seq, index, sensor };
      const at = link && link.key === `${run}/${seq}` ? link.hit.frames.get(index) : undefined;
      return link && at !== undefined ? { run: link.run, seq: link.hit.seq, index: at, sensor: String(link.spec.id) } : null;
    },
    /** The frame of the run for a frame of the original data (a point picked in the statistics of a sequence). @param {string} sensor @param {number} index @returns {number | undefined} */
    frameOf: (sensor, index) => (sensor === REF_LIDAR && link ? link.hit.back.get(index) : index),
    /** The switch in the toolbar, null when it is of no use for this run. @param {number | null} points @param {string} color */
    chip(points, color) {
      if (!show) return null;
      const active = on();
      return h('button', { class: `chip ${active && link ? 'on' : ''}`, 'aria-pressed': String(active), 'data-role': 'ref-lidar', style: `--chip-color:${color}`,
        title: active && reason ? reason : 'Lidar of the same recording from the original data, only for looking: the model does not use it. Off = not loaded.',
        onclick: async () => {
          try { await settings.put({ [SETTING]: !active }); } catch (e) { ctx.bus.emit('toast', { kind: 'error', message: `${SETTING}: ${/** @type {Error} */ (e).message}` }); return; }
          clicked = !active;
          o.reload();
        } },
      !active ? '+ lidar (not used by the model)' : link ? `lidar, not used by the model ${points === null ? '(—)' : `(${points})`}` : reason ? 'lidar: not available' : 'lidar: loading…');
    },
    /** Why it is on but not shown ('' = fine). */
    reason: () => (show && on() ? reason : ''),
  };
}
