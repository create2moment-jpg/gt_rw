// @ts-check
/**
 * One case on the screen of the Sensor Player: its recording, its frame, and the labelled object selected and in the middle of every view. A case without a label
 * (`boxes`: what the models see there) has its box in the middle and nothing selected. Resolves when it can
 * be looked at, so that nobody judges the picture before it. Nothing is dropped from the caches.
 */
import { bevFocusView, orbitFocus } from './player_fp_logic.js';

const LONGEST_MS = 30000;
const AROUND = 2;          // the bird's-eye view shows this many times more than the focus on one box: the lane and the cars beside it

/** @typedef {{recording_key: string, frame_index: number, object_key: string, boxes?: any[][], [k: string]: any}} CaseRef */
/** @typedef {{run: string, seq: string, index: number}} Place */
/** `why`: for people; `hidden`: the filters of the workbench hide the box.
 * @typedef {{state: 'drawn' | 'no_box' | 'no_recording', why: string, at: Place | null, hidden?: boolean}} Opened */

/**
 * @param {{ctx: import('../registry.js').AppContext, ss: any, rendered: () => string, views: () => {bev: any, orbit: any, camera: any, draw: () => void}, longestMs?: number}} env
 * `rendered`: 'run/seq/index' of the frame on screen with all its images; `views`: the views, `camera` the one on the stage or null
 */
/** The place of a case without a label. @param {any} c */
const placeOf = (c) => ({ center: [c.x_m, c.y_m, c.z_m ?? 0], size: [c.length_m ?? 4, c.width_m ?? 2, c.height_m ?? 1.5], yaw: ((c.yaw_deg ?? 0) * Math.PI) / 180 });

export function createCaseOpener({ ctx, ss, rendered, views, longestMs = LONGEST_MS }) {
  /** The frame is drawn and its stored rows are known: '' or why not. @param {Place} at @param {AbortSignal} signal @returns {Promise<string>} */
  const shown = (at, signal) => new Promise((resolve, reject) => {
    const key = `${at.run}/${at.seq}/${at.index}`;
    /** @type {(() => void)[]} */ const offs = [];
    const end = (/** @type {() => void} */ fn) => { offs.forEach((f) => f()); fn(); };
    const check = () => {
      const facts = ss.placed(at);
      if (facts === 'none') end(() => resolve(ss.missing()));
      else if (facts === 'yes' && rendered() === key) end(() => resolve(''));
    };
    const stop = () => end(() => reject(new DOMException('another case was opened', 'AbortError')));
    const timer = setTimeout(() => end(() => resolve(`The frame was not drawn within ${Math.round(longestMs / 1000)} seconds.`)), longestMs);
    signal.addEventListener('abort', stop, { once: true });
    offs.push(() => clearTimeout(timer), () => signal.removeEventListener('abort', stop), ctx.bus.on('frame-rendered', check), ctx.bus.on('facts-settled', check),
      ctx.bus.on('frame-failed', (/** @type {any} */ e) => end(() => resolve(e.message))));
    if (signal.aborted) stop(); else check();
  });

  return {
    /** Rejects with AbortError when `signal` ends it. @param {CaseRef} c @param {AbortSignal} signal @returns {Promise<Opened>} */
    async openCase(c, signal) {
      ss.showModelBoxes(c.boxes ? c : null);          // before anything is asked: a late picture never shows the boxes of the case before
      const { at, why } = await ss.locate(c);
      signal.throwIfAborted();
      if (!at) return { state: 'no_recording', why, at: null };
      const wait = shown(at, signal);
      ctx.store.set({ run: at.run, seq: at.seq, frame: at.index, playing: false, selectedGt: null, selectedDet: null, selectedQuery: null, selectedTrack: null });
      const failed = await wait;
      if (failed) return { state: 'no_recording', why: failed, at };
      let box = placeOf(c);
      if (!c.boxes) {
        const found = ss.boxOf(c.object_key);
        if (!found) return { state: 'no_box', why: 'This object has no box in this frame.', at };
        if (!found.shown) return { state: 'no_box', why: 'The filters of the workbench hide this object.', at, hidden: true };
        ss.selectObject(c.object_key);
        box = found.box;
      }
      const { bev, orbit, camera, draw } = views(), v = bevFocusView(box, bev.width, bev.height);
      bev.setView({ ...v, scale: v.scale / AROUND });
      Object.assign(orbit.cam, orbitFocus(box));
      if (camera) camera.focusBox(box);
      draw();
      return { state: 'drawn', why: '', at };
    },
    /** No case is on screen any more. */
    close() { ss.showModelBoxes(null); },
  };
}
