// @ts-check
/**
 * Playing original data: its clouds are unpacked on demand, so more frames are read ahead, and before playing starts as many frames are
 * loaded as it takes to reach the end without a stop, judged by the pace of these loads (core/playback.js framesToBuffer).
 */
import { h } from '../../core/util.js';
import { frameList } from '../../core/frameIndex.js';
import { settings } from '../../core/settings.js';
import { framesToBuffer, playInterval } from '../../core/playback.js';

const BUFFER_MAX = 24;           // most frames loaded before playing starts (about 350 MB)
const ORIGINAL_AHEAD = 5;        // frames read ahead (about 2 s of labels)

/** @param {any} b */
export const isOriginal = (b) => !!(b.manifest && b.manifest.source && b.manifest.source.kind === 'original');

/** Frames read ahead: the setting; for original data at least a few seconds. @param {any} b */
export function aheadOf(b) {
  const n = Number(settings.get('player.prefetch.frames_ahead', 1));
  return isOriginal(b) ? Math.max(n, ORIGINAL_AHEAD) : n;
}

/**
 * @param {{ctx: import('../registry.js').AppContext, bundle: () => any, host: HTMLElement, load: (b: any, index: number) => Promise<any>, known: (b: any, index: number) => boolean}} o
 *   load: everything a frame needs to be drawn; known: whether its clouds are there already
 */
export function createPlayBuffer(o) {
  const { ctx } = o;
  let started = false;
  const off = ctx.store.subscribe(() => { if (!ctx.store.getState().playing) started = false; }, (/** @type {any} */ s) => [s.playing]);

  /** @param {any} b @param {number} first */
  async function fill(b, first) {
    const all = frameList(b.manifest, b.seq), at = all.indexOf(first);
    const todo = all.slice(at, at + BUFFER_MAX), remaining = all.length - at;
    const interval = playInterval(b.manifest, b.seq, b.index, first, Number(settings.get('player.play_speed', '1')));
    const t0 = performance.now(), from = ctx.store.getState().frame;
    let done = 0, fresh = 0, next = 0, need = todo.length;
    const pill = h('div', { class: 'player-buffering', role: 'status' });
    // a seek while buffering ends this fill: the frames ahead of the old position are no use, and the play loop asks again from the new one
    const here = () => { const c = o.bundle(), s = ctx.store.getState(); return s.playing && s.frame === from && c && c.run === b.run && c.seq === b.seq; };
    const worker = async () => {
      while (next < todo.length && done < need && here()) {
        const i = todo[next++], known = o.known(b, i);
        await o.load(b, i);
        done++;
        if (!known) fresh++;                                  // frames that were there already say nothing about the pace
        need = fresh ? framesToBuffer(remaining, (performance.now() - t0) / fresh, interval) : next < todo.length ? todo.length : done;
        pill.textContent = `Buffering ${Math.min(done, need)} of ${Math.min(need, todo.length)} frames`;
        if (!pill.parentNode && performance.now() - t0 > 250 && done < need) o.host.append(pill);
      }
    };
    try { await Promise.all([worker(), worker()]); } finally { pill.remove(); }
  }

  return {
    /** What the first step of a play waits for, null when there is nothing to wait for. @param {any} b @param {number} index */
    start(b, index) {
      if (started) return null;
      started = true;
      if (!isOriginal(b)) return null;
      const from = ctx.store.getState().frame;
      return fill(b, index).catch(() => null).finally(() => { if (ctx.store.getState().frame !== from) started = false; });
    },
    destroy: off,
  };
}
