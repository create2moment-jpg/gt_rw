// @ts-check
/**
 * Play mode (main.js): every frame that is shown is rendered, at the recorded rate (or a multiple of it).
 *
 * One step: preload the next frame (frame JSON + whatever tabs add through the bus event 'play-preload'), wait for
 * its slot (recorded interval / speed), show it, then wait for the active tab's 'frame-rendered' event before the
 * next step. Tabs that never report renders are stepped as soon as the frame JSON is loaded (the old behaviour).
 * A frame that cannot be shown within its slot delays the play (no frame is skipped); the indicator reports the
 * achieved rate and "behind" so a slow backend is visible instead of silently showing fewer frames.
 *
 * Bus events:
 *   'play-preload'   {run, seq, index, promises: Promise[]}  listeners push promises (cloud loads, images)
 *   'frame-rendered' {tab, run, seq, index}                  a tab finished drawing that frame (incl. images)
 */

export const SPEEDS = [
  { value: '0.5', label: '×0.5' }, { value: '1', label: 'rec ×1' }, { value: '2', label: '×2' },
  { value: '4', label: '×4' }, { value: '0', label: 'max' },
];
export const FALLBACK_INTERVAL_MS = 120;
export const RENDER_TIMEOUT_MS = 15000;

/**
 * Milliseconds between two frames at `speed` (0 = as fast as possible) from the manifest timestamps.
 * @param {any} manifest @param {string} seq @param {number} cur @param {number} next @param {number} speed
 */
export function playInterval(manifest, seq, cur, next, speed) {
  if (!(speed > 0)) return 0;
  const s = ((manifest && manifest.sequences) || []).find((/** @type {any} */ x) => x.id === seq);
  const ts = (/** @type {number} */ i) => {
    const f = s && (s.frames || []).find((/** @type {any} */ x) => x.index === i);
    return f && Number.isFinite(f.timestamp_ns) ? f.timestamp_ns : null;
  };
  const a = ts(cur), b = ts(next);
  if (a === null || b === null || !(b > a)) return FALLBACK_INTERVAL_MS / speed;
  return Math.min(10000, (b - a) / 1e6 / speed);
}

/**
 * Frames to have in memory before playing starts so that loading never falls behind until the last frame, from the loading pace
 * seen so far. @param {number} remaining frames still to show @param {number} loadMs per frame (measured) @param {number} intervalMs between two frames
 */
export function framesToBuffer(remaining, loadMs, intervalMs) {
  if (!(intervalMs > 0) || !(loadMs > 0)) return 1;
  const n = Math.max(1, Math.ceil(remaining * (1 - intervalMs / (loadMs * 1.5))) + 2);      // drawing slows loading down: half as much again, and two frames
  return n >= remaining - 3 && loadMs > intervalMs / 2 ? remaining : Math.min(n, remaining);      // the last few are not worth a possible stop
}

/**
 * Wait for a 'frame-rendered' event of (run, seq, index) on `bus` (resolves true), or false after `ms`.
 * @param {import('./events.js').Emitter} bus @param {{run: string, seq: string, index: number}} want @param {number} ms
 * @param {{run: string, seq: string, index: number} | null} [last] the last event seen (already rendered?)
 * @returns {Promise<boolean>}
 */
export function waitRendered(bus, want, ms, last = null) {
  const match = (/** @type {any} */ e) => e && e.run === want.run && e.seq === want.seq && e.index === want.index;
  if (match(last)) return Promise.resolve(true);
  return new Promise((res) => {
    const off = bus.on('frame-rendered', (e) => {
      if (!match(e)) return;
      off();
      clearTimeout(t);
      res(true);
    });
    const t = setTimeout(() => { off(); res(false); }, ms);
  });
}

/** Rolling achieved rate. */
export class PlayMeter {
  constructor() {
    /** @type {number[]} */
    this.times = [];
    this.behind = 0;
    this.shown = 0;
  }

  /** @param {number} t ms @param {boolean} late the frame missed its slot */
  step(t, late) {
    this.times.push(t);
    if (this.times.length > 8) this.times.shift();
    this.shown++;
    if (late) this.behind++;
  }

  hz() {
    const n = this.times.length;
    if (n < 2) return null;
    const dt = (this.times[n - 1] - this.times[0]) / (n - 1);
    return dt > 0 ? 1000 / dt : null;
  }

  reset() { this.times = []; this.behind = 0; this.shown = 0; }
}
