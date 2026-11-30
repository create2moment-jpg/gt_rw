// @ts-check
/**
 * Frame buffer (core/frameBuffer.js), play-mode scheduling (core/playback.js), fast colour packing, the WebGL2 point
 * renderer (components/ext/glPoints.js) and rafCoalesce.now: prefetch, de-duplication, column top-up, byte budget,
 * stale / out-of-order loads, and render gating.
 */
import { describe, it, expect } from './runner.js';

/** GTPC buffer as the backend sends it. @param {string[]} columns @param {number[][]} colValues @param {string[]} [available] */
function gtpc(columns, colValues, available) {
  const n = colValues[0].length;
  let hj = new TextEncoder().encode(JSON.stringify({ sensor: 'lidar', kind: 'lidar', count: n, total: n, stride: 1, columns,
    column_kinds: columns.map(() => 'raw'), units: columns.map(() => ''), available: available || columns }));
  const pad = (4 - (hj.length % 4)) % 4;
  const padded = new Uint8Array(hj.length + pad).fill(32);
  padded.set(hj);
  hj = padded;
  const buf = new ArrayBuffer(8 + hj.length + 4 * n * columns.length);
  const u8 = new Uint8Array(buf);
  u8.set([0x47, 0x54, 0x50, 0x43]);
  new DataView(buf).setUint32(4, hj.length, true);
  u8.set(hj, 8);
  const f = new Float32Array(buf, 8 + hj.length, n * columns.length);
  colValues.forEach((col, j) => f.set(col, j * n));
  return buf;
}

const ALL = ['x', 'y', 'z', 'intensity', 'range_m'];
const VALUES = { x: [1, 2, 3], y: [4, 5, 6], z: [0, 0, 1], intensity: [10, 20, 30], range_m: [4.1, 5.4, 6.7] };

/** A fake backend: records calls, resolves when told (or immediately). */
function fakeBackend(auto = true) {
  /** @type {Array<{args: any[], resolve: () => void, reject: (e: any) => void}>} */
  const calls = [];
  /** @type {import('../../frontend/js/core/frameBuffer.js').Fetcher} */
  const fetch = (run, seq, index, sensor, fields) => new Promise((res, rej) => {
    const cols = fields || ALL;
    const vals = cols.map((c) => /** @type {any} */ (VALUES)[c].map((/** @type {number} */ v) => v + index * 100));
    const call = { args: [run, seq, index, sensor, fields], resolve: () => res(gtpc(cols, vals, ALL)), reject: rej };
    calls.push(call);
    if (auto) setTimeout(call.resolve, 0);
  });
  return { calls, fetch };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

/** @param {string} base */
export async function register(base) {
  const FB = await import(base + 'js/core/frameBuffer.js');
  const PB = await import(base + 'js/core/playback.js');
  const P = await import(base + 'js/tabs/ext/player_logic.js');
  const U = await import(base + 'js/core/util.js');
  const E = await import(base + 'js/core/events.js');
  const G = await import(base + 'js/components/ext/glPoints.js');
  // importing frameBuffer.js publishes the page's buffer as globalThis.gtwbFrameBuffer (the Resources tab finds it
  // there); the test page is not the app, so do not leak it into other suites' discovery tests
  delete /** @type {any} */ (globalThis).gtwbFrameBuffer;

  describe('frameBuffer', () => {
    it('loads once, de-duplicates concurrent requests and counts hits', async () => {
      const fb = new FB.FrameBuffer();
      const be = fakeBackend();
      const [a, b] = await Promise.all([fb.get(be.fetch, 'r', 's', 1, 'lidar', ['x', 'y', 'z']), fb.get(be.fetch, 'r', 's', 1, 'lidar', ['x', 'y', 'z'])]);
      expect(be.calls.length).toBe(1);
      expect(a).toBe(b);
      expect(Array.from(/** @type {any} */ (a).cols.x)).toEqual([101, 102, 103]);
      await fb.get(be.fetch, 'r', 's', 1, 'lidar', ['x', 'y']);
      expect(be.calls.length).toBe(1);
      expect(fb.stats().hits).toBe(1);
    });
    it('tops up missing columns with a fields request and merges them', async () => {
      const fb = new FB.FrameBuffer();
      const be = fakeBackend();
      const c = await fb.get(be.fetch, 'r', 's', 2, 'lidar', ['x', 'y', 'z']);
      const c2 = /** @type {any} */ (await fb.get(be.fetch, 'r', 's', 2, 'lidar', ['x', 'y', 'z', 'range_m', 'not_a_field']));
      expect(c2).toBe(c);
      expect(be.calls.length).toBe(2);
      expect(be.calls[1].args[4]).toEqual(['range_m']);           // only what is missing and available
      expect(c2.header.columns).toEqual(['x', 'y', 'z', 'range_m']);
      expect(Math.abs(c2.cols.range_m[1] - 205.4) < 1e-3).toBe(true);
      expect(FB.missingColumns(c2, null)).toEqual(['intensity']);
    });
    it('an aborted caller does not cancel the shared load (no aborted-request storm)', async () => {
      const fb = new FB.FrameBuffer();
      const be = fakeBackend(false);
      const ctl = new AbortController();
      const p = fb.get(be.fetch, 'r', 's', 3, 'lidar', ['x'], { signal: ctl.signal });
      ctl.abort();
      let aborted = false;
      await p.catch((e) => { aborted = e.name === 'AbortError'; });
      expect(aborted).toBe(true);
      be.calls[0].resolve();
      const c = await fb.get(be.fetch, 'r', 's', 3, 'lidar', ['x']);
      expect(be.calls.length).toBe(1);
      expect(c !== null).toBe(true);
    });
    it('out-of-order completion: each frame gets its own data', async () => {
      const fb = new FB.FrameBuffer();
      const be = fakeBackend(false);
      const p1 = fb.get(be.fetch, 'r', 's', 1, 'lidar', ['x']);
      const p2 = fb.get(be.fetch, 'r', 's', 2, 'lidar', ['x']);
      be.calls[1].resolve();
      be.calls[0].resolve();
      const [c1, c2] = /** @type {any[]} */ (await Promise.all([p1, p2]));
      expect(c1.cols.x[0]).toBe(101);
      expect(c2.cols.x[0]).toBe(201);
    });
    it('404 means no points for the sensor and is cached', async () => {
      const fb = new FB.FrameBuffer();
      let n = 0;
      const fetch = () => { n++; return Promise.reject(Object.assign(new Error('nf'), { status: 404 })); };
      expect(await fb.get(fetch, 'r', 's', 1, 'radar', ['x'])).toBe(null);
      expect(await fb.get(fetch, 'r', 's', 1, 'radar', ['x'])).toBe(null);
      expect(n).toBe(1);
    });
    it('errors are not cached', async () => {
      const fb = new FB.FrameBuffer();
      let n = 0;
      const be = fakeBackend();
      const fetch = (/** @type {any[]} */ ...a) => (++n === 1 ? Promise.reject(new Error('boom')) : be.fetch(...(/** @type {[any, any, any, any, any]} */ (a))));
      let failed = false;
      await fb.get(fetch, 'r', 's', 1, 'lidar', ['x']).catch(() => { failed = true; });
      expect(failed).toBe(true);
      const c = await fb.get(fetch, 'r', 's', 1, 'lidar', ['x']);
      expect(c !== null).toBe(true);
      expect(fb.stats().errors).toBe(1);
    });
    it('evicts least recently used clouds over the byte budget', async () => {
      const fb = new FB.FrameBuffer({ budgetMB: 1 });
      const be = fakeBackend();
      fb.budget = 1500;   // bytes: two of the small test clouds
      for (const i of [1, 2, 3]) await fb.get(be.fetch, 'r', 's', i, 'lidar', ['x', 'y', 'z']);
      expect(fb.stats().used_bytes <= 1500).toBe(true);
      expect(fb.stats().evictions >= 1).toBe(true);
      expect(fb.has('r', 's', 1, 'lidar')).toBe(false);
      expect(fb.has('r', 's', 3, 'lidar', ['x'])).toBe(true);
      expect(fb.clear() > 0).toBe(true);
      expect(fb.stats().items).toBe(0);
    });
    it('prefetches the next and previous frames, after the foreground load, and counts prefetch hits', async () => {
      const fb = new FB.FrameBuffer({ ahead: 1, behind: 1 });
      const be = fakeBackend(false);
      const frames = [0, 1, 2, 3, 4];
      const fg = fb.get(be.fetch, 'r', 's', 2, 'lidar', ['x']);
      fb.prefetch(be.fetch, 'r', 's', frames, 2, [{ sensor: 'lidar', fields: ['x'] }]);
      expect(be.calls.length).toBe(1);                 // read-ahead waits for the foreground load
      be.calls[0].resolve();
      await fg;
      await tick(); await tick();
      expect(be.calls.map((c) => c.args[2])).toEqual([2, 3, 1]);   // next first, then previous
      be.calls.forEach((c) => c.resolve());
      await tick(); await tick();
      await fb.get(be.fetch, 'r', 's', 3, 'lidar', ['x']);
      const st = fb.stats();
      expect(st.prefetch_requests).toBe(2);
      expect(st.prefetch_hits).toBe(1);
      expect(be.calls.length).toBe(3);
    });
    it('moving on replaces the read-ahead queue instead of aborting loads', async () => {
      const fb = new FB.FrameBuffer({ ahead: 2, behind: 0 });
      fb.maxPrefetch = 1;
      const be = fakeBackend(false);
      const frames = [0, 1, 2, 3, 4, 5, 6];
      fb.prefetch(be.fetch, 'r', 's', frames, 0, [{ sensor: 'lidar', fields: ['x'] }]);
      expect(be.calls.length).toBe(1);                // frame 1 started, frame 2 queued
      fb.prefetch(be.fetch, 'r', 's', frames, 4, [{ sensor: 'lidar', fields: ['x'] }]);
      expect(fb.stats().prefetch_dropped).toBe(1);
      be.calls[0].resolve();
      await tick(); await tick();
      expect(be.calls.map((c) => c.args[2])).toEqual([1, 5]);
      expect(fb.has('r', 's', 1, 'lidar', ['x'])).toBe(true);   // the started load completed and is kept
    });
    it('setWindow / setBudget validate', () => {
      const fb = new FB.FrameBuffer();
      fb.setWindow(3.4, -1);
      expect([fb.ahead, fb.behind]).toEqual([3, 0]);
      expect(() => fb.setBudget(0)).toThrow();
    });
  });

  describe('playback', () => {
    const man = { sequences: [{ id: 's', frames: [{ index: 0, timestamp_ns: 0 }, { index: 1, timestamp_ns: 467e6 }, { index: 2 }] }] };
    it('uses the recorded interval divided by the speed', () => {
      expect(Math.round(PB.playInterval(man, 's', 0, 1, 1))).toBe(467);
      expect(Math.round(PB.playInterval(man, 's', 0, 1, 2))).toBe(234);
      expect(PB.playInterval(man, 's', 0, 1, 0)).toBe(0);
      expect(PB.playInterval(man, 's', 1, 2, 1)).toBe(PB.FALLBACK_INTERVAL_MS);
    });
    it('waits for the frame-rendered event of exactly that frame', async () => {
      const bus = E.createEmitter();
      const p = PB.waitRendered(bus, { run: 'r', seq: 's', index: 2 }, 1000);
      bus.emit('frame-rendered', { tab: 'player', run: 'r', seq: 's', index: 1 });
      let done = false;
      p.then(() => { done = true; });
      await tick();
      expect(done).toBe(false);
      bus.emit('frame-rendered', { tab: 'player', run: 'r', seq: 's', index: 2 });
      expect(await p).toBe(true);
      expect(await PB.waitRendered(bus, { run: 'r', seq: 's', index: 5 }, 10)).toBe(false);
      expect(await PB.waitRendered(bus, { run: 'r', seq: 's', index: 5 }, 10, { run: 'r', seq: 's', index: 5 })).toBe(true);
    });
    it('meter reports rate and late frames', () => {
      const m = new PB.PlayMeter();
      expect(m.hz()).toBe(null);
      [0, 500, 1000].forEach((t, k) => m.step(t, k === 2));
      expect(m.hz()).toBe(2);
      expect(m.behind).toBe(1);
    });
  });

  describe('fast colours / rafCoalesce', () => {
    it('packColorsFast matches packColors within one LUT step', () => {
      const vals = new Float32Array(2000).map((_, i) => (i % 400) - 50);
      vals[7] = NaN;
      for (const field of ['intensity', 'radial_velocity', 'box_class']) {
        const sc = P.colorScale(field, vals);
        const a = P.packColors(vals, sc.rgb), b = P.packColorsFast(vals, sc);
        let worst = 0;
        for (let i = 0; i < vals.length; i++) {
          for (const sh of [0, 8, 16, 24]) worst = Math.max(worst, Math.abs(((a[i] >>> sh) & 255) - ((b[i] >>> sh) & 255)));
        }
        expect(worst <= 2).toBe(true);
      }
    });
    it('rafCoalesce.now runs at once and drops the pending frame', async () => {
      // deterministic frame scheduler: a hidden tab never runs requestAnimationFrame
      /** @type {Array<() => void>} */
      const frames = [];
      const tick = () => { for (const cb of frames.splice(0)) cb(); };
      let n = 0;
      const f = U.rafCoalesce(() => { n++; }, (cb) => frames.push(cb));
      f();
      f();                      // coalesced into the same pending frame
      f.now();                  // runs at once and drops the pending frame
      expect(n).toBe(1);
      tick();
      expect(n).toBe(1);        // the dropped frame did not run
      f();
      tick();
      expect(n).toBe(2);
      f(); f(); f();
      tick();
      expect(n).toBe(3);        // three calls, one frame
    });
  });

  describe('glPoints (WebGL2)', () => {
    it('draws BEV points where the Canvas 2D path would (skipped without WebGL2)', () => {
      const gl = G.GLPoints.get();
      if (!gl) return;   // headless browser without WebGL2: the Canvas 2D fallback is covered by the player tests
      const c = document.createElement('canvas');
      c.width = 40; c.height = 40;
      const ctx = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d', { willReadFrequently: true }));
      const layer = { xs: new Float32Array([0, 10, NaN]), ys: new Float32Array([0, 5, 0]), zs: new Float32Array([0, 0, 0]),
        colors: new Uint32Array([0xff0000ff, 0xff00ff00, 0xffff0000]), visible: new Uint8Array([1, 1, 1]), size: 3 };
      expect(gl.render(ctx, 40, 40, [layer], { mode: 'bev', cx: 0, cy: 0, scale: 1 })).toBe(true);
      const px = (/** @type {number} */ x, /** @type {number} */ y) => Array.from(ctx.getImageData(x, y, 1, 1).data);
      expect(px(20, 20)).toEqual([255, 0, 0, 255]);     // (0, 0) at the centre, red
      expect(px(15, 10)).toEqual([0, 255, 0, 255]);     // x 10 m forward = up, y 5 m left = left
      expect(px(2, 2)[3]).toBe(0);                      // nothing elsewhere (NaN point hidden)
      const hidden = { ...layer, visible: new Uint8Array([0, 1, 1]) };
      ctx.clearRect(0, 0, 40, 40);
      gl.render(ctx, 40, 40, [hidden], { mode: 'bev', cx: 0, cy: 0, scale: 1 });
      expect(px(20, 20)[3]).toBe(0);
      expect(gl.stats().buffers > 0).toBe(true);
    });
    it('camera mode culls points behind the camera and outside the image', () => {
      const gl = G.GLPoints.get();
      if (!gl) return;
      const c = document.createElement('canvas');
      c.width = 100; c.height = 50;
      const ctx = /** @type {CanvasRenderingContext2D} */ (c.getContext('2d', { willReadFrequently: true }));
      // camera at the origin looking along +x (vehicle): CV z = vehicle x, CV x = -vehicle y, CV y = -vehicle z
      const cam = { R: [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], t: [0, 0, 0], intrinsics: { fu: 50, fv: 50, u0: 50, v0: 25 }, image_size: [100, 50] };
      const layer = { xs: new Float32Array([10, -10]), ys: new Float32Array([0, 0]), zs: new Float32Array([0, 0]),
        colors: new Uint32Array([0xff0000ff, 0xff00ff00]), visible: new Uint8Array([1, 1]), size: 3 };
      gl.render(ctx, 100, 50, [layer], { mode: 'camera', cam, k: 1 });
      expect(Array.from(ctx.getImageData(50, 25, 1, 1).data)).toEqual([255, 0, 0, 255]);
      let green = 0;
      const d = ctx.getImageData(0, 0, 100, 50).data;
      for (let i = 0; i < d.length; i += 4) if (d[i + 1] === 255 && d[i] === 0) green++;
      expect(green).toBe(0);
    });
  });
}
