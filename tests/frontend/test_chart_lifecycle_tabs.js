// @ts-check
/**
 * Chart observers of every tab family must not outlive their charts (P1.6, as Overview does in test_chart_lifecycle.js).
 * Each scenario mounts a real tab on the mock backend (or a stubbed API), re-renders it many times, and checks with a
 * counting ResizeObserver that (a) no observer outlives a chart that was dropped from the page and (b) none is left after unmount().
 */
import { describe, it, expect } from './runner.js';

/**
 * Counting fake of ResizeObserver for chart roots only (BEV, camera and table observers are not what is under test).
 * `live` = observers that watch a chart root and were not disconnected.
 */
function installFakeRO() {
  const Orig = /** @type {any} */ (window).ResizeObserver;
  /** @type {Set<any>} */ const live = new Set();
  let created = 0;
  class FakeRO {
    /** @param {() => void} _cb */
    constructor(_cb) { this.target = /** @type {Element | null} */ (null); }
    /** @param {Element} t */
    observe(t) { if (t && t.classList && t.classList.contains('chart')) { this.target = t; live.add(this); created++; } }
    unobserve() {}
    disconnect() { live.delete(this); }
  }
  /** @type {any} */ (window).ResizeObserver = FakeRO;
  return {
    live,
    get created() { return created; },
    /** Live observers whose chart is no longer inside `root`: a leak (the owner dropped the chart without destroy()). */
    orphans: (/** @type {Element} */ root) => Array.from(live).filter((o) => !o.target || !root.contains(o.target)).length,
    restore() { /** @type {any} */ (window).ResizeObserver = Orig; },
  };
}

/** Chart roots made by createChart (other elements may carry the class "chart"). */
const CH = '.chart-wrap > .chart';
const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));

/** @param {string} base */
export async function register(base) {
  const { ApiClient } = await import(base + 'js/api/client.js');
  const { MockBackend } = await import(base + 'js/api/mock.js');
  const { DataService } = await import(base + 'js/api/data.js');
  const { createStore } = await import(base + 'js/core/store.js');
  const { createEmitter } = await import(base + 'js/core/events.js');

  /** Real app context on the in-page mock backend. @param {Record<string, any>} [state] */
  async function mockCtx(state = {}) {
    const mock = new MockBackend();
    mock.latencyMs = 0;
    const client = new ApiClient({ mock });
    const store = createStore({ run: 'mock_baseline', seq: 'seq_0001', frame: 3, ...state });
    const data = new DataService(client, store);
    /** @type {Map<string, Record<string, any>>} */
    const tabStates = new Map();
    const inert = Object.freeze({ enabled: false, panels: {}, splits: {}, panel: (/** @type {string} */ _n, d = true) => d, split: (/** @type {string} */ _n, /** @type {number} */ d) => d, set() {}, setPanel() {}, setSplit() {} });
    const ctx = /** @type {any} */ ({
      store, data, client, bus: createEmitter(),
      navigate: (/** @type {string} */ tab, /** @type {any} */ patch = {}) => store.set({ ...patch, tab }),
      tabState: (/** @type {string} */ id) => { let s = tabStates.get(id); if (!s) tabStates.set(id, (s = {})); return s; },
      layout: () => inert,
    });
    // a decoded detection to select: its query slot feeds the query-level tabs
    const b = await data.current({ tensors: false });
    const det = b && b.frame.detections && b.frame.detections[0];
    return { ctx, store, det };
  }

  /**
   * Mount a tab, let it render, re-render it by changing `variants` of the store, and unmount.
   * @param {string} file tab module under js/tabs/
   * @param {{select?: boolean, variants: Array<Record<string, any>>, minCharts: number, prepare?: (ctx: any) => Promise<Record<string, any>[]>}} o
   */
  async function exercise(file, o) {
    const fake = installFakeRO();
    const root = document.createElement('div');
    document.body.append(root);
    try {
      const { ctx, store, det } = await mockCtx();
      if (o.select && det) store.set({ selectedDet: det.id, selectedQuery: det.query });
      const variants = o.prepare ? await o.prepare(ctx) : o.variants;
      const mod = await import(base + 'js/tabs/' + file);
      const inst = mod.mount(root, ctx);
      await wait(250);
      const charts = root.querySelectorAll(CH).length;
      expect(charts >= o.minCharts).toBe(true);   // the canary: the scenario really draws charts
      expect(fake.live.size).toBe(charts);
      expect(fake.orphans(root)).toBe(0);
      const created0 = fake.created;
      for (let i = 0; i < 8; i++) {
        store.set(variants[i % variants.length]);
        await wait(120);
        expect(fake.orphans(root)).toBe(0);
        expect(fake.live.size).toBe(root.querySelectorAll(CH).length);
      }
      expect(fake.created > created0).toBe(true);   // the re-renders really created charts again
      inst.unmount();
      expect(fake.live.size).toBe(0);
    } finally {
      root.remove();
      fake.restore();
    }
  }

  const frames = [{ frame: 4 }, { frame: 3 }];
  const layers = [{ layer: 1 }, { layer: 2 }, { layer: 3 }];

  describe('tab chart lifecycle: frame tabs (mock backend)', () => {
    it('attention: re-renders and unmount leave no chart observer', async () => {
      await exercise('attention.js', { select: true, variants: [...frames, ...layers], minCharts: 1 });
    });
    it('queries: re-renders and unmount leave no chart observer', async () => {
      await exercise('queries.js', { select: true, variants: [...frames, ...layers], minCharts: 1 });
    });
    it('microscope: re-renders and unmount leave no chart observer', async () => {
      await exercise('microscope.js', { select: true, variants: [...frames, ...layers], minCharts: 1 });
    });
    it('learned vs tracked: re-renders and unmount leave no chart observer', async () => {
      await exercise('learnedVsTracked.js', { variants: [...frames, ...layers], minCharts: 1 });
    });
    it('investigation (evidence cards): re-renders and unmount leave no chart observer', async () => {
      await exercise('investigation.js', { select: true, variants: [...frames, ...layers], minCharts: 1 });
    });
  });

  describe('tab chart lifecycle: sequence tabs (mock backend)', () => {
    it('tracking: reloads and unmount leave no chart observer', async () => {
      await exercise('tracking.js', {
        minCharts: 0, variants: [],
        prepare: async (ctx) => {   // two real tracks of the sequence; switching between them redraws the detail chart
          const raw = await ctx.data.tracks('mock_baseline', 'seq_0001');
          const ids = (Array.isArray(raw) ? raw : raw.tracks).map((/** @type {any} */ t) => t.track_id);
          expect(ids.length >= 2).toBe(true);
          return [{ selectedTrack: ids[0] }, { selectedTrack: ids[1] }, { filters: { ...ctx.store.getState().filters, scoreThr: 0.4 } }, { selectedTrack: ids[0] }];
        },
      });
    });
  });
}
