// @ts-check
/** Chart observers must not outlive their charts (H1): destroy(), the disconnected-root safety net, Overview re-renders. */
import { describe, it, expect } from './runner.js';

/** Counting fake of ResizeObserver; `live` is the number of observers that observe something and were not disconnected. */
function installFakeRO() {
  const Orig = /** @type {any} */ (window).ResizeObserver;
  /** @type {Set<any>} */ const live = new Set();
  /** @type {any[]} */ const all = [];
  class FakeRO {
    /** @param {() => void} cb */
    constructor(cb) { this.cb = cb; this.targets = 0; all.push(this); }
    /** @param {Element} _t */
    observe(_t) { this.targets++; live.add(this); }
    unobserve() {}
    disconnect() { live.delete(this); }
    fire() { this.cb(); }
  }
  /** @type {any} */ (window).ResizeObserver = FakeRO;
  return { live, all, restore() { /** @type {any} */ (window).ResizeObserver = Orig; } };
}

/** @param {string} base */
export async function register(base) {
  const C = await import(base + 'js/components/charts.js');
  const O = await import(base + 'js/tabs/overview.js');

  const spec = { labels: ['a', 'b'], series: [{ name: 's', values: [1, 2], color: '#f00' }] };

  describe('chart lifecycle', () => {
    it('destroy() disconnects the observer, removes the chart and is idempotent', () => {
      const fake = installFakeRO();
      try {
        const host = document.createElement('div');
        document.body.append(host);
        const ch = C.createChart(host, 'bar', spec);
        expect(fake.live.size).toBe(1);
        ch.destroy();
        expect(fake.live.size).toBe(0);
        expect(host.querySelector('canvas')).toBeNull();
        ch.destroy();   // second call: no throw, still nothing observed
        ch.update(spec);   // updating a destroyed chart is a no-op
        expect(fake.live.size).toBe(0);
        host.remove();
      } finally { fake.restore(); }
    });

    it('safety net: a callback that finds the root removed from the document disconnects the observer', () => {
      const fake = installFakeRO();
      try {
        const host = document.createElement('div');
        document.body.append(host);
        C.createChart(host, 'bar', spec);
        const ro = fake.all[0];
        ro.fire();   // attached: stays observing
        expect(fake.live.size).toBe(1);
        host.remove();   // the owner dropped the DOM without calling destroy()
        ro.fire();
        expect(fake.live.size).toBe(0);
      } finally { fake.restore(); }
    });

    it('a chart that is not attached yet keeps observing until it has been attached once', () => {
      const fake = installFakeRO();
      try {
        const host = document.createElement('div');   // detached
        C.createChart(host, 'bar', spec);
        fake.all[0].fire();
        expect(fake.live.size).toBe(1);
        document.body.append(host);
        fake.all[0].fire();
        host.remove();
        fake.all[0].fire();
        expect(fake.live.size).toBe(0);
      } finally { fake.restore(); }
    });
  });

  /** Fake app context for Overview; `delay` makes summary() slow, `onChange` receives the store listener. */
  function overviewCtx(/** @type {number} */ delay = 0) {
    const state = { run: 'r1', runB: null, filters: { scoreThr: 0.3, distThr: 50 } };
    const summary = {
      totals: { tp: 1, fp: 1, fn: 1, precision: 0.5, recall: 0.5, frames: 2 },
      per_class: [{ cls: 0, tp: 1, fp: 1, fn: 1, precision: 0.5, recall: 0.5 }],
      calibration: [{ bin_lo: 0, bin_hi: 0.5, precision: 0.2, count: 3 }, { bin_lo: 0.5, bin_hi: 1, precision: 0.8, count: 4 }],
      fp_hypotheses: { clutter: 2 }, worst_frames: [],
    };
    const manifest = { run_id: 'r1', schema: 'x', schema_version: '1.0', source: {}, sequences: [], model: { classes: ['car'] }, cameras: [] };
    const box = { /** @type {(() => void) | null} */ onChange: null, state };
    const ctx = /** @type {any} */ ({
      store: { getState: () => state, subscribe: (/** @type {() => void} */ fn) => { box.onChange = fn; return () => { box.onChange = null; }; } },
      data: { manifest: async () => manifest, summary: async () => { if (delay) await wait(delay); return summary; }, serverProfile: async () => null },
      client: { runs: async () => [] },
      navigate() {},
    });
    return { ctx, box };
  }
  const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));

  describe('overview chart lifecycle', () => {
    it('50 re-renders keep at most 3 live observers; unmount releases all', async () => {
      const fake = installFakeRO();
      try {
        const { ctx, box } = overviewCtx();
        const root = document.createElement('div');
        document.body.append(root);
        const inst = O.mount(root, ctx);
        await wait(120);
        expect(root.querySelector('canvas') !== null).toBe(true);
        expect(fake.live.size).toBe(3);
        let peak = fake.live.size;
        for (let i = 0; i < 50; i++) {   // the store change path the tab uses; reload is debounced by 50 ms
          /** @type {any} */ (box.onChange)();
          await wait(75);
          peak = Math.max(peak, fake.live.size);
        }
        expect(fake.all.length >= 150).toBe(true);   // the renders really happened
        expect(peak <= 3).toBe(true);
        inst.unmount();
        expect(fake.live.size).toBe(0);
        root.remove();
      } finally { fake.restore(); }
    });

    it('a render superseded while its data was loading destroys its charts', async () => {
      const fake = installFakeRO();
      try {
        const { ctx, box } = overviewCtx(120);   // slow summary: the second load starts before the first has finished
        const root = document.createElement('div');
        document.body.append(root);
        const inst = O.mount(root, ctx);   // load 1 starts now
        await wait(80);
        /** @type {any} */ (box.onChange)();   // debounced: load 2 starts ~50 ms later and aborts load 1
        await wait(450);
        expect(fake.all.length).toBe(6);   // both loads rendered: 2 x 3 charts
        expect(fake.live.size).toBe(3);   // only the winning render keeps its observers
        expect(root.querySelectorAll('canvas').length).toBe(3);
        inst.unmount();
        expect(fake.live.size).toBe(0);
        root.remove();
      } finally { fake.restore(); }
    });

    it('20 visits (mount, render, unmount) end with no live observer each time', async () => {
      const fake = installFakeRO();
      try {
        const root = document.createElement('div');
        document.body.append(root);
        for (let i = 0; i < 20; i++) {
          const { ctx } = overviewCtx();
          const inst = O.mount(root, ctx);
          await wait(40);
          expect(fake.live.size).toBe(3);
          inst.unmount();
          expect(fake.live.size).toBe(0);
          root.textContent = '';
        }
        root.remove();
      } finally { fake.restore(); }
    });

    it('a view with no run selected releases the charts of the previous run', async () => {
      const fake = installFakeRO();
      try {
        const { ctx, box } = overviewCtx();
        const root = document.createElement('div');
        document.body.append(root);
        const inst = O.mount(root, ctx);
        await wait(120);
        expect(fake.live.size).toBe(3);
        box.state.run = /** @type {any} */ ('');
        /** @type {any} */ (box.onChange)();
        await wait(150);
        expect(fake.live.size).toBe(0);
        inst.unmount();
        root.remove();
      } finally { fake.restore(); }
    });
  });
}
