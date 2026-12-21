// @ts-check
/**
 * Chart observers of the extension tabs (Training & Loss, Radar attributes, Reference points) must not outlive their
 * charts (P1.6): a counting ResizeObserver sees every chart root; after re-renders, error views and unmount none may
 * belong to a chart that left the page. Same technique as test_chart_lifecycle_tabs.js.
 */
import { describe, it, expect } from './runner.js';

/** Counting fake of ResizeObserver for chart roots (class "chart") only. */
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
    orphans: (/** @type {Element} */ root) => Array.from(live).filter((o) => !o.target || !root.contains(o.target)).length,
    restore() { /** @type {any} */ (window).ResizeObserver = Orig; },
  };
}

/** Chart roots made by createChart (other elements may carry the class "chart"). */
const CH = '.chart-wrap > .chart';
const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => boolean} cond */
const until = async (cond) => { for (let k = 0; k < 80 && !cond(); k++) await wait(25); };
/** @param {HTMLElement} root @param {string} text */
const button = (root, text) => /** @type {HTMLElement | undefined} */ (Array.from(root.querySelectorAll('button')).find((b) => (b.textContent || '').trim() === text));

/** @param {string} base */
export async function register(base) {
  const TL = await import('./test_training.js');
  const RA = await import('./test_radar_attrs.js');
  const RP = await import('./test_refpoints.js');
  const TRAIN = await import(base + 'js/tabs/ext/training.js');
  const RADAR = await import(base + 'js/tabs/ext/radar_attrs.js');
  const REFP = await import(base + 'js/tabs/ext/refpoints.js');
  const TRACKING = await import(base + 'js/tabs/tracking.js');
  const { ApiClient } = await import(base + 'js/api/client.js');
  const { MockBackend } = await import(base + 'js/api/mock.js');
  const { DataService } = await import(base + 'js/api/data.js');
  const { createStore } = await import(base + 'js/core/store.js');
  const { createEmitter } = await import(base + 'js/core/events.js');

  describe('training tab chart lifecycle', () => {
    /** @param {{failAnalysis: boolean}} flags */
    const fakeClient = (flags) => ({
      mode: 'api',
      invalidate() {},
      /** @param {string} path */
      async get(path) {
        if (path.endsWith('/logs')) return { logs: [{ name: 'fx', synthetic: true }] };
        if (path.endsWith('/analysis')) { if (flags.failAnalysis) throw new Error('analysis failed'); return JSON.parse(JSON.stringify(TL.fixture())); }
        if (path.endsWith('/series')) return { steps: [0, 100, 200, 300], series: { 'lr-AdamW': [1e-4, 1e-3, 9e-4, 8e-4], train_total_loss: [3, 2, 1.5, 1.2] } };
        throw new Error('unexpected ' + path);
      },
    });

    it('re-renders keep one set of charts; an error view and unmount release them', async () => {
      const fake = installFakeRO();
      const host = document.createElement('div');
      document.body.append(host);
      try {
        const flags = { failAnalysis: false };
        const inst = TRAIN.mount(host, /** @type {any} */ ({ client: fakeClient(flags), tabState: () => ({}) }));
        await until(() => (host.textContent || '').includes('Equilibrium table'));
        const charts = host.querySelectorAll(CH).length;
        expect(charts >= 1).toBe(true);   // the correlation matrix is a createChart heat map
        expect(fake.live.size).toBe(charts);
        const created0 = fake.created;
        for (let i = 0; i < 6; i++) {   // the log-scale toggle re-renders every panel
          const box = /** @type {HTMLInputElement} */ (host.querySelector('.tl-bar input[type=checkbox]'));
          box.checked = !box.checked;
          box.dispatchEvent(new Event('change'));
          await wait(60);
          expect(fake.orphans(host)).toBe(0);
          expect(fake.live.size).toBe(host.querySelectorAll(CH).length);
        }
        expect(fake.created > created0).toBe(true);
        flags.failAnalysis = true;   // the reload fails: the region shows an error box, the old charts must be gone
        /** @type {HTMLElement} */ (button(host, 'Reload')).click();
        await until(() => (host.textContent || '').includes('analysis failed'));
        expect(host.querySelectorAll(CH).length).toBe(0);
        expect(fake.live.size).toBe(0);
        inst.unmount();
        expect(fake.live.size).toBe(0);
      } finally { host.remove(); fake.restore(); }
    });
  });

  describe('radar attributes tab chart lifecycle', () => {
    /** Mount on a stubbed backend. @param {Record<string, any>} ts0 @param {(u: string) => any} responder */
    async function withRadar(ts0, responder, /** @type {(root: HTMLElement, fake: ReturnType<typeof installFakeRO>) => Promise<void>} */ body) {
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u) => responder(u));
      const fake = installFakeRO();
      const root = document.createElement('div');
      document.body.append(root);
      const state = { run: 'r', frame: 0, seq: null };
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: () => ctx._ts || (ctx._ts = { ...ts0 }), navigate() {}, store: { getState: () => state, subscribe: () => () => {} } };
      try {
        const inst = RADAR.mount(root, ctx);
        await body(root, fake);
        inst.unmount();
        expect(fake.live.size).toBe(0);
      } finally { globalThis.fetch = orig; root.remove(); fake.restore(); }
    }

    it('a failed recompute drops the distribution chart of the old result', async () => {
      let fail = false;
      await withRadar({ view: 'dist' }, (u) => {
        if (u.includes('/catalogue')) return RA.jsonRes({ run: 'r', sensors: [{ id: 'radar' }], has_debug: true, notes: [] });
        if (u.includes('/summary')) return fail ? RA.jsonRes({ error: { code: 'boom', message: 'summary failed' } }, 500) : RA.jsonRes(RA.doc());
        return RA.jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, fake) => {
        await until(() => root.querySelectorAll(CH).length > 0);
        expect(fake.live.size).toBe(root.querySelectorAll(CH).length);
        expect(fake.live.size).toBe(1);
        fail = true;
        /** @type {HTMLElement} */ (button(root, 'Recompute')).click();
        await until(() => (root.textContent || '').includes('summary failed'));
        expect(root.querySelectorAll(CH).length).toBe(0);
        expect(fake.live.size).toBe(0);
      });
    });

    it('showing a track again (even twice in a row) keeps a single series chart', async () => {
      await withRadar({ view: 'track', trSeq: 's1', trId: '3' }, (u) => {
        if (u.includes('/catalogue')) return RA.jsonRes({ run: 'r', sensors: [{ id: 'radar' }], has_debug: true, notes: [] });
        if (u.includes('/summary')) return RA.jsonRes(RA.doc());
        if (u.includes('/track')) return RA.jsonRes({ frames: [0, 1, 2], features: { range_m: [10, 11, 12] }, fields: {}, groups: ['FP'] });
        return RA.jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, fake) => {
        await until(() => root.querySelectorAll(CH).length > 0);
        expect(fake.live.size).toBe(1);
        for (let i = 0; i < 4; i++) {
          const show = /** @type {HTMLElement} */ (button(root, 'Show'));
          show.click();
          if (i % 2) show.click();   // two requests in flight: both answers arrive
          await wait(120);
          expect(fake.orphans(root)).toBe(0);
          expect(fake.live.size).toBe(root.querySelectorAll(CH).length);
          expect(fake.live.size).toBe(1);
        }
      });
    });

    it('a slow answer of an older track request never replaces the newer one', async () => {
      let n = 0;
      await withRadar({ view: 'track', trSeq: 's1', trId: '3' }, async (u) => {
        if (u.includes('/catalogue')) return RA.jsonRes({ run: 'r', sensors: [{ id: 'radar' }], has_debug: true, notes: [] });
        if (u.includes('/summary')) return RA.jsonRes(RA.doc());
        if (u.includes('/track')) {
          const k = ++n;
          if (k === 2) await wait(150);   // the second request answers after the third
          return RA.jsonRes({ frames: [0, 1, 2], features: { range_m: [10, 11, 12] }, fields: {}, groups: [`G${k}`] });
        }
        return RA.jsonRes({ error: { code: 'not_found', message: 'x' } }, 404);
      }, async (root, fake) => {
        await until(() => (root.textContent || '').includes('groups: G1'));
        const show = /** @type {HTMLElement} */ (button(root, 'Show'));
        show.click(); show.click();
        await wait(300);
        expect((root.textContent || '').includes('groups: G3')).toBe(true);
        expect((root.textContent || '').includes('groups: G2')).toBe(false);
        expect(fake.live.size).toBe(1);
      });
    });
  });

  describe('reference points tab chart lifecycle', () => {
    it('re-renders keep the histogram charts bounded; unmount releases them', async () => {
      const orig = globalThis.fetch;
      const status = { tensors: true, has_radar: true, sequences: ['s1', 's2'], groups: [] };
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u) => {
        if (u.endsWith('/refpoints')) return RA.jsonRes({ enabled: true });
        if (u.includes('/status')) return RA.jsonRes(status);
        return RA.jsonRes(RP.doc());
      });
      const fake = installFakeRO();
      const root = document.createElement('div');
      document.body.append(root);
      const state = { run: 'r1', seq: 's1', filters: { scoreThr: 0.3 } };
      /** @type {any} */
      const ctx = { client: { base: '' }, tabState: () => ctx._ts || (ctx._ts = {}), navigate() {}, store: { getState: () => state, set() {}, subscribe: () => () => {} } };
      try {
        const inst = REFP.mount(root, ctx);
        await until(() => (root.textContent || '').includes('Per sequence'));
        const charts = root.querySelectorAll(CH).length;
        expect(charts >= 1).toBe(true);
        expect(fake.live.size).toBe(charts);
        const created0 = fake.created;
        for (let i = 0; i < 6; i++) {   // the colour-scale toggle re-renders the whole tab
          /** @type {HTMLElement} */ (button(root, i % 2 ? 'log' : 'linear')).click();
          await wait(40);
          expect(fake.orphans(root)).toBe(0);
          expect(fake.live.size).toBe(charts);
        }
        expect(fake.created > created0).toBe(true);
        inst.unmount();
        expect(fake.live.size).toBe(0);
      } finally { globalThis.fetch = orig; root.remove(); fake.restore(); }
    });
  });

  describe('tracking tab chart lifecycle', () => {
    it('a failed reload drops the detail chart of the old sequence', async () => {
      const fake = installFakeRO();
      const root = document.createElement('div');
      document.body.append(root);
      try {
        const mock = new MockBackend();
        mock.latencyMs = 0;
        const client = new ApiClient({ mock });
        const store = createStore({ run: 'mock_baseline', seq: 'seq_0001', frame: 3 });
        const data = new DataService(client, store);
        const raw = await data.tracks('mock_baseline', 'seq_0001');
        const first = (Array.isArray(raw) ? raw : raw.tracks)[0].track_id;
        store.set({ selectedTrack: first });
        /** @type {Record<string, any>} */ const ts = {};
        const ctx = /** @type {any} */ ({ store, data, client, bus: createEmitter(), navigate() {}, tabState: () => ts, layout: () => ({ enabled: false, panel: (/** @type {string} */ _n, d = true) => d, split: (/** @type {string} */ _n, /** @type {number} */ d) => d }) });
        const inst = TRACKING.mount(root, ctx);
        await until(() => root.querySelectorAll(CH).length > 0);
        expect(fake.live.size).toBe(1);
        data.tracks = async () => { throw new Error('tracks failed'); };
        store.setFilters({ scoreThr: 0.45 });   // reload (debounced 50 ms) now fails
        await until(() => (root.textContent || '').includes('tracks failed'));
        expect(root.querySelectorAll(CH).length).toBe(0);
        expect(fake.live.size).toBe(0);
        inst.unmount();
        expect(fake.live.size).toBe(0);
      } finally { root.remove(); fake.restore(); }
    });
  });
}
