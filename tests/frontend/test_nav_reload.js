// @ts-check
/** Frame normalisation (a capture that starts mid-sequence, run / sequence switches, URL state), "Reload data" and the missing-frame error. */
import { describe, it, expect } from './runner.js';

/** @param {string} id @param {number[]} frames */
const seqOf = (id, frames) => ({ id, name: null, frames: frames.map((index) => ({ index, timestamp_ns: index * 1000 })) });
const range = (/** @type {number} */ a, /** @type {number} */ b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

/** @param {string} base */
export async function register(base) {
  const F = await import(base + 'js/core/frameIndex.js');
  const S = await import(base + 'js/core/store.js');
  const Rt = await import(base + 'js/core/router.js');
  const RL = await import(base + 'js/core/reload.js');
  const D = await import(base + 'js/api/data.js');
  const KB = await import(base + 'js/core/keyboard.js');
  const UI = await import(base + 'js/components/ui.js');
  const { bus } = await import(base + 'js/core/events.js');

  const MA = { sequences: [seqOf('s1', range(37, 60)), seqOf('s2', [5, 6, 7])] };
  const MB = { sequences: [seqOf('s1', range(10, 20))] };

  describe('frame normalisation', () => {
    it('snapFrame: before the range gives the first frame, after it the last, a gap the nearest, a present one itself', () => {
      const fl = [37, 38, 39, 50];
      expect(F.snapFrame(fl, 0)).toBe(37);
      expect(F.snapFrame(fl, 38)).toBe(38);
      expect(F.snapFrame(fl, 99)).toBe(50);
      expect(F.snapFrame(fl, 49)).toBe(50);
      expect(F.snapFrame([], 7)).toBe(7);
    });
    it('normalizeNav: frame 0 of a sequence that starts at 37 becomes 37; an unknown sequence becomes the first one; valid state is left alone', () => {
      expect(F.normalizeNav(MA, { run: 'a', seq: 's1', frame: 0 })).toEqual({ frame: 37 });
      expect(F.normalizeNav(MA, { run: 'a', seq: 's1', frame: 40 })).toBeNull();
      expect(F.normalizeNav(MA, { run: 'a', seq: 'gone', frame: 0 })).toEqual({ seq: 's1', frame: 37 });
      expect(F.normalizeNav(MA, { run: 'a', seq: null, frame: 6 })).toEqual({ seq: 's1', frame: 37 });
      expect(F.normalizeNav(MA, { run: 'a', seq: 's2', frame: 0 })).toEqual({ frame: 5 });
      expect(F.normalizeNav(null, { run: 'a', seq: 's1', frame: 0 })).toBeNull();
      expect(F.normalizeNav(MA, { run: null, seq: 's1', frame: 0 })).toBeNull();
      expect(F.normalizeNav({ sequences: [] }, { run: 'a', seq: 's1', frame: 0 })).toBeNull();
    });
    it('the store corrects the frame in the same update, so no listener sees frame 0 of a sequence that starts at 37', () => {
      const manifests = /** @type {Record<string, any>} */ ({ a: MA, b: MB });
      const st = S.createStore();
      st.setNormalizer((next, prev) => (next.run === prev.run && next.seq === prev.seq && next.frame === prev.frame ? null : F.normalizeNav(manifests[/** @type {string} */ (next.run)] || null, next)));
      /** @type {number[]} */ const seen = [];
      st.subscribe((s) => seen.push(s.frame), (s) => [s.frame]);
      st.set({ run: 'a', seq: 's1', frame: 0 });
      expect(st.getState().frame).toBe(37);
      expect(seen).toEqual([37]);                                   // never 0
      st.set({ frame: 45 });
      expect(st.getState().frame).toBe(45);
      st.set({ frame: 3 });
      expect(st.getState().frame).toBe(37);
    });
    it('the URL frame=0 is corrected to 37 (router -> store)', () => {
      const st = S.createStore();
      st.setNormalizer((next, prev) => (next.run === prev.run && next.seq === prev.seq && next.frame === prev.frame ? null : F.normalizeNav(next.run === 'a' ? MA : null, next)));
      const { patch } = Rt.parseHash('#/overview?run=a&seq=s1&frame=0', ['overview'], 'overview');
      st.set(patch);
      expect(st.getState().frame).toBe(37);
      expect(Rt.buildHash(st.getState())).toContain('frame=37');
    });
    it('switching run keeps a valid frame and snaps an invalid one', () => {
      const manifests = /** @type {Record<string, any>} */ ({ a: MA, b: MB });
      const st = S.createStore({ run: 'a', seq: 's1', frame: 45 });
      st.setNormalizer((next, prev) => (next.run === prev.run && next.seq === prev.seq && next.frame === prev.frame ? null : F.normalizeNav(manifests[/** @type {string} */ (next.run)] || null, next)));
      st.set({ run: 'b' });                                          // b has frames 10..20: 45 is after the range
      expect(st.getState().frame).toBe(20);
      st.set({ frame: 12 });
      st.set({ run: 'a' });                                          // a has 37..60: 12 is before the range
      expect(st.getState().frame).toBe(37);
      st.set({ frame: 50 });
      st.set({ seq: 's2' });                                         // s2 has 5..7
      expect(st.getState().frame).toBe(7);
      st.set({ run: 'b', frame: 15, seq: 's1' });
      expect(st.getState().frame).toBe(15);
    });
    it('the address bar is rewritten when the store corrected the URL frame without changing its own state', () => {
      const old = location.hash;
      try {
        history.replaceState(null, '', location.pathname + location.search + '#/overview?run=a&seq=s1&frame=0');
        const st = S.createStore({ run: 'a', seq: 's1', frame: 37, tab: 'overview' });     // state already holds the valid frame
        st.setNormalizer((next, prev) => (next.run === prev.run && next.seq === prev.seq && next.frame === prev.frame ? null : F.normalizeNav(MA, next)));
        const stop = Rt.startRouter(st, { validTabs: ['overview'], defaultTab: 'overview' });
        stop();
        expect(st.getState().frame).toBe(37);
        expect(location.hash).toContain('frame=37');
        expect(location.hash.includes('frame=0')).toBe(false);
      } finally {
        history.replaceState(null, '', location.pathname + location.search + old);
      }
    });
    it('a run whose manifest is not known yet is left to the async validation', () => {
      const st = S.createStore();
      st.setNormalizer((next, prev) => (next.run === prev.run && next.seq === prev.seq && next.frame === prev.frame ? null : F.normalizeNav(null, next)));
      st.set({ run: 'c', seq: 's1', frame: 0 });
      expect(st.getState().frame).toBe(0);
    });
    it('a throwing normalizer never blocks a state change', () => {
      const st = S.createStore();
      st.setNormalizer(() => { throw new Error('boom'); });
      const old = console.error;
      console.error = () => {};
      try { st.set({ frame: 4 }); } finally { console.error = old; }
      expect(st.getState().frame).toBe(4);
    });
    it('DataService remembers manifests for a synchronous look and forgets them on clearCaches', async () => {
      let calls = 0;
      const client = { manifest: async () => { calls++; return MA; } };
      const data = new D.DataService(/** @type {any} */ (client), S.createStore());
      expect(data.peekManifest('a')).toBeNull();
      await data.manifest('a');
      expect(data.peekManifest('a')).toBe(MA);
      expect(data.peekManifest(null)).toBeNull();
      data.clearCaches();
      expect(data.peekManifest('a')).toBeNull();
      expect(calls).toBe(1);
    });
    it('firstFrameOf: the first frame of the sequence, else of the first sequence, null without frames', () => {
      expect(RL.firstFrameOf(MA, 's1')).toEqual({ seq: 's1', frame: 37 });
      expect(RL.firstFrameOf(MA, 's2')).toEqual({ seq: 's2', frame: 5 });
      expect(RL.firstFrameOf(MA, 'gone')).toEqual({ seq: 's1', frame: 37 });
      expect(RL.firstFrameOf({ sequences: [] }, 's1')).toBeNull();
      expect(RL.firstFrameOf({ sequences: [seqOf('e', [])] }, 'e')).toBeNull();
      expect(RL.firstFrameOf(null, null)).toBeNull();
    });
  });

  describe('run selector', () => {
    it('the latest pick wins when manifests arrive out of order', async () => {
      /** @type {Record<string, (v: any) => void>} */ const release = {};
      const data = { manifest: (/** @type {string} */ r) => new Promise((res) => { release[r] = res; }) };
      const st = S.createStore();
      const pick = RL.createRunPicker({ data, store: st });
      const first = pick('a');
      const second = pick('b');
      release.b(MB);
      expect(await second).toBe(true);
      release.a(MA);                                           // the slow, older answer arrives last
      expect(await first).toBe(false);
      expect(st.getState().run).toBe('b');
    });
    it('a failing manifest still selects the run (ensureValid reports it)', async () => {
      const st = S.createStore();
      const pick = RL.createRunPicker({ data: { manifest: async () => { throw new Error('x'); } }, store: st });
      expect(await pick('z')).toBe(true);
      expect(st.getState().run).toBe('z');
    });
  });

  describe('missing frame error', () => {
    it('is recognised only for a 404 "has no frame"', () => {
      expect(UI.isMissingFrame({ status: 404, message: "run 'r': sequence 'x' has no frame 0" })).toBe(true);
      expect(UI.isMissingFrame({ status: 404, message: "unknown run 'r'" })).toBe(false);
      expect(UI.isMissingFrame({ status: 500, message: 'has no frame 0' })).toBe(false);
      expect(UI.isMissingFrame(null)).toBe(false);
    });
    it('the error box offers "Go to first frame", which asks the shell for it; other errors do not', () => {
      const box = UI.errorBox({ status: 404, message: "run 'r': sequence 'x' has no frame 0" }, () => {});
      const b = /** @type {HTMLButtonElement | null} */ (box.querySelector('[data-role="first-frame"]'));
      expect(!!b).toBe(true);
      expect(/** @type {HTMLButtonElement} */ (b).textContent).toBe('Go to first frame');
      let fired = 0;
      const off = bus.on('goto-first-frame', () => { fired++; });
      /** @type {HTMLButtonElement} */ (b).click();
      off();
      expect(fired).toBe(1);
      expect(UI.errorBox({ status: 500, message: 'x' }).querySelector('[data-role="first-frame"]')).toBeNull();
    });
  });

  describe('reload data', () => {
    it('drops the caches, asks the backend again without the cache and returns the fresh run list', async () => {
      /** @type {string[]} */ const log = [];
      const client = { invalidate: (/** @type {any} */ p) => log.push(`invalidate:${p ?? 'all'}`), runs: async (/** @type {any} */ o) => { log.push(`runs:${JSON.stringify(o)}`); return [{ run_id: 'new' }]; } };
      const data = { clearCaches: () => log.push('data') };
      const fb = { clear: () => log.push('frameBuffer') };
      const runs = await RL.reloadData({ client, data, frameBuffer: fb });
      expect(runs).toEqual([{ run_id: 'new' }]);
      expect(log).toEqual(['data', 'invalidate:all', 'frameBuffer', 'runs:{"cache":false}']);
    });
    it('a run list that is not a list becomes empty; a failing request rejects (the shell reports it)', async () => {
      const data = { clearCaches() {} };
      expect((await RL.reloadData({ client: { invalidate() {}, runs: async () => ({ x: 1 }) }, data })).length).toBe(0);
      await expect(RL.reloadData({ client: { invalidate() {}, runs: async () => { throw new Error('down'); } }, data })).toReject();
    });
    it('Shift+R is the shortcut; plain r is not; Ctrl+Shift+R (browser hard reload) is left alone', () => {
      expect(KB.actionForKey({ key: 'R', shiftKey: true })).toBe('reload');
      expect(KB.actionForKey({ key: 'r' })).toBeNull();
      expect(KB.actionForKey({ key: 'R' })).toBeNull();
      expect(KB.actionForKey({ key: 'R', shiftKey: true, ctrlKey: true })).toBeNull();
    });
  });
}
