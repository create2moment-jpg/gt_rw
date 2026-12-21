// @ts-check
/** Run difference finder (js/tabs/ext/run_diff*.js): the pure logic and the panel with a stubbed backend (nothing is shown while the feature is off). */
import { describe, it, expect } from './runner.js';

const DOC = {
  totals: { frames: 24, differing: 4, only_a: 1, only_b: 0, moved: 2, class_changed: 1, score: 2.75 },
  top: [{ seq: 's1', frame: 5, only_a: 1, only_b: 0, moved: 0, class_changed: 0, moved_mean: 0, score: 1 },
    { seq: 's2', frame: 8, only_a: 0, only_b: 0, moved: 1, moved_mean: 0.5, score: 0.25 }],
  sequences: [{ seq: 's1', frames: 12, score: 1.5, series: [[3, 0.5], [5, 1]] }, { seq: 's2', frames: 12, score: 1.25, series: [[7, 1], [8, 0.25]] }],
};

/** @param {boolean} enabled */
function stubFetch(enabled) {
  const real = window.fetch;
  window.fetch = /** @type {any} */ (async (/** @type {string} */ url, /** @type {any} */ init) => {
    const body = url.endsWith('/frames') ? DOC : { enabled };
    return { ok: true, status: 200, statusText: 'OK', headers: { get: () => 'application/json' }, text: async () => JSON.stringify(body), init };
  });
  return () => { window.fetch = real; };
}

/** @param {any} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/run_diff_logic.js');
  const M = await import(base + 'js/tabs/ext/run_diff.js');

  describe('run difference logic', () => {
    it('the request carries the runs and only the thresholds that are set', () => {
      expect(JSON.stringify(L.requestBody('a', 'b', { scoreThr: 0.4, distThr: '' }))).toBe('{"a":"a","b":"b","score_thr":0.4}');
      expect(JSON.stringify(L.requestBody('a', 'b'))).toBe('{"a":"a","b":"b"}');
    });
    it('rows keep the ranking and a click shows that frame', () => {
      const rows = L.rowsOf(DOC);
      expect(rows.map((/** @type {any} */ r) => r.key).join()).toBe('s1#5,s2#8');
      expect(JSON.stringify(L.framePatch(rows[0]))).toBe('{"seq":"s1","frame":5}');
      expect(L.rowsOf(null).length).toBe(0);
    });
    it('timeline bars are scaled to the largest score', () => {
      const t = L.timelines(DOC);
      expect(t.length).toBe(2);
      expect(t[1].bars[1].height).toBe(0.25);
      expect(L.timelines({ sequences: [{ seq: 's', series: [[0, 0]] }] })[0].bars[0].height).toBe(0);
    });
    it('the texts say difference, not better, and name empty and error cases in plain words', () => {
      expect(L.NOTE.includes('not which run is better')).toBe(true);
      expect(L.totalsLine(DOC)).toBe('4 of 24 shared frames differ: 1 only in A, 0 only in B, 2 moved, 1 changed class.');
      expect(L.totalsLine({ totals: { frames: 5, differing: 0 } })).toBe('The detections are identical in all 5 shared frames.');
      expect(L.errorText({ status: 404, message: 'run_diff is switched off' })).toBe('This feature is switched off (setting run_diff.enabled).');
      expect(L.errorText(new Error('the two runs share no frame'))).toBe('the two runs share no frame');
    });
  });

  describe('run difference panel', () => {
    const ctx = () => /** @type {any} */ ({ client: { base: '' }, store: { getState: () => ({ run: 'a', runB: 'b', filters: {} }), subscribe: () => () => {}, set: () => {} } });
    it('adds nothing while the feature is off', async () => {
      const restore = stubFetch(false);
      try {
        const host = document.createElement('div');
        const p = M.mountRunDiff(host, ctx());
        await new Promise((r) => setTimeout(r, 30));
        expect(host.children.length).toBe(0);
        p.destroy();
      } finally { restore(); }
    });
    it('shows a collapsed panel with the button while it is on, and a click on a row goes to the frame', async () => {
      const restore = stubFetch(true);
      try {
        const host = document.createElement('div');
        document.body.append(host);
        /** @type {any[]} */ const sets = [];
        const c = ctx();
        c.store.set = (/** @type {any} */ v) => sets.push(v);
        const p = M.mountRunDiff(host, c);
        await new Promise((r) => setTimeout(r, 30));
        const panel = host.querySelector('details');
        expect(!!panel && !panel.open).toBe(true);
        expect((host.textContent || '').includes(L.BUTTON)).toBe(true);
        const btn = Array.from(host.querySelectorAll('button')).find((b) => b.textContent === L.BUTTON);
        /** @type {HTMLElement} */ (btn).click();
        await new Promise((r) => setTimeout(r, 100));
        expect((host.textContent || '').includes('4 of 24 shared frames differ')).toBe(true);
        /** @type {HTMLElement} */ (host.querySelector('[role=button][title^="frame 5"]')).click();
        expect(JSON.stringify(sets[0])).toBe('{"seq":"s1","frame":5}');
        p.destroy();
        host.remove();
      } finally { restore(); }
    });
  });
}
