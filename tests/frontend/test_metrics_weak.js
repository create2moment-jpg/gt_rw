// @ts-check
/**
 * The weak spot finder (js/tabs/ext/metrics_weak*.js): shaping of the answer (tabs, bars, marks, texts), and the panel on a fake backend: it asks
 * once, shows the rows, drops an old answer, and a click hands the condition and the list to the metrics view.
 */
import { describe, it, expect } from './runner.js';

const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} cond */
async function until(cond) {
  for (let i = 0; i < 300; i++) { if (cond()) return; await wait(10); }
  throw new Error(`did not happen: ${cond}`);
}

/** @param {any} [o] */
function miss(o = {}) {
  return { rank: 1, title: 'Cars hidden by traffic, 20 to 40 m away', condition: "class = 'PassengerCar' AND (camera_visibility = 'hidden_by_traffic')", class: 'PassengerCar', cost: 40, cost_interval: [25, 55], confirmed: true,
    n: 120, recordings: 30, recall: 0.2, recall_similar: 0.93, share_of_class: 0.4, why: { score: 0, class: 2, position: 16, nothing: 73 }, examples: [{ recording_key: 'r1abcdefgh', frame_index: 3, object_key: 'o', class: 'PassengerCar', distance_m: 31.2 }],
    also: ['Cars hidden by traffic'], also_count: 1, events_all: 91, ...o };
}
/** @param {any} [o] */
function answer(o = {}) {
  return { kind: 'weakspots', data: { recordings: 40, find_recordings: 20, confirm_recordings: 20, hint_only: false, labels: 3840, misses: 400, false_boxes: 80, frames: 320 }, settings: { min_labels: 30, min_recordings: 10 }, messages: [],
    misses: { rows: [miss(), miss({ rank: 2, title: 'Large vehicles in a lane next to ours', cost: 20, confirmed: false })] },
    false: { rows: [{ rank: 1, title: 'False boxes for cars in our way', condition: 'class = \'PassengerCar\' AND (in_ego_path)', class: 'PassengerCar', cost: 30, cost_interval: [10, 50], confirmed: true, n: 500, recordings: 12, false_boxes: 60, per_100_frames: 18.7,
      share_of_all_false: 0.75, episodes: 14, examples: [], also: [], also_count: 0 }] }, compare: null, ...o };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/metrics_weak_logic.js');
  const W = await import(base + 'js/tabs/ext/metrics_weak.js');

  describe('weak spots: shaping the answer', () => {
    it('a note the module says for both runs is shown once', () => {
      expect(L.messagesOf({ messages: [{ level: 'note', text: 'a' }, { level: 'note', text: 'b' }, { level: 'note', text: 'a' }] }).map((/** @type {any} */ m) => m.text).join()).toBe('a,b');
      expect(L.messagesOf({}).length).toBe(0);
    });
    it('tabs: misses and false boxes always, better or worse and fixed or broken only with two runs', () => {
      expect(L.tabsOf(answer()).map((/** @type {any} */ t) => t.id)).toEqual(['misses', 'false']);
      const cmp = { misses: { rows: [{ verdict: 'better' }, { verdict: 'no clear change' }], fixed_broken: { fixed: { total: 5 }, broken: { total: 2 } } } };
      const t = L.tabsOf(answer({ compare: cmp }));
      expect(t.map((/** @type {any} */ x) => x.id)).toEqual(['misses', 'false', 'changed', 'fixed']);
      expect([t[2].n, t[3].n]).toEqual([1, 7]);
      expect(L.tabsOf(answer({ false: null })).map((/** @type {any} */ x) => x.id)).toEqual(['misses']);
    });
    it('a bar is the cost against the largest cost, and a cost of nothing or below is an empty bar', () => {
      const rows = [{ cost: 40 }, { cost: 10 }, { cost: -3 }, { cost: null }];
      const s = L.costScale(rows);
      expect(rows.map((r) => L.barShare(r.cost, s))).toEqual([1, 0.25, 0, 0]);
      expect(L.costScale([])).toBe(1);
    });
    it('every mark has a sign and words, never only a colour', () => {
      expect([L.mark(true).sign, L.mark(false).text, L.mark(null).text]).toEqual(['✓', 'not confirmed', 'only a hint']);
    });
    it('the lines of a row say recall against similar objects, the share and where the numbers come from', () => {
      const t = L.detailText(miss());
      expect(t).toContain('recall 20 % against 93 % for similar objects');
      expect(t).toContain('40 % of the misses of PassengerCar');
      expect(t).toContain('120 labels in 30 recordings');
      expect(L.detailText(answer().false.rows[0])).toContain('18.7 false boxes per 100 frames');
      expect(L.detailText({ ...answer().false.rows[0], episodes: null })).toContain('no track ids');
      expect(L.costText(miss())).toBe('40 misses more than similar objects (25 to 55)');
    });
    it('the reasons add up and the line names the most frequent one in words', () => {
      expect(L.whyOf(miss()).reduce((/** @type {number} */ s, /** @type {any} */ p) => s + p.share, 0)).toBeCloseTo(1);
      expect(L.whyLine(miss())).toBe('mostly nothing near (80 %)');
      expect(L.whyOf({ why: { score: 0, class: 0, position: 0, nothing: 0 } })).toEqual([]);
    });
    it('a click gives the condition, the list of its objects and run A', () => {
      expect(L.clickStep(miss(), 'misses')).toEqual({ text: miss().condition, list: 'misses', run: 'a' });
      expect(L.clickStep(answer().false.rows[0], 'false').list).toBe('false');
    });
    it('a change between two runs is read in words with its interval', () => {
      expect(L.changeText({ verdict: 'better', change: -12, events_a: 30, events_b: 18, interval: [-20, -5] })).toEqual({ what: 'better', text: '30 → 18 misses (−12)', interval: '-20 to -5' });
      expect(L.changeText({ verdict: 'no clear change', change: 0, events_a: 3, events_b: 3, interval: null }).what).toBe('no clear change');
    });
    it('the request has the two runs only when a second one is chosen, and the summary says when it is only a hint', () => {
      expect(L.requestOf({ a: 'm1', b: '', kind: '', score: null, distance: 2 }, 10, 'c').runs).toEqual(['m1']);
      expect(L.requestOf({ a: 'm1', b: 'm2', kind: 'auto', score: 0.4, distance: 2 }, 10, 'c')).toEqual({ runs: ['m1', 'm2'], kind: 'both', top: 10, label_kind: 'auto', score: 0.4, distance: 2, sensor_set: '', client: 'c' });
      expect(L.requestOf({ a: 'm1', b: '', kind: '', score: null, distance: 2, set: '1v5r' }, 10, 'c').sensor_set).toBe('1v5r');
      expect(L.summaryText(answer())).toContain('ranked on 20, confirmed on the other 20');
      expect(L.summaryText(answer({ data: { ...answer().data, hint_only: true, recordings: 2 } }))).toContain('only a hint');
    });
  });

  describe('weak spots: the panel', () => {
    const SETS = [{ match_set_id: 'm1', run_name: 'one', distances: [2] }, { match_set_id: 'm2', run_name: 'two', distances: [2] }];
    /** @param {{run?: (body: any) => any}} [o] */
    function panel(o = {}) {
      /** @type {any[]} */ const asked = [], opened = [], players = [];
      const api = { post: async (/** @type {string} */ path, /** @type {any} */ body, /** @type {AbortSignal} */ signal) => {
        if (path === 'metrics/cancel') return { cancelled: true };
        asked.push(body);
        const got = await (o.run ? o.run(body) : { answer: answer() });
        if (signal && signal.aborted) throw new DOMException('Aborted', 'AbortError');
        if (got.error) { const e = /** @type {any} */ (new Error(got.error)); e.code = 'bad_request'; throw e; }
        return got;
      } };
      const st = { a: 'm1', b: '', score: null, distance: 2, kind: '' };
      const p = W.createWeakPanel({ api, st, sets: () => SETS, life: new AbortController().signal, me: 'tab_x', kinds: () => [], openQuery: (/** @type {any} */ s) => opened.push(s), openPlayer: (/** @type {any} */ r) => players.push(r), restart() {} });
      document.body.append(p.el);
      return { p, asked, opened, players, st };
    }
    it('asks once, lists the situations with cost, mark and reasons, and a row opens its condition with the list', async () => {
      const { p, asked, opened } = panel();
      p.load();
      await until(() => p.el.querySelector('.wk-row:not(.wk-colhead)'));
      expect(asked.length).toBe(1);
      const rows = [...p.el.querySelectorAll('.wk-row:not(.wk-colhead)')];
      expect(rows.length).toBe(2);
      expect(rows[0].textContent).toContain('Cars hidden by traffic, 20 to 40 m away');
      expect(rows[0].textContent).toContain('✓ confirmed');
      expect(rows[1].textContent).toContain('? not confirmed');
      expect(rows[0].textContent).toContain('why missed: mostly nothing near');
      /** @type {HTMLElement} */ (rows[0]).click();
      expect(opened).toEqual([{ text: miss().condition, list: 'misses', run: 'a' }]);
      p.unmount();
      p.el.remove();
    });
    it('a row shows its two largest causes of why, for the missed ones and for the false boxes', async () => {
      const causes = [{ id: 'hidden_from_camera', title: 'Hidden from the camera', area: 'sensor', n: 60, share: 0.5 }, { id: 'score_low', title: 'Score too low', area: 'model', n: 30, share: 0.25 }];
      const a = answer();
      const { p } = panel({ run: () => ({ answer: { ...a, misses: { rows: [miss({ causes })] }, false: { rows: [{ ...a.false.rows[0], causes: [{ id: 'duplicate', title: 'Duplicate', area: 'model', n: 5, share: 0.5 }] }] } } }) });
      p.load();
      await until(() => p.el.querySelector('.wk-row:not(.wk-colhead)'));
      expect(p.el.querySelector('.wk-causes')?.textContent).toBe('largest causes: Hidden from the camera 50 % (sensor), Score too low 25 % (model)');
      const tab = [...p.el.querySelectorAll('button')].find((b) => (b.textContent || '').startsWith('False boxes'));
      /** @type {HTMLElement} */ (tab).click();
      await until(() => p.el.querySelector('.wk-causes'));
      expect(p.el.querySelector('.wk-causes')?.textContent).toBe('why false: Duplicate 50 % (model)');
      p.unmount();
      p.el.remove();
    });
    it('the false boxes tab lists false boxes with their rate per 100 frames', async () => {
      const { p } = panel();
      p.load();
      await until(() => p.el.querySelector('.wk-row:not(.wk-colhead)'));
      const tab = [...p.el.querySelectorAll('button')].find((b) => (b.textContent || '').startsWith('False boxes'));
      /** @type {HTMLElement} */ (tab).click();
      await until(() => (p.el.textContent || '').includes('per 100 frames'));
      expect(p.el.textContent).toContain('False boxes for cars in our way');
      p.unmount();
      p.el.remove();
    });
    it('examples are shown on request and open in the player', async () => {
      const { p, players } = panel();
      p.load();
      await until(() => p.el.querySelector('.wk-row:not(.wk-colhead)'));
      const show = [...p.el.querySelectorAll('.wk-ex button')].find((b) => b.textContent === 'Show examples');
      /** @type {HTMLElement} */ (show).click();
      const ex = [...p.el.querySelectorAll('.wk-ex button')].find((b) => (b.textContent || '').includes('frame 3'));
      /** @type {HTMLElement} */ (ex).click();
      expect(players.length).toBe(1);
      expect(players[0].object_key).toBe('o');
      p.unmount();
      p.el.remove();
    });
    it('a refusal is shown with a way to try again, and a hint is said plainly', async () => {
      let fail = true;
      const { p } = panel({ run: () => (fail ? { error: 'The store has no matched run.' } : { answer: answer({ data: { ...answer().data, hint_only: true, recordings: 2 }, messages: [{ level: 'warning', text: 'only 2 recordings: too little data' }] }) }) });
      p.load();
      await until(() => p.el.querySelector('[role=alert]'));
      expect(p.el.textContent).toContain('The store has no matched run.');
      fail = false;
      const again = [...p.el.querySelectorAll('button')].find((b) => b.textContent === 'Try again');
      /** @type {HTMLElement} */ (again).click();
      await until(() => p.el.querySelector('.wk-row:not(.wk-colhead)'));
      expect(p.el.textContent).toContain('only a hint');
      expect(p.el.textContent).toContain('too little data');
      p.unmount();
      p.el.remove();
    });
    it('an answer that is not the newest is dropped', async () => {
      let n = 0;
      const { p, st } = panel({ run: async () => { n++; const mine = n; await wait(mine === 1 ? 80 : 5); return { answer: answer({ misses: { rows: [miss({ title: `answer ${mine}` })] }, false: null }) }; } });
      p.load();
      st.b = 'm2';
      p.load(true);
      await until(() => (p.el.textContent || '').includes('answer 2'));
      await wait(120);
      expect(p.el.textContent).toContain('answer 2');
      expect((p.el.textContent || '').includes('answer 1')).toBe(false);
      p.unmount();
      p.el.remove();
    });
  });
}
