// @ts-check
/** Scorecard (tabs/scorecard*.js): which state is shown, a store that cannot be read, models that are not ready. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const O = await import(base + 'js/tabs/scorecard_logic.js');
  const P = await import(base + 'js/tabs/scorecard.js');
  const T = await import(base + 'js/tabs/scorecard_store.js');

  const model = (/** @type {string} */ id, /** @type {any} */ o = {}) => ({ id, name: id, state: 'ready', n_recordings: 3, waiting: 0, ...o });
  const cat = (/** @type {any[]} */ models, /** @type {any} */ facts = { recordings: 340, frames: 1200, dataset_name: 'set', complete: true }) => ({ dataset_version: 'abcdef0123456789', models, recordings: [], store: { facts } });
  const status = { enabled: true, settings: { store_folder: '/s' }, store: { state: 'ok' } };
  const input = (/** @type {any} */ o = {}) => ({ status, catalogue: cat([]), catalogueError: null, live: [], ...o });

  describe('scorecard.state', () => {
    it('scene facts without a model', () => {
      const s = O.scorecardState(input());
      expect([s.state, s.models.length, s.a, s.b, s.running].join()).toBe('facts,0,,,');
    });
    it('nothing: no facts, with the plug-in off too', () => {
      expect(O.scorecardState(input({ catalogue: cat([], null) })).state).toBe('nothing');
      expect(O.scorecardState(input({ status: null, catalogue: null })).state).toBe('nothing');
    });
    it('one and many models, newest first, and the choice is kept', () => {
      expect(O.scorecardState(input({ catalogue: cat([model('a')]) })).state).toBe('one');
      const s = O.scorecardState(input({ catalogue: cat([model('a'), model('b')]) }));
      expect([s.state, s.a, s.b].join()).toBe('many,b,');
      const picked = O.scorecardState(input({ catalogue: cat([model('a'), model('b')]), choice: { a: 'a', b: 'b' } }));
      expect([picked.a, picked.b].join()).toBe('a,b');
      expect(O.scorecardState(input({ catalogue: cat([model('a'), model('b')]), choice: { a: 'gone', b: 'b' } })).b).toBeNull();   // a = b is no comparison
    });
    it('the running command', () => {
      const run = { name: 'x', title: 'Overnight', status: 'running', started: 0 };
      expect(O.scorecardState(input({ live: [run] })).running).toBe(run);
    });
  });

  describe('scorecard.run a model', () => {
    it('the results go beside the facts, every run into a folder of its own', async () => {
      const { drawStore } = await import(base + 'js/tabs/scorecard_store.js');
      const proposed = (/** @type {any[]} */ rows) => {
        const host = document.createElement('div'), states = /** @type {any} */ ({});
        const ctx = /** @type {any} */ ({ tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}), navigate: () => {} });
        const i = input({ rows });
        drawStore(host, { ctx, view: O.scorecardState(i), input: i, choose: () => {}, reload: () => {} });
        /** @type {HTMLButtonElement} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'Run a model over the dataset')).click();
        const v = states.launcher.values.overnight;
        return `${v.NIGHT_BASE}|${v.NIGHT_STORE}|${v.NIGHT_RUNS}`;
      };
      expect(proposed([])).toBe('/s|/s_results|resume');
    });
  });

  describe('scorecard.problem', () => {
    it('a damaged store says why; a folder that is not set is no problem', () => {
      const bad = { ...status, store: { state: 'problem', message: 'the catalog is damaged' } };
      expect(O.scorecardState(input({ status: bad, catalogue: null })).problem?.message).toBe('the catalog is damaged');
      expect(O.scorecardState(input({ status: { enabled: true, settings: { store_folder: ' ' }, store: { state: 'problem', message: 'not set' } }, catalogue: null })).problem).toBeNull();
    });
    it('a failed catalogue or status is said, never an empty page', () => {
      const s = O.scorecardState(input({ catalogue: null, catalogueError: new Error('boom') }));
      expect([s.state, s.problem?.action].join()).toBe('nothing,again');
      expect(s.problem?.message.includes('boom')).toBe(true);
      expect(O.scorecardState(input({ status: null, statusError: new Error('it did not answer within 60 s'), catalogue: null })).problem?.message.includes('did not answer')).toBe(true);
    });
  });

  describe('scorecard.lines', () => {
    it('names the facts with counts, data set and version', () => {
      expect(O.factsLine(cat([]))).toBe('Scene facts are ready: 340 sequences, 1,200 frames · set, version abcdef01');
      expect(O.factsLine(cat([], { recordings: 1, dataset_name: null }))).toBe('Scene facts are ready: 1 sequence · version abcdef01');
    });
    it('no model that is not ready is left out', () => {
      const c = cat([model('a'), model('b', { state: 'not_matched', matched_version: null }), model('c', { waiting: 2 }), model('d', { state: 'not_matched', matched_version: 'older' })]);
      expect(O.notReady(c).map((m) => m.id).join()).toBe('d,c,b');
      expect(O.otherVersion(c).map((m) => m.id).join()).toBe('d');
      expect(O.readyModels(c).map((m) => m.id).join()).toBe('c,a');
      expect(O.notReadyLine(c.models[1], 'B')).toBe('B: boxes are stored, labels not connected yet');
      expect(O.notReadyLine(c.models[2], 'C')).toBe('C: labels not connected yet for 2 sequences');
    });
    it('says what runs and since when', () => {
      const at = new Date(2026, 0, 1, 21, 4).getTime() / 1000;
      expect(O.runningLine({ name: 'n', title: 'Run a model', status: 'running', started: at })).toBe('Run a model is running · started 21:04');
    });
    it('the workbench itself is no run in progress: the numbers do not wait for it', () => {
      const run = (/** @type {any} */ o) => ({ status: 'running', name: '20261231_214000_1_overnight', ...o });
      expect([P.isLive(run({})), P.isLive(run({ is_workbench: true })), P.isLive(run({ name: '20261231_214000_1_60_workbench' })), P.isLive(run({ name: '20261231_214000_1_workbench' })),
        P.isLive(run({ name: '20261231_214000_1_61_workbench_validation' })), P.isLive(run({ status: 'ok' }))].join()).toBe('true,false,false,false,true,false');
    });
    it('a button whose work takes a while says so, cannot be clicked twice, and comes back', async () => {
      let done = () => {}, n = 0;
      const b = T.slowButton('Go', 'Looking …', () => { n += 1; return new Promise((r) => { done = () => r(null); }); });
      b.click(); b.click();
      expect(`${b.textContent}|${b.disabled}|${n}`).toBe('Looking …|true|1');
      done();
      await new Promise((r) => setTimeout(r, 0));
      expect(`${b.textContent}|${b.disabled}`).toBe('Go|false');
    });
    it('the worst sequence is the one with the most misses', () => {
      expect(O.worstSequence({ by: [{ group: 'x', fn: 1 }, { group: 'y', fn: 4 }, { group: 'z', fn: 0 }] })).toBe('y');
      expect(O.worstSequence({ by: [{ group: 'z', fn: 0 }] })).toBeNull();
    });
  });

  describe('scorecard.numbers', () => {
    it('one row per class with something in it, most objects first', () => {
      const rows = O.classRows({ by: [{ group: 'a', labels: 2, tp: 1, fn: 1, fp: 0, recall: 0.5, precision: 1 }, { group: 'b', labels: 9, tp: 9, fn: 0, fp: 1, recall: 1, precision: 0.9 }, { group: 'none', labels: 0, fp: 0 }] });
      expect(rows.map((/** @type {any} */ r) => r.name).join()).toBe('b,a');
      expect(rows[1]).toEqual({ name: 'a', objects: 2, found: 1, missed: 1, false: 0, seen: null, right: null, recall: 0.5, precision: 1 });
      const [one] = O.classRows({ by: [{ group: 'a', labels: 4, tp: 1, fn: 3, fp: 2, detection: { found_share: 0.75, right_class_share: 1 / 3 } }] });
      expect([one.seen, one.right]).toEqual([0.75, 1 / 3]);
      expect(O.classCondition("it's")).toBe("class = 'it''s'");
    });
    it('the first three weak spots; with two models only what clearly changed', () => {
      const rows = [1, 2, 3, 4].map((rank) => ({ rank }));
      expect(O.topWeak({ misses: { rows } }, 3).rows.length).toBe(3);
      const two = O.topWeak({ misses: { rows }, compare: { misses: { rows: [{ verdict: 'no clear change' }, { verdict: 'worse' }] } } }, 3);
      expect([two.kind, two.rows.length].join()).toBe('changed,1');
      expect(O.topWeak({}, 3).rows.length).toBe(0);
    });
    it('the label kinds of an answer, the largest first', () => {
      const a = (/** @type {string} */ label_kind, /** @type {number} */ labels, run = 0) => ({ run, label_kind, counts: { labels }, unknown: { labels: 0 } });
      expect(O.labelKinds({ answers: [a('manual', 2), a('auto', 7), a('auto', 7, 1)] }).join()).toBe('auto,manual');
    });
  });

  describe('scorecard.numbers page', () => {
    const answer = { answer: { kind: 'metrics', answers: [], selection: { parts: [] } } };
    /** @param {(path: string, doc: any) => Promise<any>} post */
    const make = async (post, o = {}) => {
      const N = await import(base + 'js/tabs/scorecard_numbers.js');
      const posts = /** @type {[string, any][]} */ ([]);
      const view = N.createNumbers({ ctx: /** @type {any} */ ({ client: { base: '' } }), model: 'm1', reference: null, kind: '', running: false, synthetic: [], setKind() {}, shown() {},
        api: /** @type {any} */ ({ post: (/** @type {string} */ path, /** @type {any} */ doc) => { posts.push([path, doc]); return post(path, doc); } }), ...o });
      return { view, posts, N };
    };
    it('waits while a run is in progress, until asked', async () => {
      const { view, posts, N } = await make(async () => answer, { running: true });
      expect(view.el.textContent.includes(N.WAITING_TEXT)).toBe(true);
      expect(posts.length).toBe(0);
      view.el.querySelector('button').click();
      expect(posts.map((p) => p[0]).join()).toBe('metrics/run');
      view.unmount();
    });
    it('leaving the page while it calculates stops the calculation; the late answer draws nothing', async () => {
      /** @type {(v: any) => void} */ let done = () => {};
      const { view, posts } = await make((path) => (path === 'metrics/run' ? new Promise((r) => { done = r; }) : Promise.resolve({})));
      view.unmount();
      expect(posts.filter((p) => p[0] === 'metrics/cancel').length).toBe(3);
      expect(posts.filter((p) => p[0] === 'metrics/cancel')[0][1].client).toBe(posts[0][1].client);
      done(answer);
      await new Promise((r) => setTimeout(r, 10));
      expect(view.el.textContent.includes('Calculating')).toBe(true);
      expect(posts.some((p) => p[0] === 'metrics/weakspots')).toBe(false);
    });
    it('a refusal is said in the words of the backend, with a way to try again', async () => {
      const { view } = await make(async () => { throw Object.assign(new Error('the store is damaged'), { code: 'store_error' }); });
      await new Promise((r) => setTimeout(r, 10));
      expect(view.el.textContent.includes('the store is damaged')).toBe(true);
      expect(view.el.querySelector('button').textContent).toBe('Try again');
      view.unmount();
    });
  });

  describe('scorecard.two models and the reasons', () => {
    // one answer as the module gives it (the fields the page reads), a row per class named after its run
    const answer = (/** @type {number} */ run, /** @type {string} */ group, /** @type {number} */ fn) => {
      const rate = { value: 0.5, low: 0.5, high: 0.5 };
      return { run, label_kind: 'auto', rule: 'strict', counts: { labels: 10, tp: 10 - fn, fn, fp: 1, unknown_hits: 0, unknown_misses: 0, unknown_false: 0, recordings: 4, frames: 40 },
        recall: rate, precision: rate, f1: rate, false_boxes: { value: 1, high: 1, per_100_frames: 2.5, frames: 40 }, edge: {}, unknown: { labels: 0, false_boxes: 0 }, errors: { hits: 0 },
        interval: { recordings: 4, needed: 20, interval: null }, ap: { available: false, reason: 'none' }, why_missed: { missed: fn, score: 0, class: 0, position: fn, nothing: 0 },
        by: [{ group, labels: 10, tp: 10 - fn, fn, fp: 1, recall: 0.5, precision: 0.5 }] };
    };
    const doc = { kind: 'metrics', runs: [{ run_name: 'a' }, { run_name: 'b' }], selection: { parts: [] }, scene: [], messages: [],
      operating_point: { distance_m: 2, score_limit: 0.3, score_given: false, score_by_class: {}, any_class: false }, answers: [answer(0, 'of_reference', 1), answer(1, 'of_selected', 5)] };
    const why = { kind: 'why', catalogue: [], answers: [{ misses: { total: 1, causes: [] } }, { misses: { total: 5, causes: [{ id: 'c', coarse: 'nothing', n: 5, title: 't', area: 'model' }] } }] };
    const tick = () => new Promise((r) => setTimeout(r, 20));
    /** @param {(path: string) => Promise<any>} post @param {string | null} reference */
    const make = async (post, reference) => {
      const N = await import(base + 'js/tabs/scorecard_numbers.js');
      const posts = /** @type {[string, any][]} */ ([]), tabs = /** @type {Record<string, any>} */ ({});
      const ctx = /** @type {any} */ ({ client: { base: '' }, tabState: (/** @type {string} */ id) => (tabs[id] ||= {}), navigate() {} });
      const view = N.createNumbers({ ctx, model: 'sel', reference, kind: '', running: false, synthetic: [], names: reference ? ['Ref', 'Sel'] : ['Sel'], setKind() {}, shown() {},
        api: /** @type {any} */ ({ post: (/** @type {string} */ path, /** @type {any} */ body) => { posts.push([path, body]); return post(path); } }) });
      await tick();
      return { view, posts, tabs };
    };
    const served = async (/** @type {string} */ path) => {
      if (path === 'metrics/run') return { answer: doc };
      if (path === 'metrics/why') return { answer: why };
      throw new Error('no weak spots here');
    };

    it('the reference is run A and the selected model run B, in every request; class table and reasons are the selected one\'s', async () => {
      const { view, posts, tabs } = await make(served, 'ref');
      for (const path of ['metrics/run', 'metrics/why', 'metrics/weakspots']) expect((posts.find((p) => p[0] === path) || [])[1].runs.join()).toBe('ref,sel');
      const text = view.el.textContent || '';
      expect([text.includes('of_selected'), text.includes('of_reference')].join()).toBe('true,false');
      expect(view.el.querySelector('.ov-whycard').textContent).toContain('5 objects');
      expect(view.el.querySelector('.ov-whycard').textContent).toContain('Sel');
      view.el.querySelector('.ov-whycard .mx-keys button').click();
      expect([tabs.cohorts.metrics.a, tabs.cohorts.metrics.b, tabs.cohorts.metrics.run, tabs.cohorts.metrics.why].join()).toBe('ref,sel,b,nothing');
      view.unmount();
    });
    it('two models with different ranges: no numbers, and one button matches the one that needs it, then calculates', async () => {
      let matched = false;
      const range = { all_m: 40, by_class: {} };
      const { view, posts } = await make(async (path) => {
        if (path === 'metrics/match') { matched = true; return { state: 'done', match_set_id: 'm3' }; }
        if (path === 'metrics/run' && !matched) throw Object.assign(new Error('long'), { code: 'ranges_differ', details: { range, range_text: '40 m', ranges: ['100 m', '40 m'], match: [{ index: 0, match_set_id: 'ref' }] } });
        return served(path);
      }, 'ref');
      expect(view.el.textContent).toContain('Ref: 100 m, Sel: 40 m');
      expect(view.el.textContent.includes('of_selected')).toBe(false);
      const button = view.el.querySelector('button');
      expect(button.textContent).toBe('Match Ref within 40 m');
      button.click();
      await tick(); await tick();
      expect((posts.find((p) => p[0] === 'metrics/match') || [])[1]).toEqual({ match_set_id: 'ref', to_compare: true, evaluation_range: range });
      expect(view.el.textContent).toContain('of_selected');
      view.unmount();
    });
    it('a model matched again as it is: the page takes the new match set instead of asking for the old one', async () => {
      const made = /** @type {any[]} */ ([]);
      const N = await import(base + 'js/tabs/scorecard_numbers.js');
      const api = /** @type {any} */ ({ get: async () => ({}), post: async (/** @type {string} */ path) => {
        if (path === 'metrics/match') return { state: 'done', match_set_id: 'new' };
        if (path === 'metrics/run') throw Object.assign(new Error('long'), { code: 'areas_differ', details: { match: [{ index: 1, match_set_id: 'sel' }] } });
        return {};
      } });
      const view = N.createNumbers({ ctx: /** @type {any} */ ({ client: { base: '' } }), model: 'sel', reference: 'ref', kind: '', running: false, synthetic: [], names: ['Ref', 'Sel'], setKind() {}, shown() {}, api,
        rematched: (/** @type {string} */ old, /** @type {string} */ now) => { made.push([old, now]); } });
      await tick();
      const button = view.el.querySelector('button');
      expect(button.textContent).toBe('Match Sel again');
      button.click();
      await tick(); await tick();
      expect(made).toEqual([['sel', 'new']]);
      view.unmount();
    });
    it('"Match again" names the model of the page, also when a stand-in match set answers for it', async () => {
      const { view, posts } = await make(async (path) => {
        if (path === 'metrics/match') return { state: 'done', match_set_id: 'new' };
        const got = await served(path);
        if (path === 'metrics/run') got.answer = { ...got.answer, runs: [{ match_set_id: 'standin_a', ignore_areas: { left_out: false, labels: 0, boxes: 0 } }, { match_set_id: 'standin_b', ignore_areas: { left_out: false, labels: 0, boxes: 0 } }] };
        return got;
      }, 'ref');
      const again = [...view.el.querySelectorAll('button')].filter((/** @type {any} */ b) => b.textContent === 'Match again');
      expect(again.length).toBe(2);
      /** @type {any} */ (again[1]).click();
      await tick();
      expect((posts.find((p) => p[0] === 'metrics/match') || [])[1]).toEqual({ match_set_id: 'sel' });
      view.unmount();
    });
    it('the reasons are asked as the metrics view asks them, and say "Calculating" until they are there', async () => {
      /** @type {(v: any) => void} */ let done = () => {};
      const { view, posts } = await make((path) => (path === 'metrics/why' ? new Promise((r) => { done = r; }) : served(path)), null);
      const W = await import(base + 'js/tabs/ext/metrics_why_logic.js');
      const body = (posts.find((p) => p[0] === 'metrics/why') || [])[1];
      expect(body).toEqual(W.whyBody({ text: '', runs: ['sel'], score: null, distance: 2, label_kind: 'auto' }, body.client));
      expect(view.el.querySelector('.ov-whycard').textContent).toContain('Calculating');
      view.unmount();
      expect(posts.some((p) => p[0] === 'metrics/cancel' && p[1].client === body.client)).toBe(true);
      done({ answer: why });
      await tick();
      expect(view.el.querySelector('.ov-whycard').textContent).toContain('Calculating');      // the late answer draws nothing
    });
  });
}
