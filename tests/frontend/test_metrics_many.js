// @ts-check
/** Three or four models in one table (js/tabs/ext/metrics_many*.js): the choice of the runs, the numbers of the table with made-up answers, and the view around it. */
import { describe, it, expect } from './runner.js';

const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} cond */
async function until(cond) {
  for (let i = 0; i < 300; i++) { if (cond()) return; await wait(10); }
  throw new Error(`did not happen: ${cond}`);
}

const NAMES = ['camera', 'camera_lidar', 'yaw', 'radar'];
const SETS = NAMES.map((run_name, i) => ({ match_set_id: `m${i + 1}`, run_id: `r${i + 1}`, run_name, distances: [0.5, 1, 2, 4], score_limit: 0.3, lowest_score: i === 2 ? 0.1 : 0.05 }));
const diff = (/** @type {number | null} */ a, /** @type {number | null} */ b) => ({ a, b, difference: a === null || b === null ? null : b - a, better: null });

/**
 * An answer for the runs in the format of UI-2. @param {string[]} ids match sets
 * @param {{kind?: string | null, intervals?: boolean, models?: Record<number, any>, messages?: any[], distances?: number[], note?: string}} [o]
 */
function manyDoc(ids, { kind = null, intervals = true, models = {}, messages = [], distances = [0.5, 1, 2, 4], note = '' } = {}) {
  const all = ids.map((id, run) => { const n = Number(id.slice(1));
    return { run, recall: 0.5 + n / 10, precision: 0.9 - n / 20, f1: 0.6 + n / 50, fp: 10 * n, fp_per_100_frames: 5 * n, map: 0.3 + n / 20, position_error_m: 0.5 - n / 20, left_out: { frames: 0, labels: 0, boxes: 0 }, ...models[run] }; });
  const iv = { recordings: intervals ? 40 : 12, needed: 20, interval: intervals ? { recall: [0.01, 0.19], precision: [-0.1, 0.02], f1: [0, 0.04], fp: [-4, 24] } : null };
  const pairs = all.slice(1).map((m) => ({ a: 0, b: m.run, label_kind: kind, rows: ['same_limit', 'equal_false_boxes'].map((name) => {
    const moved = name === 'same_limit' ? 0 : -0.05, r = m.recall === null ? null : m.recall + moved;
    return { name, note: moved ? note : '', b: { recall: r }, interval: iv, difference: { recall: diff(all[0].recall, r), precision: diff(all[0].precision, m.precision), f1: diff(all[0].f1, m.f1), fp: diff(all[0].fp, m.fp), fp_per_100_frames: diff(all[0].fp_per_100_frames, m.fp_per_100_frames) } }; }) }));
  return { kind: 'metrics', runs: ids.map((match_set_id) => { const s = /** @type {any} */ (SETS.find((x) => x.match_set_id === match_set_id)); return { match_set_id, run_id: s.run_id, run_name: s.run_name }; }), selection: { parts: [] }, scene: [], messages,
    operating_point: { score_limit: 0.3, score_given: false, score_by_class: {}, distance_m: 2, any_class: false },
    answers: all.map((m) => ({ run: m.run, label_kind: kind, counts: { labels: 100, tp: 60, fn: 40, fp: m.fp, recordings: 12 }, unknown: { labels: 0, false_boxes: 0 }, ap: { available: false, reason: 'too few objects.' } })),
    comparisons: pairs, many: [{ label_kind: kind, ground: { recordings: 12, frames: 240, labels: 1234, hit_by_all: 50 }, map_distances: distances, models: all }], first_decides: { run: 0, sensor_set: '1v5r' } };
}
/** One or two runs, as little as the cards need. @param {string[]} ids */
function pairDoc(ids) {
  const r = { value: 0.8, low: 0.8, high: 0.8 }, d = manyDoc(ids);
  const a = (/** @type {number} */ run) => ({ run, label_kind: null, counts: { labels: 100, tp: 80, fn: 20, fp: 5, recordings: 2 }, recall: r, precision: r, f1: r, false_boxes: { value: 5, high: 5, per_100_frames: 5 }, unknown: { labels: 0, false_boxes: 0 }, edge: {}, errors: { hits: 0 },
    why_missed: { missed: 20, score: 20 }, ap: { available: false, reason: 'none' }, by: [] });
  return { ...d, many: undefined, comparisons: undefined, answers: ids.map((_, i) => a(i)), ...(ids.length > 1 ? { comparison: { common: { frames: 7, labels: 100 }, rows: [{ difference: d.comparisons[0].rows[0].difference, interval: {} }] } } : {}) };
}

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/tabs/ext/metrics_many_logic.js'), L = await import(base + 'js/tabs/ext/metrics_logic.js'), R = await import(base + 'js/tabs/ext/metrics_result.js');
  const G = await import(base + 'js/tabs/ext/metrics_range.js'), V = await import(base + 'js/tabs/ext/metrics_view.js'), S = await import(base + 'js/core/store.js'), F = await import(base + 'js/tabs/ext/result_layers_filter.js'), Go = await import(base + 'js/tabs/scorecard_go.js');

  describe('three or more models: the choice', () => {
    const st = (/** @type {any} */ o = {}) => ({ a: 'm1', b: 'm2', more: ['m3'], back: null, run: 'b', list: 'misses', why: 'score', ...o });
    it('add, take out, another one, make first; a list is closed when a third comes', () => {
      const s = st({ more: [] });
      M.setRunAt(s, 2, 'm3'); expect([M.chosenRuns(s), s.list, s.run]).toEqual([['m1', 'm2', 'm3'], '', 'a']);
      M.setRunAt(s, 1, 'm4'); expect(M.chosenRuns(s)).toEqual(['m1', 'm4', 'm3']);
      M.makeFirst(s, 'm3'); expect(M.chosenRuns(s)).toEqual(['m3', 'm1', 'm4']);
      M.removeRun(s, 'm1'); expect([M.chosenRuns(s), s.more]).toEqual([['m3', 'm4'], []]);
      M.removeRun(s, 'm4'); expect([M.chosenRuns(s), s.b]).toEqual([['m3'], '']);
    });
    it('the two menus: as before for two; of three, one that is chosen already comes first', () => {
      const two = st({ more: [] });
      M.chooseRun(two, 'a', 'm2'); expect([two.a, two.b, two.list]).toEqual(['m2', '', 'misses']);
      const s = st();
      M.chooseRun(s, 'a', 'm3'); expect(M.chosenRuns(s)).toEqual(['m3', 'm1', 'm2']);
      M.chooseRun(s, 'b', 'm2'); expect(M.chosenRuns(s)).toEqual(['m3', 'm2']);
      const none = st(); M.chooseRun(none, 'b', ''); expect(M.chosenRuns(none)).toEqual(['m1']);
    });
    it('a pair opened from the table leads back to it, also after one was matched again', () => {
      const s = st();
      M.openPair(s, 'm3'); expect([M.chosenRuns(s), s.back]).toEqual([['m1', 'm3'], { b: 'm2', more: ['m3'] }]);
      M.replaceRuns(s, (/** @type {string} */ id) => (id === 'm3' ? 'm3b' : id));
      M.closePair(s); expect([M.chosenRuns(s), s.back]).toEqual([['m1', 'm2', 'm3b'], null]);
    });
    it('what is remembered is used as far as the store has it', () => {
      const u = (/** @type {any} */ o) => { const s = st(o); M.usableRuns(s, ['m1', 'm2', 'm3', 'm4']); return [M.chosenRuns(s), s.back]; };
      expect(u({ b: 'gone', more: ['m3', 'm1', 'm3'] })).toEqual([['m1', 'm3'], null]);
      expect(u({ b: '', more: ['m3'] })).toEqual([['m1'], null]);                              // another page chose one run
      expect(u({ more: undefined, back: undefined })).toEqual([['m1', 'm2'], null]);
      expect(u({ b: 'm3', more: [], back: { b: 'm2', more: ['m3', 'gone'] } })).toEqual([['m1', 'm3'], { b: 'm2', more: ['m3'] }]);
    });
    it('the player hands over as many as fit, and a page that gives one or two leaves no third behind', () => {
      const tabs = /** @type {any} */ ({ cohorts: {} }), ctx = /** @type {any} */ ({ tabState: (/** @type {string} */ id) => tabs[id], navigate() {} });
      expect(F.ANALYSED).toBe(M.MAX_MODELS);
      Go.openCohorts(ctx, { a: 'm1', b: 'm2', more: ['m3', 'm4'], mode: 'query' });
      expect([M.chosenRuns(tabs.cohorts.metrics), tabs.cohorts.metrics.mode]).toEqual([['m1', 'm2', 'm3', 'm4'], 'query']);
      Go.openCohorts(ctx, { a: 'm1', b: 'm2', mode: 'weak' });
      expect([M.chosenRuns(tabs.cohorts.metrics), tabs.cohorts.metrics.back]).toEqual([['m1', 'm2'], null]);
    });
  });

  describe('three or more models: the numbers', () => {
    it('differences and intervals against A, false boxes per 100 frames, and no difference where none is defined', () => {
      const rows = M.manyRows(L.forKind(manyDoc(['m1', 'm2', 'm3']), '')), c = rows[2].cells;
      expect(rows.map((/** @type {any} */ r) => r.cells.recall.difference === null)).toEqual([true, false, false]);
      expect(c.recall.difference).toBeCloseTo(0.2); expect(c.recall.interval).toEqual([0.01, 0.19]);
      expect(c.fp.difference).toBeCloseTo(10); expect(c.fp.interval).toEqual([-2, 12]);          // half of the count: 200 frames
      expect(c.equal.value).toBeCloseTo(0.75); expect(rows[0].cells.equal.value).toBeCloseTo(0.6);
      expect([c.map.difference, c.map.interval, c.position.interval]).toEqual([null, null, null]); expect(c.position.difference).toBeCloseTo(-0.1);
    });
    it('one kind of labels, never a mix', () => {
      const a = manyDoc(['m1', 'm2', 'm3'], { kind: 'auto' }), b = manyDoc(['m1', 'm2', 'm3'], { kind: 'manual', models: { 0: { recall: 0.1 } } });
      const d = L.forKind({ ...a, answers: [...a.answers, ...b.answers], many: [...a.many, ...b.many], comparisons: [...a.comparisons, ...b.comparisons] }, 'manual');
      expect([d.many.models[0].recall, d.pairs.length, d.pairs[0].label_kind, d.comparison]).toEqual([0.1, 2, 'manual', undefined]);
    });
    it('a missing value is a dash with its reason; one that all share is said once', () => {
      const none = { precision: null, f1: null, fp: null, fp_per_100_frames: null };
      const doc = manyDoc(['m1', 'm2', 'm3'], { models: { 0: none, 1: { ...none, map: null }, 2: none }, messages: [{ text: 'precision not defined: a false box has no lidar_points' }], note: 'B has no more false boxes than A at its lowest stored score' });
      const el = R.resultCards({ doc: L.forKind(doc, ''), synthetic: [], kind: '', by: '', list: '', why: '', run: 'a', act: {}, names: NAMES })[0], text = el.textContent;
      expect(text.split('Correct: a false box has no lidar_points.').length).toBe(2);
      expect([...el.querySelectorAll('.mx-many-note')].map((x) => x.textContent)).toEqual(['still fewer false boxes', 'too few objects', 'still fewer false boxes']);
      expect(/null|NaN|undefined/.test(text)).toBe(false);
    });
    it('the ground, what A decides, what was lost (only where something was), and the sentence about the intervals', () => {
      const say = (/** @type {any} */ o, view = {}) => R.resultCards({ doc: L.forKind(manyDoc(['m1', 'm2', 'm3'], o), ''), synthetic: [], kind: '', by: '', list: '', why: '', run: 'a', act: {}, names: NAMES, ...view })[0].textContent;
      const t = say({ models: { 1: { left_out: { frames: 0, labels: 1, boxes: 1200 } } } });
      for (const want of ['1,234 objects in 240 frames of 12 recordings, covered by all 3 models', 'The score limits and the sensor set of A hold for all.', 'does not cover it: B 1 object, 1,200 boxes.', 'Each interval is 95 %, not corrected for the number of models or queries.']) expect(t).toContain(want);
      const few = say({ intervals: false }, { setChosen: true });
      expect(few).toContain('it needs 20 recordings, here are 12'); expect(few).toContain('The score limits of A hold for all.');
      expect([few.includes('Each interval'), few.includes('Not counted')]).toEqual([false, false]);
    });
    it('a refusal names every model concerned and offers each repair', () => {
      const names = ['A (x)', 'B (y)', 'C (z)'], range = { all_m: 40, by_class: {} };
      const r = L.refusal({ code: 'ranges_differ', message: '', details: { range, range_text: '40 m', ranges: ['100 m', '40 m', 'not known'], match: [{ index: 0, match_set_id: 'm1' }, { index: 2, match_set_id: 'm3' }] } }, '', names);
      expect(r.message).toContain('A (x): 100 m, B (y): 40 m, C (z): not known');
      expect(r.steps.map((/** @type {any} */ s) => [s.label, s.value.match_set_id, s.value.to_compare])).toEqual([['Match A (x) within 40 m', 'm1', true], ['Match C (z) within 40 m', 'm3', true]]);
      const old = L.refusal({ code: 'areas_differ', message: '', details: { match: [{ index: 1, match_set_id: 'm2' }, { index: 2, match_set_id: 'm3' }] } }, '', names);
      expect(old.message).toContain('B (y) and C (z) were matched before'); expect(old.message).toContain('these models cannot be compared'); expect(old.steps.length).toBe(2);
      const d = L.refusal({ code: 'distance_missing', message: 'm', details: { match: [{ index: 2, match_set_id: 'm3' }], distances: [2] } }, '', names);
      expect(d.steps.map((/** @type {any} */ s) => s.label)).toEqual(['Match C (z) again with 0.5, 1, 2 and 4 m', 'Use 2 m']);
    });
    it('the range beside the numbers, for three', () => {
      const known = (/** @type {number} */ m, to_compare = false) => ({ evaluation_range: { state: 'known', match_set: { all_m: m, by_class: {} }, noted: { all_m: 100, by_class: {} }, labels_outside: 0, boxes_outside: 0, to_compare } });
      const say = (/** @type {any[]} */ runs) => G.rangeItems(runs).map((/** @type {any} */ x) => x.text);
      expect(say([known(40), known(40), known(40)])).toEqual(['judged within 40 m']);
      expect(say([known(40), known(40), known(40, true)])).toEqual(['all judged within 40 m, to compare them']);
      expect(say([known(40), known(40), { evaluation_range: { state: 'unknown' } }])[2]).toBe('C: evaluation range unknown');
    });
  });

  describe('three or more models: the view', () => {
    /** @param {{run?: (body: any) => any, state?: any, sets?: () => any[]}} [o] */
    function view(o = {}) {
      /** @type {{path: string, body: any}[]} */ const calls = [];
      const real = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ url, /** @type {any} */ init) => {
        const path = new URL(String(url), 'http://x').pathname.replace('/api/x/sensor_state', '').replace(/^\//, ''), body = init && init.body ? JSON.parse(init.body) : null;
        calls.push({ path, body });
        /** @type {any} */ const fixed = { '': { enabled: true, settings: {}, store: { state: 'ok' } }, metrics: { match_sets: o.sets ? o.sets() : SETS, unmatched: [], module: true }, 'metrics/queries': { queries: [], problems: [] }, values: { values: [] }, columns: { columns: [] },
          'metrics/match': body ? { state: 'done', match_set_id: 'm3b' } : { state: 'idle' }, 'metrics/cancel': {}, 'metrics/sets': { sets: [], runs: [] } };
        const got = path === 'metrics/run' ? (o.run && o.run(body)) || (body.runs.length > 2 ? manyDoc(body.runs) : pairDoc(body.runs)) : path === 'metrics/why' ? { error: { message: 'no' } } : null;
        const d = got ? (got.error ? got : { answer: got, synthetic: [] }) : fixed[path], ok = !(got && got.error);
        return { ok, status: ok ? 200 : 409, statusText: '', json: async () => d, text: async () => JSON.stringify(d) };
      });
      const states = /** @type {Record<string, any>} */ ({ cohorts: { metrics: { mode: 'query', a: 'm1', b: 'm2', ...o.state } } });
      const ctx = { client: { base: '' }, store: S.createStore({}), bus: { emit() {}, on() { return () => {}; } }, tabState: (/** @type {string} */ id) => (states[id] = states[id] || {}), navigate() {} };
      const host = document.createElement('div');
      document.body.append(host);
      const v = V.createMetricsView(host, /** @type {any} */ (ctx));
      const named = (/** @type {string} */ t) => { const b = [...host.querySelectorAll('button, select')].find((x) => x.getAttribute('aria-label') === t || (x.textContent || '').trim() === t); if (!b) throw new Error(`no ${t}`); return /** @type {any} */ (b); };
      return { host, st: () => states.cohorts.metrics, calls, named, has: (/** @type {string} */ t) => (host.textContent || '').includes(t), runs: () => calls.filter((c) => c.path === 'metrics/run').map((c) => c.body),
        pick: (/** @type {string} */ label, /** @type {string} */ id) => { const s = named(label); s.value = id; s.dispatchEvent(new Event('change', { bubbles: true })); }, table: () => host.querySelector('.mx-many'),
        done() { v.unmount(); host.remove(); globalThis.fetch = real; } };
    }
    it('+ Model is there once two are chosen, and a third gives the table; taken out, everything is as before', async () => {
      const f = view({ state: { b: '', list: 'misses' } });
      try {
        await until(() => f.runs().length);
        expect(f.host.querySelector('.mx-add')).toBeNull();
        f.pick('compare with', 'm2');
        await until(() => f.has('B − A'));
        f.named('Add a model').focus();
        f.pick('Add a model', 'm3');
        await until(f.table);
        const asked = f.runs().pop();
        expect([asked.runs, asked.by, asked.list]).toEqual([['m1', 'm2', 'm3'], '', undefined]);
        expect([f.host.querySelectorAll('.mx-many tbody tr').length, !!f.host.querySelector('.mx-list'), document.activeElement === f.named('Add a model')]).toEqual([3, false, true]);
        f.pick('Add a model', 'm4');
        await until(() => f.host.querySelectorAll('.mx-many tbody tr').length === 4);
        expect(f.host.querySelector('.mx-add')).toBeNull();
        f.named('Remove D').click(); f.named('Remove B').click();
        await until(() => f.has('B − A'));
        expect([f.runs().pop().runs, f.table()]).toEqual([['m1', 'm3'], null]);
        expect(f.calls.filter((c) => c.path === 'metrics/why').every((c) => c.body.runs.length < 3)).toBe(true);
      } finally { f.done(); }
    });
    it('a row opens as the pair of today with the way back, and another one can be the first', async () => {
      const f = view({ state: { more: ['m3'] } });
      try {
        await until(f.table);
        f.named('Open against A: yaw').click();
        await until(() => f.has('B − A'));
        expect(f.runs().pop().runs).toEqual(['m1', 'm3']);
        expect(f.has('Counted on what these two cover; the table used all 3.')).toBe(true);
        f.named('Back to the table').click();
        await until(f.table);
        expect([f.runs().pop().runs, f.has('Counted on what these two')]).toEqual([['m1', 'm2', 'm3'], false]);
        await until(() => !f.named('Make first: yaw').disabled);
        f.named('Make first: yaw').click();
        await until(() => f.host.querySelector('.mx-many tbody th')?.textContent === 'A yaw');
        expect(f.runs().pop().runs).toEqual(['m3', 'm1', 'm2']);
      } finally { f.done(); }
    });
    it('a refusal for the third: it is matched again and its new match set takes its place', async () => {
      let sets = SETS;
      const f = view({ state: { more: ['m3'] }, sets: () => sets, run: (b) => (b.runs.includes('m3') ? { error: { code: 'areas_differ', message: 'x', details: { match: [{ index: 2, match_set_id: 'm3' }] } } } : manyDoc(b.runs.map((/** @type {string} */ x) => x.replace('b', '')))) });
      try {
        await until(() => f.has('C (yaw) was matched before'));
        sets = SETS.map((s) => (s.match_set_id === 'm3' ? { ...s, match_set_id: 'm3b' } : s));
        f.named('Match C (yaw) again').click();
        await until(f.table);
        expect([f.runs().pop().runs, f.st().more]).toEqual([['m1', 'm2', 'm3b'], ['m3b']]);
      } finally { f.done(); }
    });
    it('a complete SELECT runs without the other models and says nothing about them', async () => {
      const f = view({ state: { more: ['m3'], text: 'SELECT 1' }, run: () => ({ kind: 'table', runs: [], table: { columns: ['n'], rows: [[1]], n_rows: 1, truncated: false } }) });
      try { await until(() => f.has('1 row')); expect([f.host.querySelector('.mx-add'), [...f.host.querySelectorAll('[aria-label^=Remove]')].length]).toEqual([null, 0]); } finally { f.done(); }
    });
  });
}
