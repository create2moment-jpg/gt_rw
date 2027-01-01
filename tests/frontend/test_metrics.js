// @ts-check
/**
 * Metrics for a selection (js/tabs/ext/metrics_*.js; Query & Cohorts, data source "sensor state"): numbers and ranges, the answer at another
 * distance, one kind of labels, texts and next steps, the player's filters as SQL, and the view on a fake backend with answers in any order.
 */
import { describe, it, expect } from './runner.js';

const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} cond */
async function until(cond) {
  for (let i = 0; i < 300; i++) { if (cond()) return; await wait(10); }
  throw new Error(`did not happen: ${cond}`);
}

/** An answer as the module gives it. @param {any} [o] */
function answer(o = {}) {
  const { tp = 80, fn = 20, fp = 10, hu = 0, mu = 0, fu = 0, kind = null, run = 0 } = o;
  return { run, label_kind: kind, rule: 'strict', counts: { labels: tp + fn, tp, fn, fp, unknown_hits: hu, unknown_misses: mu, unknown_false: fu, recordings: 2 },
    recall: { value: tp / (tp + fn), low: tp / (tp + fn), high: tp / (tp + fn) }, precision: { value: 0.9, low: 0.9, high: 0.9 }, f1: { value: 0.85, low: 0.85, high: 0.85 },
    false_boxes: { value: fp, high: fp, per_100_frames: 50, frames: 20 }, edge: { found_box_outside: 0, box_inside_object_outside: 0, box_inside_object_unknown: 0 },
    unknown: { labels: hu + mu, false_boxes: fu }, interval: { recordings: 2, needed: 20, interval: null }, errors: { hits: 0 },
    why_missed: { missed: fn, score: fn, class: 0, position: 0, nothing: 0 }, ap: { available: false, reason: 'none' }, by: [{ group: 'Car', labels: tp + fn, tp, fn, fp, recall: 0.8, precision: 0.9, f1: 0.85 }] };
}
const relaxRow = (/** @type {number} */ d, /** @type {number} */ tp, /** @type {number} */ fp) => ({ distance_m: d, available: true, labels: 100, tp, fn: 100 - tp, fp, unknown_hits: 10, unknown_misses: 5, unknown_false: 3,
  precision: tp / (tp + fp), recall: tp / 100, f1: 0.5, position_error_m: d / 3, new_hits: 1, new_hits_other_lane: 0, new_hits_lane_unknown: 0, label_changed_box: 0 });
/** @param {any} [o] */
function metricsDoc(o = {}) {
  return { kind: 'metrics', runs: [{ run_name: 'A' }], selection: { parts: [{ text: o.text || 'x_m > 1' }] }, answers: o.answers || [answer(o)], scene: o.scene || [], messages: o.messages || [],
    operating_point: { score_limit: 0.3, score_given: false, score_by_class: {}, distance_m: o.distance || 2, any_class: false },
    relax: { tables: o.tables || [{ label_kind: null, rows: [relaxRow(0.5, 20, 70), relaxRow(1, 50, 40), relaxRow(2, 80, 10), relaxRow(4, 90, 0)] }], missing_distances: [], hint: '' } };
}

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/metrics_logic.js');
  const C = await import(base + 'js/tabs/ext/metrics_charts.js');
  const R = await import(base + 'js/tabs/ext/metrics_result.js');
  const V = await import(base + 'js/tabs/ext/metrics_view.js');
  const tab = await import(base + 'js/tabs/ext/cohorts.js');
  const S = await import(base + 'js/core/store.js');
  const layerModule = await import(base + 'js/tabs/ext/sensor_state_layer.js');

  describe('metrics: numbers', () => {
    it('the suggested import goes into the results folder that is open, with the store of its scene facts', () => {
      expect(L.importCommand({ store_folder: '/s', results_folder: '' })).toContain('add-run --store "/s" --reader');
      expect(L.importCommand({ store_folder: '/s', results_folder: '/s_results/m' })).toContain('add-run --store "/s_results/m" --base "/s" --reader');
    });
    it('the ranges are those of the design table (METRICS.md section 2: 1 found, 1 missed, 1 false, 1 unknown hit)', () => {
      const r = L.ratios({ tp: 1, fn: 1, fp: 1, unknown_hits: 1, unknown_misses: 0, unknown_false: 0 }, true);
      expect(r.recall.value).toBe(0.5);
      expect(L.rangeText(r.recall)).toBe('0.50 to 0.67');
      expect(L.rangeText(r.precision)).toBe('0.50 to 0.67');
      expect(L.rangeText(r.f1)).toBe('0.50 to 0.67');
    });
    it('found and right class are their own numbers, and a comparison shows both', () => {
      const d = (/** @type {number} */ found, /** @type {number} */ right) => ({ detection: { labels: 10, found: 10 * found, found_share: found, right_class_share: right, on_object_share: 0.9, wrong_class: 1, boxes_on_nothing: 1 }, errors: { hits: 1, position_m: { n: 1, median: 0.3, p90: 0.8 } } });
      expect(L.detectionOf(d(0.9, 0.5)).position).toBe(0.3);
      expect(L.detectionOf({ detection: null })).toBeNull();
      expect(L.detectionLines(d(0.9, 0.5), d(0.8, 0.5)).map((/** @type {any} */ x) => [x.label, x.better])).toEqual([['Object found', 'a'], ['Right class', 'equal']]);
      expect(L.detectionLines({}, d(0.8, 0.5))).toEqual([]);
      const view = { doc: metricsDoc({ answers: [{ ...answer(), ...d(0.9, 0.5) }] }), synthetic: [], kind: '', by: '', list: '', why: '', run: 'a', act: {} };
      const text = R.headline(view).map((/** @type {HTMLElement} */ x) => x.textContent).join(' ');
      for (const want of ['Object found0.90', 'Right class0.50', 'Position error0.30 m', 'Recall']) expect(text).toContain(want);
      expect(R.headline({ ...view, doc: metricsDoc() }).map((/** @type {HTMLElement} */ x) => x.textContent).join(' ').includes('Object found')).toBe(false);
    });
    it('nothing to count is no number, never 0, and precision is missing when boxes do not know the fact', () => {
      const r = L.ratios({ tp: 0, fn: 0, fp: 0, unknown_hits: 0, unknown_misses: 0, unknown_false: 0 }, true);
      expect(r.recall.value).toBeNull();
      expect(L.num(r.recall.value)).toBe('–');
      expect(L.ratios({ tp: 1, fn: 1, fp: null, unknown_hits: 0, unknown_misses: 0, unknown_false: null }, false).precision.value).toBeNull();
      expect(L.rangeText({ value: 0.5, low: 0.5, high: 0.5 })).toBe('');
    });
    it('a comparison of two runs is the one of the chosen kind of labels, never a mix', () => {
      const base = metricsDoc(), k = base.answers[0].label_kind;
      const doc = { ...base, answers: [base.answers[0], { ...base.answers[0], label_kind: 'other' }], comparisons: [{ label_kind: k, id: 1 }, { label_kind: 'other', id: 2 }] };
      expect(L.forKind(doc, k).comparison.id).toBe(1);
      expect(L.forKind(doc, 'other').comparison.id).toBe(2);
      expect(L.forKind(base, k).comparison === undefined).toBe(true);
    });
    it('another distance is answered from the table at once, marked as not complete, and not for two runs', () => {
      const d = L.atDistance(metricsDoc(), 4), a = d.answers[0];
      expect([d.partial, d.operating_point.distance_m, a.counts.tp, a.counts.fp, a.recall.value, a.false_boxes.per_100_frames]).toEqual([true, 4, 90, 0, 0.9, 0]);
      expect(a.recall.low).toBeCloseTo(90 / 105);
      expect(L.atDistance(metricsDoc(), 3)).toBeNull();
      expect(L.atDistance({ ...metricsDoc(), comparison: {} }, 4)).toBeNull();
    });
    it('one kind of labels is shown, never a mix; an unknown kind falls back to the one with the most objects', () => {
      const doc = metricsDoc({ answers: [answer({ kind: 'auto', tp: 1 }), answer({ kind: 'manual', tp: 70 }), answer({ kind: 'auto', run: 1, tp: 2 }), answer({ kind: 'manual', run: 1, tp: 71 })],
        tables: [{ label_kind: 'auto', rows: [1] }, { label_kind: 'manual', rows: [2] }] });
      const pick = (/** @type {string} */ k) => { const d = L.forKind(doc, k); return [d.answers.map((/** @type {any} */ a) => a.counts.tp), L.relaxRows(d)]; };
      expect(pick('auto')).toEqual([[1, 2], [1]]);
      expect(pick('manual')).toEqual([[70, 71], [2]]);
      expect(pick('')).toEqual([[70, 71], [2]]);
      expect(L.forKind({ kind: 'table' }, 'auto')).toEqual({ kind: 'table' });
    });
    it('each miss has one reason and the shares add up to 1', () => {
      const p = L.whyParts({ missed: 8, score: 2, class: 0, position: 5, nothing: 1 });
      expect(p.map((/** @type {any} */ x) => x.id)).toEqual(['score', 'position', 'nothing']);
      expect(p.reduce((/** @type {number} */ s, /** @type {any} */ x) => s + x.share, 0)).toBeCloseTo(1);
    });
    it('a difference that rounds to nothing is equal, and fewer false boxes are better', () => {
      const d = (/** @type {number} */ a, /** @type {number} */ b, /** @type {string} */ better) => ({ a, b, difference: b - a, better });
      const lines = L.compareLines({ interval: { interval: { recall: [-0.1, 0.02] } }, difference: { precision: d(0.5, 0.501, 'b'), recall: d(0.8, 0.7, 'a'), f1: d(0.6, 0.6, 'equal'), fp: d(9, 4, 'b') } });
      expect(lines.map((/** @type {any} */ l) => l.better)).toEqual(['equal', 'a', 'equal', 'b']);
      expect(lines[1].interval).toEqual([-0.1, 0.02]);
      expect([L.signed(0.001), L.signed(-0.1), L.signed(3, 0), L.signed(null)]).toEqual(['0', '−0.10', '+3', '–']);
    });
    it('scales end at round numbers and names of lines do not overlap', () => {
      expect([C.niceTop(0), C.niceTop(7), C.niceTop(128), C.niceTop(0.23)]).toEqual([1, 10, 200, 0.30000000000000004]);
      const y = C.spread([{ y: 100 }, { y: 99 }, { y: 98 }], 13, 104).map((/** @type {any} */ e) => e.y);
      expect(y).toEqual([104, 91, 78]);
    });
  });

  describe('metrics: query, messages, next steps', () => {
    it('knows a SELECT from a condition, adds with AND, finds queries, names files', () => {
      expect([L.isSelect('-- x\n WITH a AS (SELECT 1) SELECT 1'), L.isSelect("selected = 'a'"), L.isSelect('')]).toEqual([true, false, false]);
      expect(L.andText('a = 1 OR b = 2', 'c')).toBe('(a = 1 OR b = 2)\nAND c');
      expect(L.andText('', 'c')).toBe('c');
      expect(L.findQueries([{ title: 'Night', purpose: '', name: 'night', text: 't' }, { title: 'Rain', purpose: 'at night', name: 'r', text: 't' }], 'night rain').length).toBe(1);
      expect([L.fileName('Cars in my lane!'), L.fileName('2 m Größe'), L.fileName('..//')]).toEqual(['cars_in_my_lane', 'q_2_m_gro_e', '']);
    });
    it('the filters of the player become a condition, with texts quoted', () => {
      const types = /** @type {Record<string, string>} */ ({ distance_m: 'real', in_ego_path: 'bool', class: 'text', lane_rel: 'int' });
      const sql = L.filtersToSql([{ column: 'class', op: 'eq', value: "a'b" }, { column: 'distance_m', op: 'le', value: '40' }, { column: 'in_ego_path', op: 'eq', value: 'true' }, { column: 'lane_rel', op: 'in', value: '1,-1' },
        { column: 'camera_visibility', op: 'unknown' }, { column: 'distance_m', op: 'ge', value: '1; DROP' }], (/** @type {string} */ c) => types[c]);
      expect(sql.split('\nAND ')).toEqual(["class = 'a''b'", 'distance_m <= 40', 'in_ego_path = true', 'lane_rel IN (1, -1)', 'camera_visibility IS NULL', "distance_m >= '1; DROP'"]);
    });
    it('every refusal has a next step', () => {
      const labels = (/** @type {any} */ e, /** @type {string} */ t) => L.refusal(e, t).steps.map((/** @type {any} */ s) => s.label);
      expect(labels({ message: 'm', code: 'distance_missing', details: { match_set_id: 'x', distances: [2, 4] } }, '')).toEqual(['Match again with 0.5, 1, 2 and 4 m', 'Use 2 m', 'Use 4 m']);
      expect(L.refusal({ message: 'm', code: 'bad_request', details: { lowest_score: 0.05 } }, '').steps[0]).toEqual({ label: 'Use 0.05', do: 'score', value: 0.05 });
      const u = L.refusal({ message: "'clas': unknown column 'clas'; closest: class, track_class", code: 'bad_request' }, "clas = 'a' AND subclas = 1");
      expect(u.steps[0]).toEqual({ label: 'Use class', do: 'text', value: "class = 'a' AND subclas = 1" });
      expect(u.message).toBe('There is no fact called "clas".');
      expect(L.refusal({ message: "'x' uses 'roundabout_in_s', a fact per second of the scene; this store", code: 'bad_request' }, '').steps[0].value).toBe('on_roundabout');
      for (const code of ['timeout', 'busy', 'module_missing', 'internal_error', 'bad_request', null]) expect(L.refusal({ message: 'm', code }, '').steps.length > 0).toBe(true);
      expect(L.refusal({ message: "'score' is a fact of the boxes only; to set a score limit use --score", code: 'bad_request' }, '').message).toContain('use the score limit');
    });
    it('an empty answer says which scene the data does not have and what to leave out', () => {
      const e = L.emptyReason({ selection: { parts: [{ text: 'on_highway' }, { text: 'lane_rel = 0' }, { text: "label_kind = 'auto'" }] }, scene: [{ part: 'on_highway', recordings: 2, recordings_true: 0, recordings_unknown: 1 }] });
      expect(e.title).toBe('No recording here fits "on_highway"');
      expect(e.text).toContain('for 1 the store does not know');
      expect(e.without).toEqual([{ part: 'on_highway', text: 'lane_rel = 0' }]);
      expect(L.emptyReason({ selection: { parts: [{ text: 'a' }, { text: 'b' }] }, scene: [] }).without.length).toBe(2);
    });
    it('sorts with unknown values last, in both directions', () => {
      const v = (/** @type {number} */ dir) => L.sortList([{ s: null }, { s: 2 }, { s: 1 }], 's', dir).map((/** @type {any} */ x) => x.s);
      expect([v(1), v(-1)]).toEqual([[1, 2, null], [2, 1, null]]);
    });
  });

  describe('metrics: cards', () => {
    const act = /** @type {any} */ (new Proxy({}, { get: () => () => {} }));
    const text = (/** @type {any} */ doc, /** @type {any} */ o = {}) => R.resultCards({ doc, synthetic: [], kind: '', by: 'class', list: '', why: '', run: 'a', act, ...o }).map((/** @type {any} */ c) => c.textContent).join('\n');
    it('synthetic boxes are named on screen', () => {
      expect(text(metricsDoc(), { synthetic: ['X'] })).toContain('synthetic boxes');
      expect(text(metricsDoc()).includes('synthetic')).toBe(false);
    });
    it('a fact only labels have: recall alone, with the reason, no zeros and no edge', () => {
      const a = { ...answer({ fp: null }), precision: { value: null, low: null, high: null }, f1: { value: null, low: null, high: null }, false_boxes: { value: null }, edge: { found_box_outside: null } };
      const t = text(metricsDoc({ answers: [a], messages: [{ text: 'precision not defined: a false box has no lidar_points' }] }));
      expect(t).toContain('a false box has no lidar_points');
      expect(t.includes('null') || t.includes('At the edge')).toBe(false);
    });
    it('a selection without anything gets words and a way out, not empty numbers', () => {
      const none = { ...answer({ tp: 0, fn: 0, fp: 0 }) };
      const t = text(metricsDoc({ answers: [none], text: 'on_highway' }));
      expect(t).toContain('Nothing is selected');
      expect(t.includes('Precision')).toBe(false);
    });
    it('a row of a SELECT leads to its recording and time', () => {
      /** @type {any[]} */ const opened = [];
      const card = R.selectCard({ columns: ['recording_key', 'lost_ns', 'n'], rows: [['r1', 123, 4]], n_rows: 1, truncated: false }, (/** @type {any} */ r) => opened.push(r));
      card.querySelector('tbody tr').click();
      expect(opened).toEqual([{ recording_key: 'r1', time_ns: 123 }]);
      const plainCard = R.selectCard({ columns: ['n'], rows: [[null]], n_rows: 1, truncated: false }, () => {});
      expect(plainCard.querySelector('tr.go')).toBeNull();
      expect(plainCard.textContent).toContain('unknown');
    });
  });

  // ------------------------------------------------------------------ the view on a fake backend
  const STORE = { enabled: true, settings: { store_folder: 'S' }, store: { state: 'ok' } };
  const SETS = [{ match_set_id: 'm1', run_id: 'r1', run_name: 'one', distances: [0.5, 1, 2, 4], score_limit: 0.3, lowest_score: 0.05, any_class: true }, { match_set_id: 'm2', run_id: 'r2', run_name: 'two', distances: [2], score_limit: 0.3, lowest_score: 0.05 }];

  /** @param {{status?: any, overview?: any, run?: (body: any) => Promise<any> | any, why?: (body: any) => Promise<any> | any, state?: any, make?: (host: HTMLElement, ctx: any) => any}} [o] */
  function view(o = {}) {
    /** @type {{path: string, body: any}[]} */ const calls = [];
    const real = globalThis.fetch;
    globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ url, /** @type {any} */ init) => {
      const u = new URL(String(url), 'http://x'), path = u.pathname.replace('/api/x/sensor_state', '').replace(/^\//, ''), body = init && init.body ? JSON.parse(init.body) : null;
      calls.push({ path, body });
      const give = (/** @type {any} */ d, status = 200) => ({ ok: status < 300, status, statusText: '', json: async () => d, text: async () => JSON.stringify(d) });
      if (path === '') return o.status === 404 ? give({ error: { message: 'no such extension' } }, 404) : give(o.status || STORE);
      if (path === 'metrics') return give(o.overview || { match_sets: SETS, unmatched: [], module: true });
      if (path === 'metrics/queries') return give({ queries: [{ name: 'night', title: 'Night', purpose: 'dark', text: 'is_night', kind: 'condition', by: '', read: '', own: false }], problems: [] });
      if (path === 'values') return give({ values: [{ value: 'auto', count: 2 }, { value: 'manual', count: 1 }] });
      if (path === 'columns') return give({ columns: [] });
      if (path === 'metrics/match') return give({ state: 'idle' });
      if (path === 'metrics/cancel') return give({ cancelled: true });
      if (path === 'metrics/why') {
        const got = await (o.why ? o.why(body) : { error: { message: 'no why here' }, status: 400 });
        return got.error ? give(got, got.status || 400) : give({ answer: got, synthetic: [], cached: false });
      }
      if (path === 'metrics/run') {
        const got = await (o.run ? o.run(body) : metricsDoc({ text: body.text, distance: body.distance }));
        if (init.signal && init.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        return got.error ? give(got, got.status || 400) : give({ answer: got, synthetic: [], cached: false });
      }
      throw new Error(`unexpected request ${url}`);
    });
    const states = /** @type {Record<string, any>} */ ({ cohorts: { metrics: { mode: 'query', ...o.state } } });
    /** @type {string[]} */ const went = [];
    const ctx = { client: { base: '' }, store: S.createStore({}), bus: { emit() {}, on() { return () => {}; } }, tabState: (/** @type {string} */ id) => (states[id] = states[id] || {}), navigate: (/** @type {string} */ t) => went.push(t) };
    const host = document.createElement('div');
    document.body.append(host);
    const v = (o.make || V.createMetricsView)(host, ctx);
    const press = (/** @type {string} */ t) => { const b = [...host.querySelectorAll('button')].find((x) => (x.textContent || '').trim() === t); if (!b) throw new Error(`no button ${t}`); b.click(); };
    const type = (/** @type {string} */ t) => { const s = /** @type {HTMLTextAreaElement} */ (host.querySelector('.mx-sql')); s.value = t; s.dispatchEvent(new Event('input')); };
    return { host, calls, went, states, press, type, runs: () => calls.filter((c) => c.path === 'metrics/run').map((c) => c.body), big: () => [...host.querySelectorAll('.mx-big')].map((x) => x.textContent),
      done() { v.unmount(); host.remove(); globalThis.fetch = real; } };
  }

  describe('metrics: the view', () => {
    it('asks for everything at the start and then for what is typed; no path is ever sent', async () => {
      const f = view();
      try {
        await until(() => f.big().length);
        expect(f.runs()[0].text).toBe('');
        f.type('x_m > 5');
        expect(f.host.textContent).toContain('changed, not run yet');
        f.press('Run');
        await until(() => f.runs().length === 2);
        expect([f.runs()[1].text, f.runs()[1].runs]).toEqual(['x_m > 5', ['m1']]);
        expect(JSON.stringify(f.runs()).includes('store')).toBe(false);
      } finally { f.done(); }
      expect(document.documentElement.hasAttribute('data-metrics-view')).toBe(false);
    });
    it('an answer that comes late never replaces the newer one', async () => {
      /** @type {Record<string, (v: any) => void>} */ const open = {};
      const f = view({ run: (b) => (b.text ? new Promise((r) => { open[b.text] = r; }) : metricsDoc()) });
      try {
        await until(() => f.big().length);
        f.type('first'); f.press('Run');
        await until(() => open.first);
        f.type('second'); f.press('Run');
        await until(() => open.second);
        open.second(metricsDoc({ text: 'second', tp: 50, fn: 50 }));
        await until(() => f.big()[1] === '0.50');
        open.first(metricsDoc({ text: 'first', tp: 10, fn: 90 }));
        await wait(30);
        expect(f.big()[1]).toBe('0.50');
        expect(f.host.querySelector('.mx-old')).toBeNull();
      } finally { f.done(); }
    });
    it('a new distance shows its numbers before the calculation answers; numbers of another query are pale', async () => {
      /** @type {any} */ let hold = null;
      const f = view({ run: (b) => (hold ? new Promise(() => {}) : metricsDoc({ text: b.text, distance: b.distance })) });
      try {
        await until(() => f.big().length);
        hold = true;
        f.press('4 m');
        expect([f.big()[1], f.big()[3]]).toEqual(['0.90', '0']);
        expect(f.host.textContent).toContain('being calculated');
        expect(f.host.querySelector('.mx-old')).toBeNull();
        f.type('y'); f.press('Run');
        expect(!!f.host.querySelector('.mx-old')).toBe(true);
        f.press('Stop');
        await until(() => f.calls.some((c) => c.path === 'metrics/cancel'));
        expect(f.host.querySelector('.mx-prog.on')).toBeNull();
      } finally { f.done(); }
    });
    it('another kind of labels needs no request, two runs do and send the kind', async () => {
      const f = view({ run: (b) => (b.runs.length === 2 ? { ...metricsDoc({ answers: [answer({ tp: 60, fn: 40 }), answer({ run: 1 })] }), runs: [{ run_name: 'one' }, { run_name: 'two' }],
        comparison: { common: { frames: 1, labels: 1 }, rows: [{ difference: { precision: null, recall: { a: 0.6, b: 0.8, difference: 0.2, better: 'b' }, f1: null, fp: null } }] } }
        : metricsDoc({ answers: [answer({ kind: 'auto' }), answer({ kind: 'manual', tp: 30, fn: 70 })] })) });
      try {
        await until(() => f.big().length);
        f.press('manual');
        expect([f.big()[1], f.runs().length]).toEqual(['0.30', 1]);
        const b = /** @type {HTMLSelectElement} */ (f.host.querySelectorAll('select')[1]);
        b.value = 'm2';
        b.dispatchEvent(new Event('change'));
        await until(() => (f.host.textContent || '').includes('+0.20'));
        expect([f.runs()[1].runs, f.runs()[1].label_kind]).toEqual([['m1', 'm2'], 'manual']);
      } finally { f.done(); }
    });
    it('a refusal shows its steps, and a step runs the repaired query', async () => {
      const f = view({ run: (b) => (b.text === 'clas' ? { error: { message: "'clas': unknown column 'clas'; closest: class", code: 'bad_request' } } : metricsDoc()) });
      try {
        await until(() => f.big().length);
        f.type('clas'); f.press('Run');
        await until(() => (f.host.textContent || '').includes('There is no fact called'));
        f.press('Use class');
        await until(() => f.runs().some((r) => r.text === 'class'));
      } finally { f.done(); }
    });
    it('the missed ones are listed on a click and a row goes to the player with its keys', async () => {
      const f = view({ run: (b) => (b.list ? { ...metricsDoc(), list: { kind: b.list, total: 300, truncated: true, rows: Array.from({ length: 30 }, (_, i) => ({ recording_key: 'rec', frame_index: i, object_key: `o${i}`, prediction_key: i ? null : 'p0', class: 'Car', distance_m: 30 - i, score: i ? null : 0.2, why: i ? 'nothing' : 'score' })) } } : metricsDoc()) });
      try {
        await until(() => f.big().length);
        /** @type {HTMLElement} */ (f.host.querySelector('.mx-keys button i')).parentElement?.click();
        await until(() => f.host.querySelector('.mx-list tr.go'));
        expect(f.runs()[1].list).toBe('misses');
        expect(f.host.querySelectorAll('.mx-list tbody tr').length).toBe(1);                  // only the reason that was clicked
        f.press('Show all');
        expect(f.host.querySelectorAll('.mx-list tbody tr').length).toBe(L.PAGE);
        expect(f.host.textContent).toContain('the first 30 of 300');
        f.press('Next');
        expect(f.host.querySelectorAll('.mx-list tbody tr').length).toBe(5);
        /** @type {HTMLElement} */ ([...f.host.querySelectorAll('.mx-list tbody tr')].pop()).click();
        expect(f.went).toEqual(['player']);
        const a = f.states.player.sensorStateOpen;
        expect([a.recording_key, a.frame_index, a.object_key, a.prediction_key, a.run_id, a.what]).toEqual(['rec', 0, 'o0', 'p0', 'r1', 'misses']);
      } finally { f.done(); }
    });
    it('the finer split replaces the coarse bar, a cause lists its objects from why, and a refusal of why leaves the coarse bar', async () => {
      const causes = [
        { id: 'score_low', title: 'Score too low', area: 'model', coarse: 'score', n: 12, share: 0.6, ratio: 1, share_all_same_class: 0.6, next: 'Maybe lower the limit.' },
        { id: 'hidden_from_camera', title: 'Hidden from the camera', area: 'sensor', coarse: 'nothing', n: 8, share: 0.4, ratio: 1, share_all_same_class: 0.4, next: 'Maybe the camera cannot see it.' }];
      const whyDoc = (/** @type {any} */ body) => ({ kind: 'why', answers: [{ run: 0, misses: { total: 20, unknown: 0, causes }, false: null }], catalogue: causes, coarse: { score: 'score too low', nothing: 'nothing near' }, compare: null,
        list: body.list ? { id: body.list, kind: 'misses', total: 8, truncated: false, rows: [{ recording_key: 'rec', frame_index: 4, object_key: 'o1', prediction_key: null, class: 'Car', distance_m: 30, score: null, why: 'hidden_from_camera', detail: 'the camera sees nothing' }] } : null, messages: [] });
      const f = view({ why: whyDoc });
      try {
        await until(() => f.host.querySelector('.mx-fine'));
        expect(f.calls.filter((c) => c.path === 'metrics/why').length).toBe(1);
        expect(f.host.querySelectorAll('.mx-fine .cause').length).toBe(2);
        /** @type {HTMLElement} */ (f.host.querySelectorAll('.mx-fine .cause')[1]).click();
        await until(() => f.host.querySelector('.mx-list tr.go'));
        const asked = f.calls.filter((c) => c.path === 'metrics/why').pop();
        expect([asked && asked.body.list, f.runs().filter((r) => r.list).length]).toEqual(['hidden_from_camera', 0]);
        expect(f.host.querySelector('.mx-list')?.textContent).toContain('Hidden from the camera');
        expect(f.host.querySelector('.mx-list')?.textContent).toContain('the camera sees nothing');
      } finally { f.done(); }
      const g = view();                                                  // why is refused: the coarse bar and the old list stay
      try {
        await until(() => g.big().length);
        await until(() => g.calls.some((c) => c.path === 'metrics/why'));
        await wait(30);
        expect(g.host.querySelector('.mx-fine')).toBeNull();
        expect(!!g.host.querySelector('.mx-why')).toBe(true);
      } finally { g.done(); }
    });
    it('a run that is not matched yet is named beside the others, with the way to match it', async () => {
      const f = view({ overview: { match_sets: SETS, unmatched: [{ run_id: 'r9', run_name: 'nine' }], module: true } });
      try {
        await until(() => f.big().length);
        expect(f.host.textContent).toContain('nine is not matched yet.');
        f.press('Match it');
        await until(() => f.calls.some((c) => c.path === 'metrics/match' && c.body && c.body.run_id === 'r9'));
      } finally { f.done(); }
    });
    it('leaving while a calculation runs cancels it', async () => {
      const f = view({ run: () => new Promise(() => {}) });
      await until(() => f.runs().length);
      f.done();
      expect(f.calls.some((c) => c.path === 'metrics/cancel')).toBe(true);
    });
    it('without a run, without a match, without the module and switched off: what is missing and what to do', async () => {
      for (const [o, words] of /** @type {[any, string][]} */ ([[{ overview: { match_sets: [], unmatched: [], module: true } }, 'add-run --store'], [{ overview: { match_sets: [], unmatched: [{ run_id: 'r', run_name: 'one' }], module: true } }, 'Match one'],
        [{ overview: { match_sets: SETS, unmatched: [], module: false, module_message: 'Put the folder' } }, 'Put the folder'], [{ status: { enabled: false, settings: {} } }, 'switched off']])) {
        const f = view(o);
        try { await until(() => (f.host.textContent || '').includes(words)); expect(f.runs().length).toBe(0); } finally { f.done(); }
      }
    });
  });

  describe('query & cohorts: the data source', () => {
    /** @param {any} o */
    const page = (o) => view({ ...o, make: (host, ctx) => { ctx.client = { base: '', mode: 'api', _send: async () => [] }; return tab.mount(host, ctx); } });
    it('without the sensor state plug-in there is no switch, and a remembered choice falls back to the evidence store', async () => {
      const before = localStorage.getItem('gtwb.cohorts.source');
      localStorage.setItem('gtwb.cohorts.source', 'sensor_state');
      const f = page({ status: 404 });
      try {
        await until(() => f.host.querySelector('.coh'));
        expect(/** @type {HTMLElement} */ (f.host.querySelector('.coh-source')).hidden).toBe(true);
        expect(f.host.textContent).toContain('Dataset version');
      } finally { f.done(); if (before === null) localStorage.removeItem('gtwb.cohorts.source'); else localStorage.setItem('gtwb.cohorts.source', before); }
    });
    it('nothing chosen yet and a matched model in the store: the sensor state opens, and that is not remembered as a choice', async () => {
      const before = localStorage.getItem('gtwb.cohorts.source');
      localStorage.removeItem('gtwb.cohorts.source');
      const f = page({});
      try {
        await until(() => f.big().length);
        expect(localStorage.getItem('gtwb.cohorts.source')).toBeNull();
      } finally { f.done(); if (before === null) localStorage.removeItem('gtwb.cohorts.source'); else localStorage.setItem('gtwb.cohorts.source', before); }
    });
    it('the evidence store without a dataset says what it is made from', async () => {
      const before = localStorage.getItem('gtwb.cohorts.source');
      localStorage.setItem('gtwb.cohorts.source', 'evidence');
      const f = view({ status: 404, make: (/** @type {HTMLElement} */ host, /** @type {any} */ ctx) => { ctx.client = { base: '', mode: 'api', _send: async () => ({ datasets: [] }) }; return tab.mount(host, ctx); } });
      try {
        await until(() => (f.host.textContent || '').includes('No evidence dataset yet'));
        expect(f.host.textContent).toContain('It is made from captures.');
      } finally { f.done(); if (before === null) localStorage.removeItem('gtwb.cohorts.source'); else localStorage.setItem('gtwb.cohorts.source', before); }
    });
    it('the choice is remembered and the other view is taken down', async () => {
      const before = localStorage.getItem('gtwb.cohorts.source');
      localStorage.setItem('gtwb.cohorts.source', 'evidence');
      const f = page({});
      try {
        await until(() => !(/** @type {HTMLElement} */ (f.host.querySelector('.coh-source')).hidden));
        expect(f.host.textContent).toContain('Dataset version');
        f.press('Sensor state');
        await until(() => f.big().length);
        expect([localStorage.getItem('gtwb.cohorts.source'), (f.host.textContent || '').includes('Dataset version')]).toEqual(['sensor_state', false]);
      } finally { f.done(); if (before === null) localStorage.removeItem('gtwb.cohorts.source'); else localStorage.setItem('gtwb.cohorts.source', before); }
    });
  });

  describe('sensor player: to and from the metrics', () => {
    it('a false box is drawn dashed with its score in every view, and the filters go back as a condition', async () => {
      const real = globalThis.fetch;
      const COLS = [{ name: 'frame_index', type: 'int' }, { name: 'class', type: 'text' }, { name: 'distance_m', type: 'real' }, { name: 'camera_visibility', type: 'text' }].map((c) => ({ ...c, level: 'object', group: 'object' }));
      /** @type {string[]} */ const asked = [];
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ url) => {
        const u = new URL(String(url), 'http://x'), path = u.pathname.replace('/api/x/sensor_state', '').replace(/^\//, '');
        asked.push(path);
        /** @type {any} */ const d = { '': { enabled: true, store: { state: 'ok' }, original_run: 'r' }, columns: { columns: COLS, groups: [] }, recordings: { recordings: [] },
          link: { ok: true, recording_key: 'rec', frames: [{ index: 0, frame_index: 7 }], ego: [], lane: null }, bundle: { columns: ['object_key', 'frame_index', 'class', 'distance_m', 'camera_visibility'], rows: [['o1', 7, 'Car', 10, 'visible']] },
          'metrics/box': { x_m: 12, y_m: 1, z_m: 0.5, length_m: 4, width_m: 2, height_m: 1.5, yaw_deg: 90, score: 0.62, class: 'Car' } }[path];
        return { ok: true, status: 200, json: async () => d, text: async () => JSON.stringify(d) };
      });
      const states = /** @type {Record<string, any>} */ ({ player: { sensorStateOpen: { recording_key: 'rec', frame_index: 7, object_key: null, prediction_key: 'p', run_id: 'r1', run_name: 'one', what: 'false' } } });
      const store = S.createStore({ run: 'r', seq: 'A', frame: 0 });
      /** @type {string[]} */ const went = [];
      const bundle = { run: 'r', seq: 'A', index: 0, manifest: {}, model: { classes: [], profile: null }, fi: { gtAna: new Map(), detAna: new Map(), gtById: new Map() }, frame: { detections: [], cameras: [], gt: [{ id: 1, center: [10, 0, 0.7], size: [4, 2, 1.5], yaw: 0 }] } };
      const ctx = { client: { base: '' }, store, bus: { emit() {}, on() { return () => {}; } }, data: { manifest: async () => ({ sequences: [{ id: 'A', split_sha: 'rec' }] }) }, tabState: (/** @type {string} */ id) => (states[id] = states[id] || {}), navigate: (/** @type {string} */ t) => went.push(t) };
      const layer = layerModule.createSensorState({ ctx, ts: states.player, bundle: () => bundle, clouds: () => new Map(), redraw() {}, repoint() {}, relayout() {} });
      try {
        await until(() => layer.active() && asked.includes('metrics/box') && layer.scene(bundle.frame.gt).boxes.length === 2);
        const s = layer.scene(bundle.frame.gt);
        for (const list of [s.bev.filter((/** @type {any} */ x) => x.kind === 'box'), s.boxes, s.cam]) {
          const box = list.find((/** @type {any} */ x) => x.tag === 'false box 0.62');
          expect([!!box, box.dash, box.center[0]]).toEqual([true, [6, 4], 12]);
          expect(box.yaw).toBeCloseTo(Math.PI / 2);
        }
        expect(states.player.sensorStateOpen).toBeNull();
        states.player.sensorState.filters = { facets: { class: 'Car' }, range: { column: 'distance_m', min: '', max: '40' } };
        const b = [...layer.bar.querySelectorAll('button')].find((/** @type {any} */ x) => x.textContent === 'Metrics for this selection');
        b.click();
        expect([states.cohorts.source, states.cohorts.metrics.text, went[0]]).toEqual(['sensor_state', "class = 'Car'\nAND distance_m <= 40", 'cohorts']);
      } finally { layer.destroy(); globalThis.fetch = real; }
    });
  });
}
