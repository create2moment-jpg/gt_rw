// @ts-check
/**
 * Sensor Player, review findings FE1 to FE8: the layer after a change of recording, late answers (controlled promises), the facts card, the
 * table of all recordings after a failed request, the note about boxes the workbench hides, the camera named in the verdict, buffering
 * after a seek, the height of the stage with the table open.
 */
import { describe, it, expect } from './runner.js';

const tick = (/** @type {number} */ n = 4) => (async () => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); })();

/** A promise that is settled by hand. */
function gate() {
  /** @type {(v?: any) => void} */ let open = () => {};
  /** @type {(e: any) => void} */ let fail = () => {};
  /** @type {Promise<any>} */ const p = new Promise((res, rej) => { open = res; fail = rej; });
  return { p, open, fail };
}

/** @param {any} body */
const answer = (body) => ({ ok: true, status: 200, statusText: 'OK', json: async () => body, text: async () => JSON.stringify(body) });

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/sensor_state_layer.js');
  const M = await import(base + 'js/tabs/ext/sensor_state_model.js');
  const C = await import(base + 'js/tabs/ext/sensor_state_card.js');
  const T = await import(base + 'js/tabs/ext/sensor_state_table.js');
  const S = await import(base + 'js/core/store.js');
  const PB = await import(base + 'js/tabs/ext/player_buffer.js');
  const ST = await import(base + 'js/tabs/ext/player_stage.js');

  // ------------------------------------------------------------------ the layer on a fake store
  const COLUMNS = [
    { name: 'frame_index', type: 'int', level: 'object', group: 'identity' }, { name: 'class', type: 'text', level: 'object', group: 'identity' },
    { name: 'x_m', type: 'real', level: 'object', group: 'position' }, { name: 'y_m', type: 'real', level: 'object', group: 'position' },
    { name: 'distance_m', type: 'real', level: 'object', group: 'position', unit: 'm' },
    { name: 'camera_visibility', type: 'text', level: 'object', group: 'visibility' }, { name: 'length_m', type: 'real', level: 'object', group: 'shape', unit: 'm' },
  ];
  /** Three labelled objects per recording; `length_m` is 2, 4, 6. */
  const TABLE = [['o1', 0, 'Car', 10, 0, 10, 'visible', 2], ['o2', 0, 'Car', 20, 0, 20, 'visible', 4], ['o3', 0, 'Truck', 30, 0, 30, 'visible', 6], ['o4', 1, 'Car', 10, 0, 10, 'visible', 3]];
  const NAMES = ['object_key', ...COLUMNS.map((c) => c.name)];

  /**
   * @param {{holds?: {re: RegExp, p: Promise<any>}[], requests?: string[], state?: any, recordings?: any[], sequences?: any[], toasts?: any[], open?: any, judging?: boolean}} [o] ``open``: a row of the metrics view
   * @returns {{ctx: any, env: any, layer: any, store: any, holds: {re: RegExp, p: Promise<any>}[], requests: string[], setBundle: (b: any) => void, restore: () => void}}
   */
  function fixture(o = {}) {
    const holds = o.holds || [], requests = o.requests || [];
    const real = globalThis.fetch;
    globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ url) => {
      requests.push(String(url));
      const u = new URL(String(url), 'http://x'), path = u.pathname.replace('/api/x/sensor_state', '').replace(/^\//, '');
      const hold = holds.find((x) => x.re.test(String(url)));
      if (hold) await hold.p;
      if (path === '') return answer({ enabled: true, store: { state: 'ok' }, original_run: null });
      if (path === 'columns') return answer({ columns: COLUMNS, groups: [{ params: { cameras: ['fc1'] } }] });
      if (path === 'recordings') return answer({ recordings: o.recordings || [] });
      if (path === 'link' && u.searchParams.get('seq') === 'NONE') return answer({ ok: false, recording_key: 'rec_NONE', reason: 'This recording is not in the store.' });
      if (path === 'link') return answer({ ok: true, recording_key: `rec_${u.searchParams.get('seq')}`, frames: [{ index: 0, frame_index: 0 }, { index: 1, frame_index: 1 }], ego: [], lane: null });
      if (path === 'bundle') {
        const want = (u.searchParams.get('cols') || '').split(',').filter(Boolean);
        const at = want.map((c) => NAMES.indexOf(c));
        return answer({ columns: ['object_key', ...want], rows: TABLE.map((r) => [r[0], ...at.map((i) => r[i])]) });
      }
      throw new Error(`unexpected request ${url}`);
    });
    const store = S.createStore({ run: 'r', seq: 'A', frame: 0 });
    const ctx = { client: { base: '' }, store, bus: { emit(/** @type {string} */ name, /** @type {any} */ e) { if (name === 'toast' && o.toasts) o.toasts.push(e); }, on() { return () => {}; } }, data: { manifest: async () => ({ sequences: o.sequences || [] }) } };
    /** @type {any} */ let bundle = null;
    const ts = { sensorState: o.state ? { open: true, mode: 'visibility', path: true, quiet: true, camera: 'auto', table: false, filters: { facets: {}, ...o.state }, tableState: {}, groups: {} } : undefined, sensorStateOpen: o.open || null, labelReview: o.judging ? { rule: 'jump' } : null };
    const env = { ctx, ts, bundle: () => bundle, clouds: () => new Map(), redraw() {}, repoint() {}, relayout() {} };
    const layer = L.createSensorState(env);
    return { ctx, env, layer, store, holds, requests, setBundle: (b) => { bundle = b; }, restore: () => { globalThis.fetch = real; layer.destroy(); } };
  }

  /** @param {string} seq @param {number} [index] */
  const bundleOf = (seq, index = 0) => ({
    run: 'r', seq, index, manifest: {}, model: { classes: [], profile: null },
    fi: { gtAna: new Map(), detAna: new Map(), gtById: new Map() },
    frame: { detections: [], cameras: [], gt: TABLE.filter((r) => r[1] === index).map((r, i) => ({ id: i + 1, center: [r[3], r[4], 0.7], size: [4, 2, 1.5], yaw: 0, source_track_id: null, cls: 0 })) },
  });

  describe('sensor state layer: columns the filters read (FE1)', () => {
    it('loadColumns adds the columns of the active filters, only those the store has', () => {
      const have = new Set(['frame_index', 'class', 'length_m', 'distance_m']);
      const f = { facets: {}, range: { column: 'length_m', min: '3', max: '' } };
      expect(M.loadColumns(['frame_index', 'class'], undefined, f, [], have).join()).toBe('frame_index,class,length_m');
      expect(M.loadColumns(['frame_index'], undefined, { facets: {}, range: { column: 'length_m', min: '', max: '' } }, [], have).join()).toBe('frame_index');
      expect(M.loadColumns(['frame_index'], undefined, { facets: {}, range: { column: 'gone_m', min: '1', max: '' } }, [], have).join()).toBe('frame_index');
    });
    it('a number filter on a fact that is not a core column still sees its values after another recording is opened', async () => {
      const f = fixture({ state: { range: { column: 'length_m', min: '3', max: '' } } });
      try {
        f.setBundle(bundleOf('A'));
        await tick();
        expect(f.layer.scene(bundleOf('A').frame.gt).boxes.length).toBe(2);       // length 4 and 6 pass, 2 does not
        f.setBundle(bundleOf('B'));
        f.layer.onFrame(bundleOf('B'));                                           // the next recording
        await tick();
        f.layer.onFrame(bundleOf('B'));
        expect(f.requests.filter((r) => /bundle/.test(r) && /length_m/.test(r)).length).toBe(2);   // asked for with both recordings
        expect(f.layer.scene(bundleOf('B').frame.gt).boxes.length).toBe(2);       // not "all unknown, none passes"
      } finally { f.restore(); }
    });
    it('a number filter on a column the store does not have is reset instead of hiding everything', async () => {
      const f = fixture({ state: { range: { column: 'gone_m', min: '3', max: '' } } });
      try {
        f.setBundle(bundleOf('B'));
        await tick();
        expect(f.layer.scene(bundleOf('B').frame.gt).boxes.length).toBe(3);
        expect(f.env.ts.sensorState.filters.range.column).toBe('distance_m');
      } finally { f.restore(); }
    });
  });

  describe('sensor state layer: the sequence on screen has no facts', () => {
    const SEQS = [{ id: 'NONE', split_sha: 'rec_NONE' }, { id: 'B', split_sha: 'rec_B' }];
    const goTo = (/** @type {any} */ f) => /** @type {HTMLButtonElement | undefined} */ ([...f.layer.bar.querySelectorAll('button')].find((b) => b.textContent === 'Go to a sequence with facts'));
    it('a button opens the first sequence that has some', async () => {
      const f = fixture({ recordings: [{ recording_key: 'rec_B', objects: 4 }], sequences: SEQS });
      try {
        f.setBundle(bundleOf('NONE'));
        await tick();
        expect(f.layer.bar.textContent).toContain('not in the store');
        goTo(f)?.click();
        await tick();
        expect(f.store.getState().seq).toBe('B');
      } finally { f.restore(); }
    });
    it('no button when the store has none; a toast when no run shows one', async () => {
      const f = fixture({ recordings: [{ recording_key: 'rec_B', objects: 0 }], sequences: SEQS });
      try { f.setBundle(bundleOf('NONE')); await tick(); expect(goTo(f)).toBe(undefined); } finally { f.restore(); }
      /** @type {any[]} */ const toasts = [];
      const g = fixture({ recordings: [{ recording_key: 'rec_C', objects: 4 }], sequences: SEQS, toasts });
      try { g.setBundle(bundleOf('NONE')); await tick(); goTo(g)?.click(); await tick(); expect(toasts.length).toBe(1); } finally { g.restore(); }
    });
  });

  describe('sensor state layer: one case after the other (label review)', () => {
    const SEQS = [{ id: 'A', split_sha: 'rec_A' }, { id: 'B', split_sha: 'rec_B' }, { id: 'NONE', split_sha: 'rec_NONE' }];
    const at = (/** @type {string} */ seq, index = 0) => ({ run: 'r', seq, index });
    const go = async (/** @type {any} */ f, /** @type {string} */ seq) => { f.setBundle(bundleOf(seq)); f.layer.onFrame(bundleOf(seq)); await tick(); };
    it('a recording read ahead is not asked for again, and only once used', async () => {
      const f = fixture({ sequences: SEQS });
      try {
        await go(f, 'A');
        expect([(await f.layer.locate({ recording_key: 'rec_B', frame_index: 1 })).at.index, f.layer.placed(at('A')), f.layer.placed(at('B'))].join()).toBe('1,yes,waiting');
        await f.layer.readAhead({ recording_key: 'rec_B', frame_index: 1 }); await tick();
        const n = f.requests.length;
        await go(f, 'B');
        expect([f.requests.length - n, f.layer.placed(at('B')), !!f.layer.boxOf('o2'), f.layer.boxOf('o4')].join()).toBe('0,yes,true,');
        await go(f, 'A'); await go(f, 'B');
        expect(f.requests.length - n).toBe(4);
      } finally { f.restore(); }
    });
    it('a case without a label: the boxes of the models in all three views, in each of its frames, until another case', async () => {
      const f = fixture({ sequences: SEQS, judging: true });
      const c = { recording_key: 'rec_A', seen_by: ['short', 'night_2026_11_09_wide_range_2'], boxes: [['short', 0, 9, 1, 0.8, 4, 2, 1.5, 90, 0.71], ['night_2026_11_09_wide_range_2', 0, 9.2, 1, 0.8, 4, 2, 1.5, 90, 0.6], ['short', 1, 8, 1, 0.8, 4, 2, 1.5, 90, 0.7], ['short', 1, null, 1, 0.8, 4, 2, 1.5, 90, 0.7]] };
      const tags = (/** @type {number} */ index = 0) => { const s = f.layer.scene(bundleOf('A', index).frame.gt); return [s.bev, s.boxes, s.cam].map((l) => l.filter((/** @type {any} */ b) => b.dash && !b.pick && b.tag).map((/** @type {any} */ b) => b.tag).join('+')).join('|'); };
      try {
        await go(f, 'A');
        expect(tags()).toBe('||');
        f.layer.showModelBoxes(c);
        const two = 'short 0.71+night_20…_wide_range_2 0.60';
        expect(tags()).toBe(`${two}|${two}|${two}`);
        f.setBundle(bundleOf('A', 1)); f.layer.onFrame(bundleOf('A', 1)); await tick();
        expect(tags(1)).toBe('short 0.70|short 0.70|short 0.70');
        await go(f, 'B');
        expect(tags()).toBe('||');                                   // the same frame number of another recording
        await go(f, 'A');
        f.layer.showModelBoxes(null);
        expect(tags()).toBe('||');
      } finally { f.restore(); }
    });
    it('the size is read with the facts only while judging, in the same request', async () => {
      for (const judging of [true, false]) {
        const f = fixture({ sequences: SEQS, judging });
        try {
          expect(f.layer.stored()).toBeNull();
          await go(f, 'A');
          const asked = f.requests.filter((r) => /bundle/.test(r));
          expect([asked.length, /length_m/.test(asked[0]), f.layer.stored().rows.length, f.layer.stored().rows[1].length_m].join()).toBe(judging ? '1,true,4,4' : '1,false,4,');
        } finally { f.restore(); }
      }
    });
    it('a read-ahead that failed is asked again when its turn comes', async () => {
      const g = gate(), f = fixture({ sequences: SEQS });
      try {
        await go(f, 'A');
        f.holds.push({ re: /bundle.*rec_B/, p: g.p });
        await f.layer.readAhead({ recording_key: 'rec_B', frame_index: 0 });
        g.fail(new Error('the disk was busy')); f.holds.length = 0; await tick();
        await go(f, 'B');
        expect(f.layer.placed(at('B'))).toBe('yes');
      } finally { f.restore(); }
    });
    it('no run with the recording, and a sequence without facts, say why', async () => {
      const f = fixture({ sequences: SEQS });
      try {
        await go(f, 'NONE');
        expect([f.layer.placed(at('NONE')), f.layer.missing()].join()).toBe('none,This recording is not in the store.');
        expect((await f.layer.locate({ recording_key: 'rec_X', frame_index: 0 })).why).toContain('No run here shows');
        expect((await f.layer.locate({ recording_key: 'rec_NONE', frame_index: 0 })).why).toBe('This recording is not in the store.');
      } finally { f.restore(); }
    });
  });

  describe('sensor state layer: opened from a list of the metrics view', () => {
    const SEQS = [{ id: 'A', split_sha: 'rec_A' }, { id: 'B', split_sha: 'rec_B' }];
    it('the object is selected in its own recording, not on the same frame number of the one before', async () => {
      const g = gate();
      /** @type {any[]} */ const toasts = [];
      const f = fixture({ sequences: SEQS, toasts, holds: [{ re: /link.*seq=A/, p: g.p }], open: { recording_key: 'rec_B', frame_index: 0, object_key: 'o2', prediction_key: null, what: 'misses' } });
      try {
        f.setBundle(bundleOf('A'));
        await tick(8);
        expect(f.store.getState().seq).toBe('B');
        g.open();                                                                 // A, still on screen, gets its facts only now
        await tick(8);
        expect(f.store.getState().selectedGt).toBe(null);
        f.setBundle(bundleOf('B'));
        f.layer.onFrame(bundleOf('B'));
        await tick(8);
        expect(f.store.getState().selectedGt).toBe(2);
        expect(toasts.length).toBe(0);
      } finally { f.restore(); }
    });
    it('the way back stays in sight, also for a missed object without a box; a player opened otherwise has none', async () => {
      const back = (/** @type {any} */ f) => f.layer.bar.textContent.includes('Back to the metrics') && f.layer.back() !== null;
      const f = fixture({ sequences: SEQS, open: { recording_key: 'rec_A', frame_index: 0, object_key: 'o1', prediction_key: null, what: 'misses' } });
      try { f.setBundle(bundleOf('A')); await tick(8); expect(back(f)).toBe(true); } finally { f.restore(); }
      const g = fixture({ sequences: SEQS, open: { recording_key: 'rec_A' } });
      try { g.setBundle(bundleOf('A')); await tick(8); expect(back(g)).toBe(false); expect(g.layer.back()).toBe(null); } finally { g.restore(); }
    });
  });

  describe('sensor state layer: a number column still loading (FE3)', () => {
    it('the legend range is the real one once the values are there, not 0 to 1 from the empty column', async () => {
      const late = gate();
      const f = fixture({ holds: [{ re: /bundle.*cols=length_m$/, p: late.p }] });
      try {
        f.setBundle(bundleOf('A'));
        await tick();
        const select = /** @type {HTMLSelectElement} */ (f.layer.bar.querySelector('select'));
        select.value = 'n:length_m';
        select.dispatchEvent(new Event('change'));
        await tick();
        f.layer.scene(bundleOf('A').frame.gt);                         // something redraws while the column is on its way
        f.layer.sync();
        expect(f.layer.bar.textContent).toContain('loading');
        late.open();
        await tick(8);
        const text = /** @type {string} */ (f.layer.bar.querySelector('.ss-legend')?.textContent);
        expect(text.includes('2.00') && text.includes('6.00')).toBe(true);
        expect(text.includes('0.000')).toBe(false);
      } finally { f.restore(); }
    });
  });

  describe('sensor state layer: boxes the workbench hides (FE6)', () => {
    it('a note says how many, and its button brings them back', async () => {
      const f = fixture();
      try {
        f.setBundle(bundleOf('A'));
        await tick();
        f.layer.refreshBar();
        expect(f.layer.bar.textContent.includes('hidden by the filters of the workbench')).toBe(false);
        f.store.setFilters({ showGt: false });
        f.layer.refreshBar();
        expect(f.layer.bar.textContent).toContain('3 boxes are hidden by the filters of the workbench');
        /** @type {HTMLButtonElement} */ (f.layer.bar.querySelector('.ss-hidden-note button')).click();
        expect(f.store.getState().filters.showGt).toBe(true);
        f.layer.refreshBar();
        expect(f.layer.bar.textContent.includes('hidden by the filters')).toBe(false);
      } finally { f.restore(); }
    });
  });

  describe('sensor state: the camera the verdict was judged for (FE7)', () => {
    it('the legend of the visibility names it', async () => {
      const f = fixture();
      try {
        f.setBundle(bundleOf('A'));
        await tick();
        expect(f.layer.bar.querySelector('.ss-legend')?.textContent).toContain('of fc1');
        expect(f.layer.judged().join()).toBe('fc1');
      } finally { f.restore(); }
    });
    it('the headline of the card names it', () => {
      const host = document.createElement('div');
      const card = new C.FactsCard(host, { ctx: {}, api: { object: () => new Promise(() => {}) }, st: { groups: {} }, theme: () => 'dark', selectKey() {}, seek() {},
        env: () => ({ facts: { byKey: new Map() }, link: { recording_key: 'r' }, counts: {}, judged: ['fc1'], recordings: new Map(), cur: null }) });
      card.render(1, { object_key: 'k1', class: 'Car', track_id: null, camera_visibility: 'outside_view', distance_m: 11.3 });
      expect(host.querySelector('.ss-verdict')?.textContent).toContain('of fc1');
      card.destroy();
    });
  });

  describe('the bar and the table header stay in place while frames step', () => {
    it('the colour select keeps its element and its focus, and the legend entries their elements, while only the counts change', async () => {
      const f = fixture();
      try {
        document.body.append(f.layer.bar);
        f.setBundle(bundleOf('A'));
        await tick();
        const sel = /** @type {HTMLSelectElement} */ (f.layer.bar.querySelector('select'));
        const keys = Array.from(f.layer.bar.querySelectorAll('.ss-key'));
        const boxes = Array.from(f.layer.bar.querySelectorAll('.ss-switch input'));
        sel.focus();
        expect(document.activeElement === sel).toBe(true);
        const before = f.layer.bar.querySelector('.ss-key b')?.textContent;
        for (const i of [1, 0, 1]) { f.setBundle(bundleOf('A', i)); f.layer.onFrame(bundleOf('A', i)); f.layer.sync(); }
        expect(f.layer.bar.querySelector('select') === sel).toBe(true);
        expect(document.activeElement === sel).toBe(true);
        expect(Array.from(f.layer.bar.querySelectorAll('.ss-key')).every((k, i) => k === keys[i])).toBe(true);
        expect(Array.from(f.layer.bar.querySelectorAll('.ss-switch input')).every((k, i) => k === boxes[i])).toBe(true);
        expect(before).toBe('3');
        expect(f.layer.bar.querySelector('.ss-key b')?.textContent).toBe('1');          // frame 1 has one object: the count follows
        // a click on an entry adds the "Clear filter" button: a new structure, made again once; after that the elements stay again
        /** @type {HTMLElement} */ (keys[0]).click();
        await tick();
        const again = Array.from(f.layer.bar.querySelectorAll('.ss-key'));
        expect(again[0].classList.contains('on')).toBe(true);
        for (const i of [0, 1]) { f.setBundle(bundleOf('A', i)); f.layer.onFrame(bundleOf('A', i)); f.layer.sync(); }
        expect(Array.from(f.layer.bar.querySelectorAll('.ss-key')).every((k, i) => k === again[i])).toBe(true);
        // another mode is another structure: the bar is made again
        sel.value = 'road'; sel.dispatchEvent(new Event('change'));
        await tick();
      } finally { f.layer.bar.remove(); f.restore(); }
    });
    it('the header filters of the table keep their elements and the focus, and a typed number', () => {
      const host = document.createElement('div');
      document.body.append(host);
      const st = { filters: { facets: {}, range: { column: 'distance_m', min: '', max: '' } }, tableState: { scope: 'recording' } };
      const rows = [{ object_key: 'a', frame_index: 0, class: 'Car', distance_m: 10 }, { object_key: 'b', frame_index: 0, class: 'Truck', distance_m: 20 }];
      const table = new T.ObjectTable(host, { ctx: { store: S.createStore() }, st, theme: () => 'dark', modes: () => M.modesFor(COLUMNS), selectKey() {}, seek() {}, open() {}, filtersChanged() {}, close() {}, api: {},
        env: () => ({ cols: { columns: COLUMNS }, link: { recording_key: 'r' }, facts: { rows, columns: new Set(COLUMNS.map((c) => c.name)) }, cur: null }) });
      table.render();
      const sel = /** @type {HTMLSelectElement} */ (host.querySelector('select.ss-facet'));
      const num = /** @type {HTMLInputElement} */ (host.querySelector('input.ss-num'));
      sel.focus();
      table.render();
      expect(host.querySelector('select.ss-facet') === sel).toBe(true);
      expect(document.activeElement === sel).toBe(true);
      num.focus();
      num.value = '12';
      table.render();
      expect(host.querySelector('input.ss-num') === num).toBe(true);
      expect(document.activeElement === num && num.value === '12').toBe(true);
      table.destroy();
      host.remove();
    });
  });

  // ------------------------------------------------------------------ the facts card
  describe('facts card: another object while the answer is on its way (FE4)', () => {
    it('the facts of the object before are replaced by "loading", and the answer of the new one fills them', async () => {
      const g1 = gate(), g2 = gate();
      const calls = /** @type {string[]} */ ([]);
      const gates = /** @type {Record<string, any>} */ ({ k1: g1, k2: g2 });
      const host = document.createElement('div');
      const detail = (/** @type {string} */ w) => ({ groups: [{ group: 'shape', level: 'object', facts: [{ name: 'width_m', value: w, unit: 'm', type: 'real' }] }] });
      const card = new C.FactsCard(host, { ctx: {}, st: { groups: {} }, theme: () => 'dark', selectKey() {}, seek() {},
        api: { object: (/** @type {string} */ _v, /** @type {string} */ k, /** @type {string} */ _r, /** @type {AbortSignal} */ signal) => { calls.push(k); return Promise.race([gates[k].p, new Promise((_, rej) => signal.addEventListener('abort', () => rej(new DOMException('a', 'AbortError'))))]); } },
        env: () => ({ facts: { byKey: new Map() }, link: { recording_key: 'r' }, counts: {}, judged: [], recordings: new Map(), cur: null }) });
      const row = (/** @type {string} */ k) => ({ object_key: k, class: 'Car', track_id: null, camera_visibility: 'visible' });
      card.render(1, row('k1'));
      g1.open(detail(1.82));
      await tick();
      expect(card.facts.textContent).toContain('1.82');
      card.render(2, row('k2'));
      expect(card.facts.textContent.includes('1.82')).toBe(false);          // not the width of the car before
      expect(card.facts.textContent).toContain('Loading');
      card.render(2, row('k2'));                                           // a redraw of the same object does not ask again
      expect(calls.join()).toBe('k1,k2');
      g2.open(detail(1.68));
      await tick();
      expect(card.facts.textContent).toContain('1.68');
      card.destroy();
    });
  });

  // ------------------------------------------------------------------ the table of all recordings
  describe('object table: all recordings after a failed request (FE5)', () => {
    it('the rows and the total of the old filter go, the error stays with a retry, a redraw does not ask again', async () => {
      const page = (/** @type {number} */ n) => ({ columns: ['frame_index', 'class', 'recording_key'], total: n, rows: [[0, 'Car', 'abcdefgh1']] });
      /** @type {(() => any)[]} */ const plan = [() => page(248), () => { throw new Error('rows failed'); }, () => page(7)];
      let asked = 0;
      const host = document.createElement('div');
      const st = { filters: { facets: {}, range: { column: 'distance_m', min: '', max: '' } }, tableState: { scope: 'all' } };
      const table = new T.ObjectTable(host, { ctx: { store: S.createStore() }, st, theme: () => 'dark', modes: () => [], selectKey() {}, seek() {}, open() {}, filtersChanged() {}, close() {},
        api: { rows: async () => { const f = plan[asked++]; return f(); } },
        env: () => ({ cols: { columns: COLUMNS.concat([{ name: 'recording_key', type: 'text' }]) }, link: { recording_key: 'r' }, facts: { rows: [], columns: new Set() }, cur: null }) });
      table.render();
      await tick();
      expect(host.querySelector('.ss-pages')?.textContent).toContain('248');
      st.filters.facets = { class: 'Truck' };
      table.render();                                                       // the request of the new filter fails
      await tick();
      expect(asked).toBe(2);
      expect(table.rows.length + table.total).toBe(0);
      expect(host.querySelector('.ss-pages')?.textContent.includes('248')).toBe(false);
      expect(host.querySelector('.ss-retry')?.textContent).toContain('rows failed');
      table.render();                                                       // a redraw (a selection) shows the error again and does not list old rows or ask again
      await tick();
      expect(asked).toBe(2);
      expect(host.querySelector('.ss-retry')).toBeTruthy();
      expect(host.querySelector('tbody')).toBeNull();
      /** @type {HTMLButtonElement} */ (host.querySelector('.ss-retry button')).click();
      await tick();
      expect(asked).toBe(3);
      expect(host.querySelector('.ss-pages')?.textContent).toContain('7');
      table.destroy();
    });
  });

  // ------------------------------------------------------------------ buffering
  describe('play buffer: a seek while buffering (FE2)', () => {
    /** @param {any} store */
    const manifest = () => ({ source: { kind: 'original' }, sequences: [{ id: 's', frames: Array.from({ length: 12 }, (_, i) => ({ index: i, t: i * 0.5 })) }] });
    it('stops loading frames of the old position and buffers again from the new one', async () => {
      const store = S.createStore({ playing: true, frame: 0, run: 'r', seq: 's' });
      const b = { run: 'r', seq: 's', index: 0, manifest: manifest() };
      /** @type {{i: number, g: ReturnType<typeof gate>}[]} */ const loads = [];
      const buf = PB.createPlayBuffer({ ctx: /** @type {any} */ ({ store }), bundle: () => b, host: document.createElement('div'), known: () => false,
        load: (_b, i) => { const g = gate(); loads.push({ i, g }); return g.p; } });
      const first = buf.start(b, 1);
      expect(!!first).toBe(true);
      expect(buf.start(b, 2)).toBeNull();                                   // one fill per play
      await tick();
      expect(loads.length).toBe(2);                                         // two workers
      store.set({ frame: 7 });                                              // the user drags the slider
      loads.forEach((l) => l.g.open());
      await first;
      expect(loads.length).toBe(2);                                         // no further frame of the old position was loaded
      const again = buf.start(b, 8);                                        // the play loop asks from the new frame
      expect(!!again).toBe(true);
      await tick();
      expect(loads.slice(2).map((l) => l.i).sort((a, c) => a - c).join()).toBe('8,9');
      store.set({ playing: false });
      loads.forEach((l) => l.g.open());
      await again;
      buf.destroy();
    });
  });

  // ------------------------------------------------------------------ the stage
  describe('player stage: the table open (FE8) and a far selection after a new mount', () => {
    /** @param {boolean} table @param {any[]} fits */
    function stageFixture(table, fits) {
      const store = S.createStore({ selectedGt: 3 });
      const el = (/** @type {string} */ c) => { const d = document.createElement('div'); d.className = c; return d; };
      const body = el('body'), main = el('main'), tab = el('tab'), views = main;
      body.style.cssText = 'position:fixed;left:0;top:0;width:900px;height:300px;overflow:hidden';
      body.append(main);
      document.body.append(body);
      const stage = ST.createStage({ ctx: /** @type {any} */ ({ store }), ts: {}, inspector: el('i'), below: [] });
      const ss = { active: () => true, stage: () => 'on', tableOpen: () => table, setupHost: el('s'), bar: el('b'), tableHost: el('t'), cardHost: el('c'), judged: () => [], camera: () => 'auto' };
      const bev = { width: 400, height: 800, fit: (/** @type {any} */ e) => fits.push(e), bounds: () => ({ xmin: -25, xmax: 75, ymin: -25, ymax: 25 }) };
      const gt = { center: [140, 6, 0.7] };
      body.append(stage.more);
      stage.wire(/** @type {any} */ ({ ss, bev, orbit: { cam: {} }, tab, body, main, views, bundle: () => ({ frame: { cameras: [] }, fi: { gtById: new Map([[3, gt]]) } }),
        bevExtent: () => ({ x: [-25, 75], y: [-25, 25] }), loadSide() {}, showBelow() {}, renderAll() {}, refreshViews() {}, primaryCam: () => null, syncFocus() {} }));
      return { stage, main, done: () => { stage.destroy(); body.remove(); } };
    }
    it('the views give way to the rows of the table, and keep their usual height without it', () => {
      const fits = /** @type {any[]} */ ([]);
      const open = stageFixture(true, fits);
      open.stage.apply();
      expect(open.main.style.height).toBe('260px');
      open.done();
      const shut = stageFixture(false, fits);
      shut.stage.apply();
      expect(shut.main.style.height).toBe('420px');
      shut.done();
    });
    it('a selected object far away zooms the bird\'s-eye view out when the stage is made again', async () => {
      const fits = /** @type {any[]} */ ([]);
      const raf = window.requestAnimationFrame;                            // a hidden headless tab may never run animation frames
      window.requestAnimationFrame = (cb) => setTimeout(() => cb(0), 0);
      try {
        const s = stageFixture(false, fits);
        s.stage.apply();
        await tick();
        expect(fits.length).toBe(2);                                       // the usual extent, then the one that holds the object at 140 m
        expect(fits[1].x[1] > 140).toBe(true);
        s.done();
      } finally { window.requestAnimationFrame = raf; }
    });
  });
}
