// @ts-check
/** Compare nights: which can be ticked, the copy of each and what is opened then (compare_nights.js), and the table of all models (compare_group.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/compare_nights_logic.js');
  const D = await import(base + 'js/tabs/ext/compare_nights.js');
  const G = await import(base + 'js/tabs/ext/compare_group.js');

  const run = (/** @type {string} */ name, /** @type {number} */ started) => ({ name, command: 'overnight', status: 'ok', started, facts: { mode: 'night', store: '/r', folder: `/r/${name}`, folder_base: '/r/scene_facts', data: '/d', split: 'TEST', run: 'night', config: `cfg_${name}` } });
  const info = (/** @type {string} */ name, /** @type {any} */ compare = { facts: 'f1', why: '' }) => ({ folder: `/r/${name}`, recordings: 340, evaluated: 324, left_out: 0, frames: 1, boxes: 1, models: ['night'], can_delete: true, why: '', compare });
  const infos = () => ({ n1: info('n1'), n2: info('n2'), n3: info('n3'), n4: info('n4', { facts: 'f2', why: '' }), n5: info('n5', { facts: '', why: 'it is running' }) });
  const rowsOfRuns = [1, 2, 3, 4, 5].map((i) => run(`n${i}`, 1000 * i));

  const answer = (/** @type {number} */ f1a, /** @type {number} */ f1b, objects = 100) => {
    const one = (/** @type {number} */ r, /** @type {number} */ f1) => ({ run: r, label_kind: 'auto', counts: { labels: objects + 5, recordings: 3, tp: 1, fn: 1, fp: 1 }, unknown: { labels: 0 }, recall: { value: 0.11 }, precision: { value: 0.11 }, f1: { value: f1 },
      false_boxes: { value: 99 }, ap: { available: true, map: 0.11 }, detection: { found_share: 0.9, right_class_share: 0.95, on_object_share: 0.9 }, errors: { position_m: { n: 1, median: 0.4, p90: 1 } } });
    const d = (/** @type {number} */ a, /** @type {number} */ b) => ({ a, b, difference: b - a, better: b > a ? 'b' : b < a ? 'a' : 'equal' });
    return { answers: [one(0, f1a), one(1, f1b)], comparisons: [{ label_kind: 'auto', common: { labels: objects, frames: 9 }, ap: { available: true, map: d(0.5, 0.6) }, errors_on_common_hits: { position_error_m: d(0.5, 0.25) },
      rows: [{ difference: { precision: d(0.8, 0.9), recall: d(0.7, 0.75), f1: d(f1a, f1b), fp: d(40, 1200) } }] }] };
  };

  describe('compare_nights.logic', () => {
    it('the newest first; what cannot be ticked says why', () => {
      const rows = L.nightRows([...rowsOfRuns].reverse().map((r) => ({ name: r.name, started: r.started, config: r.facts.config, rehearsal: false, run: r, use: { store: r.facts.folder } })), infos());
      expect(rows.map((/** @type {any} */ r) => r.name).join()).toBe('n5,n4,n3,n2,n1');
      expect(`${rows[4].title}|${rows[4].facts}`).toBe('cfg_n1|324 of 340 recordings · n1');
      const ticked = [rows[4]];
      expect(rows.map((/** @type {any} */ r) => L.blocked(r, ticked)).join('|')).toBe('it is running||||');
      expect(rows.map((/** @type {any} */ r) => !!L.rematchLine(r, ticked)).join()).toBe('false,true,false,false,false');
      expect(`${L.judgeOf([{ ...rows[0], group: '' }, rows[3]]).name}|${L.judgeOf([{ ...rows[0], group: '' }])}`).toBe('n2|null');
      expect(L.nightOfFolder(rows, infos(), '\\r\\n2\\').join()).toBe('n2');
    });
    it('an older backend: nothing can be ticked, with the way out', () => {
      const rows = L.nightRows([{ name: 'n1', started: 1, config: 'c', rehearsal: false, run: {}, use: { store: '/r/n1' } }], { n1: { ...info('n1'), compare: undefined } });
      expect(L.blocked(rows[0], [])).toContain('restart the workbench');
    });
    it('the newest match set of each run; a run without one is left out', () => {
      const sets = [{ run_id: 'b', match_set_id: 'new_b' }, { run_id: 'b', match_set_id: 'old_b' }, { run_id: 'a', match_set_id: 'set_a' }];
      expect(L.setsOf(sets, ['a', 'not_matched', 'b']).join()).toBe('set_a,new_b');
    });
    it('chosen together: by run, and after a reload everything in the folder of the comparison', () => {
      const models = ['a', 'b', 'c'].map((x) => ({ id: `set_${x}`, run_id: x }));
      const ids = (/** @type {any} */ runs, /** @type {string} */ folder) => L.chosenModels(models, runs, folder).map((/** @type {any} */ m) => m.id).join();
      expect([ids(['c', 'a', 'gone'], '/r/n1'), ids(undefined, '/r/_compare/f1'), ids(undefined, 'C:\\r\\_compare\\f1'), ids(undefined, '/r/n1')].join('|')).toBe('set_a,set_c|set_a,set_b,set_c|set_a,set_b,set_c|');
    });
    it('for the recording on screen: who has it and is not listed yet, who is drawn now, and why one cannot be added', () => {
      const nights = rowsOfRuns.map((r) => ({ name: r.name, started: r.started, config: r.facts.config, rehearsal: false, run: r, use: { store: r.facts.folder } }));
      const got = { nights: /** @type {any} */ (infos()), added: { 'added:1': { folder: '/usb/lab', title: 'lab model', started: 9, evaluated: 12, compare: { facts: 'f1', why: '' } } } };
      for (const [n, i] of Object.entries({ ...got.nights, ...got.added })) Object.assign(/** @type {any} */ (i), { has: n !== 'n3', runs: [`run_${n}`] });
      const rows = L.allRows(nights, got), o = L.otherRows(rows, { ...got.nights, ...got.added }, { listed: ['run_n1', 'run_n2'], shown: ['run_n1'] });
      expect(o.open.join()).toBe('n1');
      expect(o.rows.map((/** @type {any} */ r) => `${r.name}:${r.why}`).join('|')).toBe('n5:it is running|n4:|added:1:');
      expect(o.rows[2].facts).toBe('added by hand · 12 recordings · lab');
      const same = L.otherRows(rows, { ...got.nights, ...got.added }, { listed: ['run_n1'], shown: ['run_n1'], together: ['n1', 'n2'] });
      expect(same.rows.find((/** @type {any} */ r) => r.name === 'n2').why).toContain('same checkpoint');
    });
    it('one label kind for all rows, not the largest of each pair', () => {
      const doc = (/** @type {Record<string, number>} */ n) => ({ answers: [0, 1].flatMap((run) => Object.entries(n).map(([k, labels]) => ({ run, label_kind: k, counts: { labels } }))) });
      const pairs = [doc({ auto: 500, manual: 60 }), doc({ auto: 10, manual: 70 }), doc({ manual: 50 })];
      expect([L.commonKind(pairs, ''), L.commonKind(pairs.slice(0, 2), ''), L.commonKind(pairs, 'auto'), L.commonKind([doc({ auto: 5 }), doc({ manual: 5 })], ''), L.commonKind([], '')].join('|')).toBe('manual|auto|auto||');
    });
    it('the same model twice is listed once, and that is said', () => {
      expect(L.hiddenLine([{ run_id: 'a' }, { run_id: 'b' }], ['a', 'b', 'c'])).toContain('1 of the 3 chosen results is not listed');
      expect(L.hiddenLine([{ run_id: 'a' }], ['a']) + L.hiddenLine([], null)).toBe('');
    });
    it('a row takes the numbers of the pair, not those of each model alone', () => {
      const r = L.groupRow(answer(0.7, 0.8), 'auto');
      expect([r.values.f1, r.values.recall, r.values.fp, r.values.ap, r.values.position, r.reference.f1, r.change.toFixed(2), r.better, r.objects].join()).toBe('0.8,0.75,1200,0.6,0.25,0.7,0.10,b,100');
      expect(L.groupRow({ answers: [] }, '')).toBeNull();
      expect(`${L.unevenPairs([r, L.groupRow(answer(0.7, 0.8, 90), 'auto')])}|${L.unevenPairs([r, null, r])}`).toBe('true|false');
    });
  });

  const world = (/** @type {any} */ o = {}) => {
    /** @type {string[]} */ const log = [];
    const states = /** @type {any} */ ({});
    const ctx = /** @type {any} */ ({ client: { base: '', invalidate() {} }, data: { clearCaches() {} }, bus: { emit() {} }, tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}), navigate: (/** @type {string} */ t) => log.push(`go ${t}`) });
    const api = { runs: async () => ({ runs: rowsOfRuns }), nights: async () => ({ nights: infos() }), nightTrashList: async () => ({ items: [] }),
      nightCompare: async (/** @type {string} */ n) => { log.push(`copy ${n}`); if (o.fail === n) throw new Error('the disk is full'); return { store: '/r/_compare/f1', base: '/r/scene_facts', run_ids: [o.same ? 'run_x' : `run_${n}`] }; } };
    const store = { status: async () => ({ settings: { enabled: true, store_folder: '/r/scene_facts', results_folder: '/r/n1', dataset_folder: '/d', split: 'test' } }),
      saveSettings: async (/** @type {any} */ v) => { log.push(`set ${v['sensor_state.results_folder']}`); return {}; },
      get: async () => ({ match_sets: (o.sets || ['n3', 'n2', 'n1']).map((/** @type {string} */ n) => ({ run_id: `run_${n}`, match_set_id: `set_${n}` })) }) };
    return { ctx, api, store, log, states };
  };
  const box = (/** @type {HTMLElement} */ el, /** @type {string} */ name) => /** @type {HTMLInputElement} */ (el.querySelector(`input[value="${name}"]`));
  const main = (/** @type {HTMLElement} */ el) => /** @type {HTMLButtonElement} */ (el.querySelector('.btn-primary'));
  const until = async (/** @type {() => any} */ f) => { for (let i = 0; i < 100 && !f(); i++) await new Promise((r) => setTimeout(r, 5)); };

  describe('compare_nights.dialog', () => {
    it('the open night is ticked; three are copied one after the other and the Scorecard opens with all', async () => {
      const w = world(), d = D.openCompareNights(w.ctx, { api: w.api, store: w.store });
      await d.ready;
      expect([box(d.el, 'n1').checked, main(d.el).disabled, box(d.el, 'n5').disabled, box(d.el, 'n4').disabled].join()).toBe('true,true,true,false');
      box(d.el, 'n2').click(); box(d.el, 'n3').click();
      expect(main(d.el).textContent).toBe('Compare 3 nights');
      main(d.el).click();
      await until(() => w.log.includes('go scorecard'));
      expect(w.log.join('|')).toBe('copy n3|copy n2|copy n1|set /r/_compare/f1|go scorecard');
      expect(`${w.states.scorecard.a}|${w.states.scorecard.b}|${w.states.scorecard.group.join()}|${document.contains(d.el)}`).toBe('set_n3|set_n2|run_n3,run_n2,run_n1|false');
    });
    it('a run with other scene facts is matched with the labels of the others before it is shown', async () => {
      const w = world({ sets: ['n4', 'n1'] });
      let left = 2;
      const store = { ...w.store, post: async (/** @type {string} */ p, /** @type {any} */ b) => { w.log.push(`${p} ${b.run_id}`); return { state: 'running', seconds: 1 }; },
        get: async (/** @type {string} */ p) => (p === 'metrics/match' ? { state: --left ? 'running' : 'done' } : w.store.get()) };
      const d = D.openCompareNights(w.ctx, { api: w.api, store, models: { catalogue: async () => (/** @type {any} */ ({ recordings: [], models: [{ run_id: 'run_n4', name: 'old', waiting: 9 }, { run_id: 'run_n1', name: 'new', waiting: 0 }, { run_id: 'x', name: 'x', waiting: 3 }] })) } });
      await d.ready;
      box(d.el, 'n4').click();
      main(d.el).click();
      for (let i = 0; i < 60 && !w.log.includes('go scorecard'); i++) await new Promise((r) => setTimeout(r, 50));
      expect(w.log.join('|')).toBe('copy n4|copy n1|set /r/_compare/f1|metrics/match run_n4|go scorecard');
    });
    it('what is on screen is never dropped: a model of no night gets a row; one that cannot be ticked stops the start', async () => {
      const play = (/** @type {any} */ w) => ({ api: w.api, store: w.store, models: { catalogue: async () => (/** @type {any} */ ({ recordings: [], models: ['open:z', 'n1'].map((n) => ({ id: `set_${n}`, run_id: `run_${n}`, name: n, state: 'ready' })) })) },
        play: async (/** @type {any} */ _c, /** @type {string} */ m, /** @type {any} */ p) => { w.log.push(`play ${[m, ...p.beside].join()}`); return true; } });
      const w = world(), api = { ...w.api, nights: async () => ({ nights: infos(), added: {}, open: { folder: '/r/old', facts: 'f9' } }) };
      D.addRunsToPlayer(w.ctx, 'rec_a', { ...play(w), api, screen: [{ run_id: 'z', name: 'base model' }], ticked: ['open:z', 'n1'], start: 'n1' });
      await until(() => w.log.some((x) => x.startsWith('play')));
      expect(w.log.join('|')).toBe('copy open:z|copy n1|set /r/_compare/f1|play set_open:z,set_n1');
      const v = world(), d = D.addRunsToPlayer(v.ctx, 'rec_a', { ...play(v), ticked: ['n5', 'n1'], start: 'n1' });
      await d.ready;
      expect(`${v.log.length}|${document.contains(d.el)}|${/it is running/.test(d.el.textContent || '')}`).toBe('0|true|true');
      d.el.close();
    });
    it('a copy that fails says why, and nothing that was open changes', async () => {
      const w = world({ fail: 'n1' }), d = D.openCompareNights(w.ctx, { ticked: ['n1', 'n2'], api: w.api, store: w.store });
      await d.ready;
      main(d.el).click();
      await until(() => /disk is full/.test(d.el.textContent || ''));
      expect(`${/Not compared: the disk is full/.test(d.el.textContent || '')}|${w.log.join()}|${main(d.el).disabled}`).toBe('true|copy n2,copy n1|false');
      d.el.close();
    });
    it('a night that is not matched with the labels yet stays chosen', async () => {
      const w = world({ sets: ['n1'] }), d = D.openCompareNights(w.ctx, { ticked: ['n1', 'n2'], api: w.api, store: w.store });
      await d.ready;
      main(d.el).click();
      await until(() => w.log.includes('go scorecard'));
      expect(`${w.states.scorecard.a}|${w.states.scorecard.b}|${w.states.scorecard.group.join()}`).toBe('set_n1|null|run_n2,run_n1');
    });
    it('from the player: the ticked runs are drawn together there; the same model run twice is drawn once; one that is not matched goes to the Scorecard', async () => {
      const go = async (/** @type {[string, string][]} */ ...listed) => {
        const w = world(), d = D.addRunsToPlayer(w.ctx, 'rec_a', { frame: 7, api: w.api, store: w.store, models: { catalogue: async () => (/** @type {any} */ ({ models: listed.map(([n, state]) => ({ id: `set_${n}`, run_id: `run_${n}`, name: n, state })), recordings: [] })) },
          play: async (/** @type {any} */ _c, /** @type {string} */ m, /** @type {any} */ p) => { w.log.push(`play ${[m, ...p.beside].join()} on ${p.recording} at ${p.frame}`); return true; } });
        await d.ready;
        box(d.el, 'n2').click();
        main(d.el).click();
        await until(() => /^(play|go)/.test(w.log[w.log.length - 1] || ''));
        return w.log[w.log.length - 1];
      };
      expect(await go(['n2', 'ready'], ['n1', 'ready'], ['n9', 'ready'])).toBe('play set_n2,set_n1 on rec_a at 7');
      expect(await go(['n2', 'ready'])).toBe('play set_n2 on rec_a at 7');
      expect(await go(['n2', 'not_matched'], ['n1', 'ready'])).toBe('play set_n1 on rec_a at 7');
      expect(await go(['n2', 'not_matched'], ['n1', 'not_matched'])).toBe('go scorecard');
    });
    it('a folder from another computer is added by its path, ticked and shown; one click in the player goes on by itself', async () => {
      const w = world(), lab = { folder: '/usb/lab', title: 'lab model', started: 5000, evaluated: 12, compare: { facts: 'f1', why: '' } };
      /** @type {any} */ let added = {};
      const api = { ...w.api, nights: async () => ({ nights: infos(), added }), nightAdd: async (/** @type {string} */ f) => { if (f !== '/usb/lab') throw new Error('no such folder'); added = { 'added:1': lab }; return { added: ['added:1'] }; },
        nightForget: async () => { added = {}; return {}; } };
      const d = D.openCompareNights(w.ctx, { api, store: w.store });
      await d.ready;
      const path = /** @type {HTMLInputElement} */ (d.el.querySelector('.cn-add-row input')), enter = (/** @type {string} */ v) => { path.value = v; path.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' })); };
      enter('/nowhere');
      await until(() => /Not added: no such folder/.test(d.el.textContent || ''));
      enter('/usb/lab');
      await until(() => box(d.el, 'added:1'));
      expect(`${box(d.el, 'added:1').checked}|${main(d.el).textContent}`).toBe('true|Compare 2 nights');
      /** @type {HTMLElement} */ (d.el.querySelector('.cn-row > button')).click();
      await until(() => !box(d.el, 'added:1'));
      expect(main(d.el).disabled).toBe(true);
      d.el.close();
      added = { 'added:1': lab };
      const one = D.openCompareNights(w.ctx, { player: true, ticked: ['added:1'], start: 'added:1', api, store: w.store });
      await one.ready;
      await until(() => w.log.includes('go scorecard'));
      expect(w.log.join('|')).toBe('copy added:1|set /r/_compare/f1|go scorecard');
    });
    it('the same results twice are no comparison, and nothing that was open changes', async () => {
      const w = world({ same: true }), d = D.openCompareNights(w.ctx, { ticked: ['n1', 'n2'], api: w.api, store: w.store });
      await d.ready;
      main(d.el).click();
      await until(() => /same results/.test(d.el.textContent || ''));
      expect(w.log.join('|')).toBe('copy n2|copy n1');
      d.el.close();
    });
  });

  describe('compare_nights.table', () => {
    const models = [{ id: 'x', name: 'X' }, { id: 'r', name: 'R' }, { id: 'y', name: 'Y' }];
    it('each model against the reference; one that fails keeps its row; a row opens its pair', async () => {
      /** @type {string[]} */ const asked = [], picked = [];
      let busy = true;
      const api = { post: async (/** @type {string} */ path, /** @type {any} */ b) => {
        if (path !== 'metrics/run') return {};
        if (busy) { busy = false; throw Object.assign(new Error('busy'), { code: 'busy' }); }
        asked.push(b.runs.join('-'));
        if (b.runs[1] === 'y') throw Object.assign(new Error('other range'), { code: 'ranges_differ', details: {} });
        return { answer: answer(0.7, 0.8) };
      } };
      const t = G.createGroupTable({ base: '', models, reference: 'r', selected: 'x', kind: 'auto', waiting: false, choose: (/** @type {string} */ id) => picked.push(id), api: /** @type {any} */ (api) });
      await t.ready;
      const rows = [...t.el.querySelectorAll('tbody tr')].map((r) => [...r.children].map((c) => c.textContent).join(','));
      expect(asked.join('|')).toBe('r-x|r-y');
      expect(rows[0]).toBe('R (reference),0.90,0.95,0.70,0.80,0.70,40,0.50,0.50 m,–');
      expect(rows[1]).toBe('X,0.90,0.95,0.75,0.90,0.80,1,200,0.60,0.25 m,+0.10');
      expect(rows[2]).toContain('Must be matched again first');
      /** @type {HTMLElement} */ (t.el.querySelectorAll('tbody tr')[2]).click();
      expect(picked.join()).toBe('y');
      t.unmount();
    });
    it('while a command runs nothing is calculated unasked', () => {
      const t = G.createGroupTable({ base: '', models, reference: 'r', selected: 'x', kind: '', waiting: true, choose() {}, api: /** @type {any} */ ({ post: async () => { throw new Error('asked'); } }) });
      expect(t.el.querySelector('button')?.textContent).toBe('Calculate now');
    });
  });
}
