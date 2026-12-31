// @ts-check
/** The page Performance: the report of a run, an older Tune, two runs side by side, missing sections, the function chart, no report at all. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/ext/performance.js'), L = await import(base + 'js/tabs/ext/performance_logic.js');
  const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (/** @type {() => any} */ ok) => { for (let i = 0; i < 100 && !ok(); i++) await wait(10); expect(!!ok()).toBe(true); };
  const fn = (/** @type {string} */ name, /** @type {number} */ self, /** @type {any[]} */ children = [], /** @type {any} */ more = {}) => ({ name, own: true, self_ms: self, total_ms: self + children.reduce((a, c) => a + c.total_ms, 0), children, ...more });
  const doc = (/** @type {any} */ o = {}) => ({ schema: 'gtwb.performance/1', kind: 'tune', made: '2026-12-31 14:00', version: 'v1', settings: { batch: 8, workers: 5, lean: true, config: 'c', threads: 10 },
    answer: { limit: 'main', sentence: 'The main process is the limit.', sure: true, doubts: [] }, next: [{ text: 'Batch 24 was faster', set: { NIGHT_BATCH: '24' } }, { text: 'A change in code', set: null }],
    speed: { frames_s: 15, batch_ms: 500, frame_ms: 62.5, gpu_pct: 27, gpu_busy_ms: 135 },
    batch: { size: 8, counted: 200, data_from: 'disk', ms: { wait: 10, copy: 10, model: 130, main: 350 }, stages: [{ name: 'Saver', kind: 'main', ms: 350, share: 0.7 }, { name: 'model', kind: 'model', ms: 130, share: 0.26 }, { name: 'copy', kind: 'copy', ms: 10, share: 0.02 }, { name: 'data', kind: 'wait', ms: 10, share: 0.02 }] },
    capacity: [{ who: 'loaders', frames_s: 16, at_least: true }, { who: 'main', frames_s: 16.3, at_least: false }, { who: 'gpu', frames_s: 59.3, at_least: false }],
    functions: { looks: 5000, seconds: 100, late_share: 0.02, top: [{ name: 'model project/a/saver.py:Saver.decode', stage: 'Saver', ms: 250, share: 0.5, call: 'Tensor.item', call_ms: 200 }],
      tree: [fn('Saver', 0, [fn('model project/a/saver.py:Saver.decode', 50, [fn('Tensor.item', 200, [], { own: false })]), fn('a.py:other', 100)], { kind: 'main' }), fn('model', 130, [], { kind: 'model' })] },
    series: { batches: [[0, 500, 10, 140], [0.5, 510, 10, 140], [1, 490, null, 140]], load: [[2, 27, 1, 3, 35], [4, 30, 1, 3, 30], [6, 25, 1, 3, 33]] }, ...o });
  const TUNE = { rows: [{ trial: { id: 'now', label: 'as now', batch: 8, workers: 5 }, rate: 15, note: '', gpu_mb: 2000, startup_s: 105, load: { gpu_pct: 27 } }, { trial: { id: 'batch_24', label: 'batch 24', batch: 24, workers: 5 }, rate: null, note: 'no memory' }], verdict: { base: 15, limit: 0.05, noise: 0.01, disk: 0 }, threads: 10 };

  /** @param {any[]} runs @param {Record<string, any>} files @param {any} [state] */
  function page(runs, files, state = {}) {
    const root = document.createElement('div'), states = /** @type {any} */ ({ performance: state }), went = /** @type {string[]} */ ([]), limits = /** @type {number[]} */ ([]);
    document.body.append(root);
    const api = { call: async (/** @type {string} */ _m, /** @type {string} */ path, /** @type {any} */ _b, /** @type {any} */ o) => {
      if (path === 'speeds' && files.speeds) return files.speeds;
      if (path === 'runs') { limits.push(o.q.limit); return { runs: runs.filter((r) => o.q.limit > 60 || !r.older) }; }
      const got = files[`${o.q.run}/${o.q.path}`];
      if (!got) throw new Error(`no file ${o.q.path}`);
      return got;
    } };
    const ctx = /** @type {any} */ ({ client: { base: '', mode: 'api' }, tabState: (/** @type {string} */ id) => (states[id] ||= {}), navigate: (/** @type {string} */ t) => went.push(t) });
    const view = P.mount(root, ctx, api);
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...root.querySelectorAll('button')].find((b) => b.textContent === t));
    return { root, states, went, limits, button, text: () => root.textContent || '', end: () => { view.unmount(); root.remove(); } };
  }
  const NEW = { name: 'new', performance: 'report/performance.json', started: 2 }, OLD = { name: 'old', performance: 'report/tuning.json', started: 1 };

  describe('performance page', () => {
    it('shows the answer first, the function by name, and sets a value in the form without a start', async () => {
      const p = page([NEW, { name: 'x', performance: '' }], { 'new/report/performance.json': doc() });
      await until(() => p.root.querySelector('.pf-answer'));
      expect(p.root.querySelector('.pf-answer')?.textContent).toBe('The main process is the limit.');
      for (const x of ['15.0 frames/s', '27 %', '~59 frames/s', 'Saver.decode', 'Tensor.item (200 ms)', 'at least 16.0']) expect(p.text().includes(x)).toBe(true);
      expect(p.root.querySelectorAll('option').length).toBe(1);                      // only runs with a report
      p.button('Set in the form').click();
      expect(p.states.launcher.values.overnight).toEqual({ NIGHT_BATCH: '24' });
      expect(p.went).toEqual(['launcher']);
      p.end();
    });
    it('the board: every config with its best speed, and the night with it', async () => {
      const sp = (/** @type {number} */ v, /** @type {string} */ kind) => ({ kind, date: '2026-12-31', version: 'v1', frames_s: v, batch: 8, workers: 5, gpu_pct: 36, startup_s: 108, run: 'r' });
      const row = (/** @type {string} */ config, /** @type {any} */ best, /** @type {any} */ last) => ({ config, data: '/data/set', gpu: 'g', threads: '10', best, last });
      const p = page([], { speeds: { rows: [row('fast', sp(40, 'tune'), sp(40, 'tune')), row('slow', sp(28.3, 'night'), sp(20, 'night'))], problem: '' } });
      await until(() => p.root.querySelector('.pf-table'));
      expect([...p.root.querySelectorAll('.pf-table tbody tr')].map((r) => [...r.children].slice(0, 6).map((c) => c.textContent).join('|')).join(' ')).toBe('1|fastset|40.0|40.0|8|5 2|slowset|28.3|20.0|8|5');
      expect(p.root.querySelectorAll('.pf-worse').length).toBe(1);
      const use = /** @type {HTMLButtonElement[]} */ ([...p.root.querySelectorAll('.pf-table button')]);
      use[0].click();
      expect(p.states.launcher.values.overnight).toEqual({ NIGHT_MODE: 'night', NIGHT_BATCH: 'auto', NIGHT_WORKERS: 'auto', NIGHT_CHUNK: 'auto', NIGHT_CONFIG: 'fast', NIGHT_DATA: '/data/set' });
      use[1].click();
      expect(p.states.launcher.values.overnight.NIGHT_BATCH + p.states.launcher.values.overnight.NIGHT_WORKERS).toBe('85');   // of a night: its numbers, Tune saved none
      p.end();
    });
    it('the function chart goes in and out again', async () => {
      const p = page([NEW], { 'new/report/performance.json': doc() });
      await until(() => p.root.querySelector('.pf-ice'));
      const names = () => [...p.root.querySelectorAll('.pf-ice button')].map((b) => b.textContent).join();
      expect(names()).toBe('one batch,Saver,Saver.decode,Tensor.item,other,model');
      /** @type {HTMLButtonElement[]} */ ([...p.root.querySelectorAll('.pf-ice button')])[2].click();
      expect(names()).toBe('Saver.decode,Tensor.item');
      p.button('One batch').click();
      expect(names().startsWith('one batch')).toBe(true);
      p.end();
    });
    it('every section can be missing', () => {
      const ctx = /** @type {any} */ ({ tabState: () => ({}), navigate: () => {} });
      for (const k of ['speed', 'batch', 'capacity', 'functions', 'series']) {
        const d = doc({ [k]: undefined });
        if (k === 'speed') { d.batch = undefined; d.functions = undefined; }        // these three come from one measurement
        if (k === 'batch') d.speed = { frames_s: 15 };
        expect(P.draw(d, ctx, null).length > 0).toBe(true);
        expect(L.asText(d, 'r').includes('The main process')).toBe(true);
      }
      const bare = doc({ batch: undefined, capacity: undefined, functions: undefined, series: undefined, speed: undefined, next: [] });
      expect(P.draw(bare, ctx, null).length).toBe(1);
    });
    it('a Tune of an older version is read too, and two runs are compared', async () => {
      const p = page([NEW, OLD], { 'new/report/performance.json': doc({ speed: { ...doc().speed, frames_s: 30 } }), 'old/report/tuning.json': TUNE, 'old/report/tuning.txt': 'x\nWHAT HOLDS IT UP: the main process.\n' }, { other: 'old' });
      await until(() => p.text().includes('Against the other run'));
      expect(p.text().includes('15.0 → 30.0 frames/s: this run is 2.00 times as fast')).toBe(true);
      const selects = /** @type {HTMLSelectElement[]} */ ([...p.root.querySelectorAll('select')]);
      selects[0].value = 'old'; selects[0].dispatchEvent(new Event('change'));
      await until(() => p.text().includes('The limit: the main process.'));
      expect(p.text().includes('batch 24: no rate. no memory')).toBe(true);
      p.end();
    });
    it('compares per frame, also with another batch', () => {
      const a = doc(), b = doc({ batch: { ...doc().batch, size: 16, stages: [{ name: 'Saver', kind: 'main', ms: 160, share: 0.3 }] } });
      const r = L.compareStages(a, b);
      expect(r[0]).toEqual({ name: 'Saver', kind: 'main', before: 43.75, after: 10, diff: -33.75 });
      expect(r.find((/** @type {any} */ x) => x.name === 'model').after).toBe(null);
    });
    it('without a report it leads to Tune; an unknown file says what to do; a run out of the list is looked for', async () => {
      const p = page([], {});
      await until(() => p.button('Go to Tune'));
      p.button('Go to Tune').click();
      expect(p.states.launcher.values.overnight).toEqual({ NIGHT_MODE: 'tune' });
      p.end();
      const q = page([NEW], { 'new/report/performance.json': { schema: 'gtwb.performance/9' } });
      await until(() => q.text().includes('Update the workbench'));
      q.end();
      const r = page([NEW, { ...OLD, older: true }], { 'new/report/performance.json': doc(), 'old/report/tuning.json': TUNE }, { run: 'old' });
      await until(() => r.text().includes('from a version that did not look inside'));
      expect(r.limits).toEqual([60, 500]);
      r.end();
    });
    it('a line has a gap where nothing was measured', () => {
      expect(L.linePath([[0, 1], [1, null], [2, 1], [4, 2]], 1, 2)).toBe('M0.00 50.00M50.00 50.00L100.00 0.00');
    });
  });
}
