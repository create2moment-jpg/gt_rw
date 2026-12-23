// @ts-check
/** Card "Results store" of the Storage tab: what it says for a store with ready and not ready imports, without scene facts, without a store, with the plug-in off. */
import { describe, it, expect } from './runner.js';

const META = { model_family: null, config_name: null, checkpoint_sha256: null, change_note: null, created_utc: '2026-12-23T12:00:00+00:00', source_kind: null, lowest_score: 0.05, max_boxes: null, sensors: null, training_step: null, training_data: null };
/** @param {string} id @param {any} [more] @param {any} [meta] */
const model = (id, more = {}, meta = {}) => ({ id, run_id: `r${id}`, model_key: `k${id}`, name: `Model ${id}`, role: '', about: '', slot: 0, line: 'solid', state: 'ready', note: null, n_recordings: 350, imported: 350, bytes: 2.1e9,
  matching_bytes: 1e6, distances: [2], release_limit: 0.3, release_limit_per_class: false, limits: { score_min: 0.05 }, meta: { ...META, ...meta }, ...more });
const CAT = {
  version: 1, dataset_version: 'v', words: 'ready', recordings: [],
  models: [model('A', { n_recordings: 325, waiting: 25, role: 'online' }, { config_name: 'config_a', checkpoint_sha256: 'a1b2c3d4e5f6' }), model('B', { id: 'rB', state: 'not_matched', distances: [], release_limit: null, imported: 350, waiting: 350, role: 'offline' })],
  store: { name: 'my_results', path: 'D:/data/my_results', rehearsal: false, changed_utc: '2026-12-23T10:00:00+00:00', dataset_folder: true, bytes: { boxes: 4.2e9, matching: 1.4e9 },
    facts: { id: 'v', created_utc: null, dataset_name: 'train_set', recordings: 350, frames: 21000, bytes: 11.2e9, complete: true } },
};
const SCAN = { path: '', bytes: 41e9, objects: 27.1e9, compact: 4e9, export: 3e8, nights: { count: 2, bytes: 9e9 }, complete: true };

/** @param {string} base */
export async function register(base) {
  const S = await import(base + 'js/tabs/ext/storage_results.js');
  const now = Date.parse('2026-12-23T12:00:00Z');

  describe('results store card: what it says', () => {
    it('the flow has the real counts and sizes, the newest model is first', () => {
      const v = S.storeView(/** @type {any} */ (CAT), SCAN, now);
      expect(v.subtitle).toBe('41.0 GB on disk · changed 2 h ago');
      expect(v.flow.map((s) => [s.title, s.count, s.size])).toEqual([['Original data', 'train_set', ''], ['Scene facts', '350 sequences, 21,000 frames', '11.2 GB'], ['Matching', '0 of 2 imports ready', '1.4 GB'], ['Model boxes', '2 models', '4.2 GB']]);
      expect(v.models.map((b) => b.name)).toEqual(['Model B', 'Model A']);
      expect(v.models[1].known).toEqual(['config config_a', 'checkpoint a1b2c3d4']);
      expect(v.models[0].known).toEqual([]);                                        // not recorded: left out, told in Details
      expect(v.also).toEqual(['fast copy 4.0 GB', 'export 300 MB', '2 night work folders beside it 9.0 GB', 'older versions and unused files 10.3 GB']);
    });
    it('ready in part, not ready, and what can be prepared', () => {
      const [b, a] = S.storeView(/** @type {any} */ (CAT), null, now).models;
      expect([a.imports[0].text, a.imports[0].state, a.imports[0].prepare]).toEqual(['lowest score 0.05 · boxes for 350 sequences', '325 ready to compare', 'Prepare the other 25']);
      expect([b.imports[0].state, b.imports[0].prepare]).toEqual(['not ready: labels not connected', 'Prepare now']);
      const gone = S.storeView(/** @type {any} */ ({ ...CAT, models: [model('A', { n_recordings: 325, waiting: 0, not_in_facts: 25 })] }), null, now).models[0].imports[0];
      expect([gone.state, gone.prepare]).toEqual(['325 ready to compare, 25 not in the scene facts', '']);
    });
    it('no scene facts yet: the models are listed, nothing can be prepared', () => {
      const v = S.storeView(/** @type {any} */ ({ ...CAT, models: [CAT.models[1]], store: { ...CAT.store, facts: null } }), null, now);
      expect(v.flow[1].count).toBe('none yet');
      expect([v.models[0].imports[0].state, v.models[0].imports[0].prepare]).toEqual(['not ready: no scene facts yet', '']);
      expect(v.subtitle).toContain('not measured yet');
    });
    it('two imports of one model are two lines under it, with the limit that differs', () => {
      const two = [model('A', { model_key: 'k' }), model('B', { model_key: 'k', limits: { score_min: 0.05, range_x_max_m: 40 } })];
      const v = S.storeView(/** @type {any} */ ({ ...CAT, models: two }), null, now);
      expect(v.models.length).toBe(1);
      expect(v.models[0].imports.map((i) => i.apart.includes('40 m'))).toEqual([true, false]);
    });
    it('a results folder that needs another store says so, not "no store is chosen"', () => {
      const other = 'the results folder works on scene facts that are not in this store: choose the store it was made with';
      expect(S.problemOf({ status: 400, fix: 'set sensor_state.store_folder', message: other })).toEqual({ text: other, action: 'folder' });
      expect(S.problemOf({ status: 400, fix: 'set sensor_state.store_folder', message: 'The sensor state store folder is not set. Choose it.' }).text).toContain('No results store is chosen yet');
    });
    it('why there is no list', () => {
      expect(S.problemOf({ status: 400, fix: 'set sensor_state.store_folder', message: 'x' })).toEqual({ text: 'x', action: 'folder' });
      expect(S.problemOf({ status: 404, fix: 'set sensor_state.store_folder', message: 'does not exist here' }).text).toContain('not there any more');
      expect(S.problemOf({ status: 404, fix: 'set sensor_state.enabled', message: 'x' }).action).toBe('folder');
      expect(S.problemOf({ status: 404, fix: '', message: 'no route' }).action).toBe('plugin');
      expect(S.problemOf({ status: 500, message: 'broken' })).toEqual({ text: 'The results store cannot be read: broken', action: 'again' });
    });
  });

  describe('results store card: the page', () => {
    /** @param {any} answer @param {(host: HTMLElement, calls: any[], states: any, card: any) => Promise<void>} body */
    async function withCard(answer, body) {
      const host = document.createElement('div');
      document.body.append(host);
      /** @type {any[]} */ const calls = [];
      /** @type {any} */ const states = {};
      const ctx = /** @type {any} */ ({ client: { base: '' }, tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}), bus: { emit() {} }, navigate: (/** @type {string} */ t) => calls.push(['navigate', t]) });
      const fetchImpl = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => {
        const post = !!o && o.method === 'POST';
        calls.push([post ? 'POST' : 'GET', u, post ? JSON.parse(o.body) : null]);
        const [status, doc] = u.endsWith('/catalogue') ? answer : [200, { state: post ? 'done' : 'idle', note: post ? '25 are not in the facts' : undefined }];
        return { ok: status < 400, status, statusText: '', text: async () => JSON.stringify(doc), json: async () => doc };
      });
      const card = S.mountResultsStore(host, { ctx, scan: () => SCAN, rescan: () => {}, fetchImpl });
      for (let i = 0; i < 50 && (host.textContent || '').includes('Reading the descriptions'); i++) await new Promise((r) => setTimeout(r, 10));
      try { await body(host, calls, states, card); } finally { card.destroy(); host.remove(); }
    }
    const press = (/** @type {Element} */ el, /** @type {string} */ text) => /** @type {HTMLButtonElement} */ ([...el.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === text)).click();

    it('one request for the list; Prepare asks first, then starts the matching of that import; no delete button', async () => {
      await withCard([200, CAT], async (host, calls) => {
        expect(calls.filter((c) => c[1].endsWith('/catalogue')).length).toBe(1);
        expect(host.textContent).toContain('Results store: my_results');
        expect((host.textContent || '').includes('D:/data')).toBe(false);
        expect(/delete|remove/i.test([...host.querySelectorAll('button')].map((b) => b.textContent).join())).toBe(false);
        press(host, 'Prepare now');
        expect(host.textContent).toContain('If a night run is still adding sequences, wait');
        expect(calls.some((c) => c[0] === 'POST')).toBe(false);
        press(host, 'Prepare');
        for (let i = 0; i < 50 && calls.filter((c) => c[1].endsWith('/catalogue')).length < 2; i++) await new Promise((r) => setTimeout(r, 10));
        expect(calls.filter((c) => c[0] === 'POST')).toEqual([['POST', '/api/x/sensor_state/metrics/match', { run_id: 'rB' }]]);
      });
    });
    it('a matching with a note: the list is loaded again and the note is shown', async () => {
      await withCard([200, CAT], async (host, calls) => {
        press(host, 'Prepare now');
        press(host, 'Prepare');
        for (let i = 0; i < 50 && calls.filter((c) => c[1].endsWith('/catalogue')).length < 2; i++) await new Promise((r) => setTimeout(r, 10));
        await new Promise((r) => setTimeout(r, 20));
        expect(calls.filter((c) => c[1].endsWith('/catalogue')).length).toBe(2);
        expect(host.textContent).toContain('Prepared, with a note: 25 are not in the facts');
      });
    });
    it('a note being typed survives a new size scan', async () => {
      await withCard([200, CAT], async (host, calls, states, card) => {
        /** @type {HTMLButtonElement} */ (host.querySelector('.sr-head .btn-icon')).click();
        const about = /** @type {HTMLTextAreaElement} */ (host.querySelector('.rlm-edit textarea'));
        about.value = 'half a note';
        card.update();
        const now_ = /** @type {HTMLTextAreaElement} */ (host.querySelector('.rlm-edit textarea'));
        expect([now_.value, document.activeElement === now_]).toEqual(['half a note', true]);
      });
    });
    it('Scores opens the metrics with this import', async () => {
      await withCard([200, CAT], async (host, calls, states) => {
        press(host, 'Scores');
        expect(calls[calls.length - 1]).toEqual(['navigate', 'cohorts']);
        expect([states.cohorts.source, states.cohorts.metrics.a, states.cohorts.metrics.mode]).toEqual(['sensor_state', 'A', 'query']);
      });
    });
    it('no store and plug-in off say what to do', async () => {
      await withCard([400, { error: { message: 'not set', details: { fix: 'set sensor_state.store_folder' } } }], async (host) => { expect(host.textContent).toContain('Choose folder'); });
      await withCard([404, { error: { message: 'unknown', details: null } }], async (host, calls) => { press(host, 'Open Solution'); expect(calls[calls.length - 1]).toEqual(['navigate', 'solution']); });
    });
  });
}
