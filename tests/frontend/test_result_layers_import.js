// @ts-check
/** Add results dialog: the logic that needs no page (form checks, request body, texts) and a smoke test of the dialog with a fake backend. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/tabs/ext/result_layers_import.js');
  const form = (/** @type {any} */ o = {}) => ({ name: 'model a', role: 'online', sha: '', config: '', note: '', limits: {}, ...o });

  describe('result_layers_import.logic', () => {
    it('crumbs start at the list of folders', () => {
      expect(M.crumbsOf(['a', 'b']).map((/** @type {any} */ c) => c.label).join('|')).toBe('Folders|a|b');
      expect(M.crumbsOf(['a', 'b'])[2].parts).toEqual(['a', 'b']);
      expect(M.crumbsOf([])[0].parts).toEqual([]);
    });
    it('default name skips dump, chunks and the chunk number', () => {
      expect(M.defaultName(['night', 'chunks', 'm1_c003', 'dump'])).toBe('m1');
      expect(M.defaultName(['x', 'run 7'])).toBe('run 7');
      expect(M.defaultName(['dump'])).toBe('');
      expect(M.defaultName(['_bad'])).toBe('bad');
    });
    it('validateForm names the field and says what to do', () => {
      expect(M.validateForm(form())).toEqual({});
      expect(Object.keys(M.validateForm(form({ name: '' })))).toEqual(['name']);
      expect(Object.keys(M.validateForm(form({ name: '-x' })))).toEqual(['name']);
      expect(Object.keys(M.validateForm(form({ sha: 'abc' })))).toEqual(['sha']);
      expect(M.validateForm(form({ sha: 'ab'.repeat(32) }))).toEqual({});
      expect(Object.keys(M.validateForm(form({ note: 'a\nb' })))).toEqual(['note']);
      expect(Object.keys(M.validateForm(form({ limits: { max_boxes: '0' } })))).toEqual(['max_boxes']);
      expect(Object.keys(M.validateForm(form({ limits: { max_boxes: '2.5' } })))).toEqual(['max_boxes']);
      expect(Object.keys(M.validateForm(form({ limits: { max_boxes: 'x' } })))).toEqual(['max_boxes']);
      expect(M.validateForm(form({ limits: { max_boxes: '224', range_x_min_m: '-5', range_x_max_m: '80' } }))).toEqual({});
      expect(Object.keys(M.validateForm(form({ limits: { range_y_min_m: '5', range_y_max_m: '5' } })))).toEqual(['range_y_max_m']);
    });
    it('buildBody sends names below a root, never a path, and fills limits from the model in the store', () => {
      const b = M.buildBody({ root: 'r1', parts: ['a', 'b'] }, form({ sha: 'AB'.repeat(32), limits: { range_x_max_m: '80' } }), { max_boxes: 224, range_x_max_m: 50 });
      expect(b.root).toBe('r1');
      expect(b.rel).toBe('a/b');
      expect(b.checkpoint_sha256).toBe('ab'.repeat(32));
      expect(b.limits).toEqual({ max_boxes: 224, range_x_max_m: 80 });          // typed wins, empty is prefilled
      expect(M.buildBody({ root: 'r1', parts: [] }, form()).limits).toEqual({});
    });
    it('numbers and seconds read plainly', () => {
      expect(M.fmtCount(1234567)).toBe('1,234,567');
      expect(M.fmtCount(12)).toBe('12');
      expect(M.fmtSeconds(7)).toBe('7 s');
      expect(M.fmtSeconds(125)).toBe('2 min 05 s');
    });
    it('checkFacts and groupProblems', () => {
      const r = { kind: 'chunks', chunks: ['a', 'b'], found: { recordings: 3, frames: 1500, boxes: 9000, lowest_score: 0.06, threshold: 0.05 },
        store: { recordings: 350, known: 2 }, link: { frames: 100, unlinked: 3 }, model: { mode: 'append', by: 'checkpoint hash', run_name: 'm', new: 1 }, plan: { steps: 3 },
        problems: [{ level: 'info', code: 'a', text: 'n', fix: '' }, { level: 'error', code: 'b', text: 'e', fix: 'do' }, { level: 'warning', code: 'c', text: 'w', fix: '' }] };
      const f = M.checkFacts(r);
      expect(f[0].value).toBe('2 chunk folders, taken as one result');
      expect(f.find((/** @type {any} */ x) => x.label === 'Recordings').value).toBe('3 (2 of them in the store, which has 350)');
      expect(f.find((/** @type {any} */ x) => x.label === 'Lowest stored score').value).toBe('0.05');
      expect(f.find((/** @type {any} */ x) => x.label === 'Frames link by time').value).toBe('97 of 100 sampled frames');
      expect(f.find((/** @type {any} */ x) => x.label === 'Model').value).toContain('1 new recordings');
      expect(f.find((/** @type {any} */ x) => x.label === 'The import').value).toContain('2 step(s)');
      const g = M.groupProblems(r.problems);
      expect([g.errors.length, g.warnings.length, g.notes.length]).toEqual([1, 1, 1]);
      expect(M.checkFacts(null)).toEqual([]);
    });
    it('progress and end texts: only a complete match is done', () => {
      expect(M.progressText({ state: 'running', step: 1, steps: 3, text: 'Adding', seconds: 65 })).toBe('Step 2 of 3: Adding (1 min 05 s)');
      expect(M.progressText({ state: 'done' })).toBe('');
      expect(M.endText({ state: 'done', result: { name: 'm', recordings: 1200 } }).text).toBe('Done. "m" has 1,200 recordings and is now a layer.');
      expect(M.endText({ state: 'done', result: {} }).reload).toBe(true);
      const inc = M.endText({ state: 'incomplete', message: '2 recording(s) could not be matched' });
      expect([inc.tone, inc.reload]).toEqual(['warn', true]);
      expect(M.endText({ state: 'failed', message: 'x' }).tone).toBe('err');
      expect(M.endText({ state: 'failed' }).reload).toBe(false);
    });
  });

  describe('result_layers_import.api', () => {
    it('calls the routes with JSON for POST and a query for browse', async () => {
      /** @type {any[]} */ const seen = [];
      const f = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => { seen.push([u, o]); return { ok: true, text: async () => '{"x":1}' }; });
      const api = new M.ImportApi('http://h/', f);
      await api.browse('r1', ['a b', 'c']);
      expect(seen[0][0]).toBe('http://h/api/x/result_layers/import/browse?root=r1&rel=a%20b%2Fc');
      await api.browse('', []);
      expect(seen[1][0]).toBe('http://h/api/x/result_layers/import/browse');
      await api.start({ name: 'n' });
      expect(seen[2][1].method).toBe('POST');
      expect(seen[2][1].headers['Content-Type']).toBe('application/json');
      expect(seen[2][1].body).toBe('{"name":"n"}');
    });
    it('an error answer becomes an error with the backend message', async () => {
      const f = /** @type {any} */ (async () => ({ ok: false, status: 403, statusText: 'Forbidden', text: async () => '{"error":{"message":"outside the allowed folders"}}' }));
      let msg = '';
      try { await new M.ImportApi('', f).check({}); } catch (e) { msg = /** @type {any} */ (e).message; }
      expect(msg).toBe('outside the allowed folders');
    });
  });

  describe('result_layers_import.watch', () => {
    /** @param {any[]} states */
    const fake = (states) => /** @type {any} */ (async () => ({ ok: true, text: async () => JSON.stringify(states.length > 1 ? states.shift() : states[0]) }));
    it('buildBody carries the confirmation and the adopted run', () => {
      const b = M.buildBody({ root: 'r', parts: ['a'] }, form({ sameModel: true, adopt: 'run7' }));
      expect([b.same_model, b.adopt]).toEqual([true, 'run7']);
      expect([M.buildBody({ root: 'r', parts: [] }, form()).same_model, M.buildBody({ root: 'r', parts: [] }, form()).adopt]).toEqual([false, '']);
    });
    it('the end of an import is reported once, without any dialog open', async () => {
      /** @type {any[]} */ const got = [];
      const f = fake([{ state: 'running', started: 1, steps: 2 }, { state: 'done', started: 1, result: { run_id: 'r' } }]);
      M.watchImport({ fetchImpl: f, onDone: (/** @type {any} */ r) => got.push(r) });
      await new Promise((r) => setTimeout(r, 1500));
      expect(got).toEqual([{ run_id: 'r' }]);
      M.watchImport({ fetchImpl: fake([{ state: 'done', started: 1, result: { run_id: 'r' } }]), onDone: (/** @type {any} */ r) => got.push(r) });
      await new Promise((r) => setTimeout(r, 100));
      expect(got.length).toBe(1);                          // an end that was never seen running (or already reported) is not reported again
    });
    it('an incomplete end is not reported as done', async () => {
      /** @type {any[]} */ const got = [];
      M.watchImport({ fetchImpl: fake([{ state: 'running', started: 2 }, { state: 'failed', started: 2, message: 'x' }]), onDone: (/** @type {any} */ r) => got.push(r), afterStart: true });
      await new Promise((r) => setTimeout(r, 1500));
      expect(got.length).toBe(0);
    });
  });

  describe('result_layers_import.dialog', () => {
    it('opens on the roots, offers a keyboard-usable list and closes cleanly', async () => {
      const f = /** @type {any} */ (async (/** @type {string} */ u) => ({ ok: true, text: async () => JSON.stringify(u.includes('/state') ? { state: 'idle' } : { roots: [{ id: 'r1', label: 'Home', path: '/home/x' }] }) }));
      const close = M.openImportDialog({ fetchImpl: f });
      await new Promise((r) => setTimeout(r, 50));
      const dlg = document.querySelector('dialog.rli');
      expect(!!dlg).toBe(true);
      expect(/** @type {any} */ (dlg).getAttribute('aria-labelledby')).toBe('rli-title');
      const rows = /** @type {any} */ (dlg).querySelectorAll('.rli-row');
      expect(rows.length).toBe(1);
      expect(rows[0].textContent).toContain('Home');
      const use = [.../** @type {any} */ (dlg).querySelectorAll('button')].find((/** @type {any} */ b) => b.textContent === 'Use this folder');
      expect(use.disabled).toBe(true);                     // nothing picked yet
      close();
      expect(document.querySelector('dialog.rli')).toBeNull();
    });
  });
}
