// @ts-check
/** Storage tab (js/tabs/ext/storage*.js): pure logic, the API client, the registration and the mounted tab with a stubbed backend. */
import { describe, it, expect } from './runner.js';

/** @param {any} body @param {number} [status] */
function jsonRes(body, status = 200) {
  return { ok: status < 400, status, statusText: 'x', headers: { get: () => 'application/json' }, text: async () => JSON.stringify(body) };
}

const PARTS = { tensors: 600, sensor_points: 300, patches: 0, images: 1000, frames: 50, manifest: 10, recorder: 0, other: 0 };
/** @param {string} id @param {number} bytes @param {any} [o] */
const run = (id, bytes, o = {}) => ({ run_id: id, bytes, parts: PARTS, measured: true, created: '2026-12-01T10:00:00Z', last_opened: '', checkpoint: '/c/a.ckpt', config_name: 'cfg', capture_level: 'standard',
  frames: 3, sequences: 1, pinned: false, protected: [], slimmed: null, slim_saves: 1900, ...o });
const DOC = {
  scan: { state: 'done', error: '', progress: { done: 3, total: 3 } },
  inventory: { scanned: new Date().toISOString(), elapsed_s: 0.5, complete: true,
    runs: [run('small', 100, { slim_saves: 0 }), run('big', 5000), run('pinned_run', 3000, { pinned: true, protected: ['pinned'] })],
    totals: { runs: 3, bytes: 8100, parts: PARTS, unmeasured: 0 }, by_checkpoint: [{ checkpoint: '/c/a.ckpt', runs: 3, bytes: 8100, run_ids: [] }],
    caches: [{ kind: 'data cache', name: 'objects', path: '/cache/objects', bytes: 4e9, complete: true, clear_scope: 'namespace:derived', what: 'results tier' }],
    checkpoint_roots: [{ path: '/ck', exists: true, bytes: 2e9, files: 2, complete: true }], mf: { path: '/mf', exists: true, bytes: 1e10, complete: true } },
  trash: { items: [{ trash_id: 'old__20260101T000000', run_id: 'old', trashed: '2026-01-01T00:00:00Z', bytes: 4000, has_meta: true }], count: 1, bytes: 4000 },
  disk: { path: '/runs', total: 1e12, free: 5e9, warn_free_gb: 20, low: true } };

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/storage_logic.js');
  const A = await import(base + 'js/tabs/ext/storage_api.js');
  const tab = await import(base + 'js/tabs/ext/storage.js');
  const R = await import(base + 'js/tabs/registry.js');

  describe('storage registration', () => {
    it('the tab is registered lazily in the Workbench section after Resources, with a probe so it hides when switched off', () => {
      expect(R.tabDef('storage').probe).toBe('/api/x/storage');
      expect(R.TAB_IDS.includes('storage')).toBe(true);
      expect(typeof tab.mount).toBe('function');
      expect(R.tabDef('storage').section).toBe('workbench');
      const wb = R.navSections().find((/** @type {any} */ g) => g.section.id === 'workbench').tabs.map((/** @type {any} */ t) => t.id);
      expect(wb.indexOf('storage')).toBe(wb.indexOf('resources') + 1);
    });
  });

  describe('storage logic', () => {
    it('sizes and ages read well', () => {
      expect(L.sizeText(0)).toBe('0 B');
      expect(L.sizeText(1500)).toBe('1.5 KB');
      expect(L.sizeText(5.2e9)).toBe('5.2 GB');
      expect(L.sizeText(250e6)).toBe('250 MB');
      expect(L.sizeText(null)).toBe('—');
      expect(L.sizeText(-1)).toBe('—');
      const now = Date.parse('2026-12-20T12:00:00Z');
      expect(L.ageText('2026-12-20T11:59:30Z', now)).toBe('just now');
      expect(L.ageText('2026-12-20T10:00:00Z', now)).toBe('2 h ago');
      expect(L.ageText('2026-12-10T12:00:00Z', now)).toBe('10 d ago');
      expect(L.ageText('', now)).toBe('—');
    });
    it('the breakdown adds up to 100 percent and drops empty parts', () => {
      const b = L.breakdown(PARTS);
      expect(b.map((/** @type {any} */ s) => s.id)).toEqual(['tensors', 'sensor_points', 'images', 'frames', 'manifest']);
      expect(Math.round(b.reduce((/** @type {number} */ a, /** @type {any} */ s) => a + s.pct, 0))).toBe(100);
      expect(L.breakdown(null)).toEqual([]);
    });
    it('rows sort by size, created, last opened and name; unmeasured runs sort last by size', () => {
      const rows = L.runRows({ inventory: { runs: [run('a', 10), run('b', 30, { created: '2026-11-01T00:00:00Z' }), { ...run('c', 0), bytes: null, measured: false }] } });
      expect(L.sortRows(rows, 'size', true).map((/** @type {any} */ r) => r.id)).toEqual(['b', 'a', 'c']);
      expect(L.sortRows(rows, 'size', false).map((/** @type {any} */ r) => r.id)).toEqual(['c', 'a', 'b']);
      expect(L.sortRows(rows, 'created', false)[0].id).toBe('b');
      expect(L.sortRows(rows, 'name', false).map((/** @type {any} */ r) => r.id)).toEqual(['a', 'b', 'c']);
      expect(L.runRows(null)).toEqual([]);
    });
    it('a protected run cannot be trashed or slimmed, a run with nothing heavy cannot be slimmed', () => {
      const [small, big, pinned] = L.runRows(DOC);
      expect(L.rowActions(big)).toEqual({ pin: true, trash: true, slim: true, force: false, why: '' });
      expect(L.rowActions(small).slim).toBe(false);
      const p = L.rowActions(pinned);
      expect(p.trash).toBe(false);
      expect(p.slim).toBe(false);
      expect(p.why).toContain('pinned');
      expect(p.force).toBe(false);
      expect(L.rowActions({ ...big, protected: ['live: manifest.json changed in the last 10 min'], saves: 5 }).force).toBe(true);
      expect(L.rowActions({ ...big, protected: ['live: x', 'pinned'], saves: 5 }).force).toBe(false);
    });
    it('the confirmations name the count and size and carry the exact token the backend wants', () => {
      const items = [{ trash_id: 'a__20260101T000000', run_id: 'a', bytes: 1 }, { trash_id: 'b__20260101T000000', run_id: 'b', bytes: 2 }];
      const c = L.emptyConfirm({ count: 2, bytes: 5.2e9, token: 'abc', complete: true, items });
      expect(c.ok).toBe(true);
      expect(c.token).toBe('abc');
      expect(c.ids).toEqual(['a__20260101T000000', 'b__20260101T000000']);
      expect(c.text).toContain('2 trashed captures');
      expect(c.text).toContain('a, b');
      const inc = L.emptyConfirm({ count: 2, bytes: 5, token: '', complete: false, items });
      expect(inc.ok).toBe(false);
      expect(inc.text).toContain('could not be measured completely');
      expect(L.slimConfirm('r1', { bytes: 5, removes: ['tensors'], complete: false }).ok).toBe(false);
      expect(c.text).toContain('5.2 GB');
      expect(c.text).toContain('cannot be undone');
      expect(L.emptyConfirm({ count: 0, bytes: 0, token: '0:0' }).ok).toBe(false);
      const s = L.slimConfirm('r1', { bytes: 1.5e9, removes: ['tensors', 'images'] });
      expect(s.token).toBe('r1:1500000000');
      expect(s.text).toContain('1.5 GB');
      expect(s.text).toContain('cannot be undone');
      expect(L.slimConfirm('r1', { bytes: 0, removes: [] }).ok).toBe(false);
    });
    it('free space warns, the scan state is told, the locations are listed read-only', () => {
      expect(L.diskView(DOC).low).toBe(true);
      expect(L.diskView(DOC).text).toContain('5.0 GB');
      expect(L.diskView({}).text).toContain('unknown');
      expect(L.scanText({ state: 'running', progress: { done: 1, total: 4 } }, null)).toContain('1/4');
      expect(L.scanText({ state: 'failed', error: 'x' }, null)).toContain('scan failed: x');
      expect(L.scanText(DOC.scan, { ...DOC.inventory, complete: false })).toContain('not measured');
      const loc = L.locationRows(DOC.inventory);
      expect(loc.map((/** @type {any} */ r) => r.kind)).toEqual(['data cache', 'checkpoint folder', 'Model Forensic']);
      expect(loc.filter((/** @type {any} */ r) => r.clear).length).toBe(1);
    });
  });

  describe('storage api', () => {
    it('uses the extension routes, POSTs JSON and turns an error envelope into an ApiError', async () => {
      /** @type {any[]} */ const calls = [];
      const ok = new A.StorageApi('http://h/', async (/** @type {string} */ u, /** @type {any} */ o) => { calls.push([u, o]); return jsonRes({ ok: 1 }); });
      await ok.inventory();
      await ok.scan();
      await ok.pin('r 1', true);
      await ok.trash('r1');
      await ok.restore('r1__20260101T000000');
      await ok.emptyPreview(7);
      await ok.empty('tok', ['a__20260101T000000']);
      await ok.slimPreview('r 1');
      await ok.slim('r1', 'r1:5');
      await ok.clearCache('namespace:derived');
      expect(calls.map((c) => `${c[1].method} ${c[0]}`)).toEqual(['GET http://h/api/x/storage/inventory', 'POST http://h/api/x/storage/scan', 'POST http://h/api/x/storage/pin',
        'POST http://h/api/x/storage/trash', 'POST http://h/api/x/storage/restore', 'POST http://h/api/x/storage/empty_trash', 'POST http://h/api/x/storage/empty_trash',
        'GET http://h/api/x/storage/slim_preview?run=r%201', 'POST http://h/api/x/storage/slim', 'POST http://h/api/x/storage/clear_cache']);
      expect(calls[2][1].body).toBe('{"run_id":"r 1","pinned":true}');
      expect(calls[5][1].body).toBe('{"older_than_days":7}');
      expect(calls[6][1].body).toBe('{"confirm":"tok","ids":["a__20260101T000000"]}');
      expect(calls[8][1].body).toBe('{"run_id":"r1","confirm":"r1:5"}');
      const bad = new A.StorageApi('', async () => jsonRes({ error: { code: 'conflict', message: 'r1: not removed, it is pinned' } }, 409));
      let err = null;
      try { await bad.trash('r1'); } catch (e) { err = e; }
      expect(/** @type {any} */ (err).message).toBe('r1: not removed, it is pinned');
      expect(/** @type {any} */ (err).code).toBe('conflict');
      expect(/** @type {any} */ (err).status).toBe(409);
    });
  });

  describe('storage tab', () => {
    /** @param {(u: string, o: any) => any} responder @param {(root: HTMLElement) => Promise<void>} body */
    async function withTab(responder, body) {
      const orig = globalThis.fetch;
      globalThis.fetch = /** @type {any} */ (async (/** @type {string} */ u, /** @type {any} */ o) => responder(u, o));
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {any} */ const states = {};
      const ctx = /** @type {any} */ ({ client: { base: '' }, tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}), bus: { emit() {} } });
      try {
        const inst = tab.mount(root, ctx);
        await body(root);
        inst.unmount();
        expect(root.childNodes.length).toBe(0);
      } finally {
        globalThis.fetch = orig;
        root.remove();
      }
    }
    const wait = async (/** @type {() => boolean} */ cond) => { for (let k = 0; k < 80 && !cond(); k++) await new Promise((r) => setTimeout(r, 40)); };
    const button = (/** @type {Element} */ root, /** @type {string} */ text) => /** @type {HTMLButtonElement} */ (Array.from(root.querySelectorAll('button')).find((b) => (b.textContent || '').startsWith(text)));

    it('lists the runs by size with the bar, disables the buttons of a pinned run, warns about low free space and sends no request on a bare view', async () => {
      /** @type {string[]} */ const posts = [];
      await withTab((u, o) => { if (o && o.method === 'POST') posts.push(u); return jsonRes(DOC); }, async (root) => {
        await wait(() => root.querySelectorAll('.st-run').length === 3);
        expect(Array.from(root.querySelectorAll('.st-run')).map((e) => /** @type {HTMLElement} */ (e).dataset.run)).toEqual(['big', 'pinned_run', 'small']);
        expect(root.textContent).toContain('free on the drive of the captures: 5.0 GB');
        expect(root.textContent).toContain('below the warning threshold of 20 GB');
        expect(root.querySelectorAll('.st-run[data-run="big"] .st-seg').length).toBe(5);
        const pinnedRow = /** @type {HTMLElement} */ (root.querySelector('.st-run[data-run="pinned_run"]'));
        expect(button(pinnedRow, 'Move to trash').disabled).toBe(true);
        expect(button(pinnedRow, 'Slim').disabled).toBe(true);
        expect(button(pinnedRow, 'Unpin').disabled).toBe(false);
        expect(root.textContent).toContain('/cache/objects');
        expect(root.textContent).toContain('never deleted here');
        expect(root.querySelector('script, iframe')).toBeNull();
        expect(posts.filter((p) => !p.endsWith('/scan'))).toEqual([]);
      });
    });

    it('Move to trash posts the run id; Empty trash asks first, names count and size, and posts the exact token only after the confirm button', async () => {
      /** @type {Array<[string, string]>} */ const posts = [];
      await withTab((u, o) => {
        if (o && o.method === 'POST') {
          posts.push([u, o.body || '']);
          if (u.endsWith('/empty_trash')) return jsonRes(JSON.parse(o.body).confirm ? { deleted: true, count: 1, bytes: 4000, failed: [] } : { deleted: false, count: 1, bytes: 4000, complete: true, token: 'tok1', items: [{ trash_id: 'old__20260101T000000', run_id: 'old', bytes: 4000 }] });
          return jsonRes({});
        }
        return jsonRes(DOC);
      }, async (root) => {
        await wait(() => root.querySelectorAll('.st-run').length === 3);
        posts.length = 0;
        button(/** @type {Element} */ (root.querySelector('.st-run[data-run="big"]')), 'Move to trash').click();
        await wait(() => posts.length > 0);
        expect(posts[0]).toEqual(['/api/x/storage/trash', '{"run_id":"big"}']);
        posts.length = 0;
        button(root, 'Empty trash').click();
        await wait(() => !!root.querySelector('dialog[open]'));
        const dlg = /** @type {HTMLDialogElement} */ (root.querySelector('dialog'));
        expect(dlg.textContent).toContain('Permanently delete 1 trashed capture (4.0 KB): old');
        expect(dlg.textContent).toContain('cannot be undone');
        expect(posts.map((p) => p[1])).toEqual(['{}']);                      // only the preview so far
        button(dlg, 'Cancel').click();
        expect(posts.length).toBe(1);
        button(root, 'Empty trash').click();
        await wait(() => !!root.querySelector('dialog[open]'));
        button(/** @type {Element} */ (root.querySelector('dialog')), 'Delete 1 for good').click();
        await wait(() => posts.some((p) => p[1].includes('confirm')));
        expect(posts.find((p) => p[1].includes('confirm'))).toEqual(['/api/x/storage/empty_trash', '{"confirm":"tok1","ids":["old__20260101T000000"]}']);
      });
    });

    it('results of nights in the trash get their own card; they are deleted only after the confirmation, with the token of the preview', async () => {
      const item = { trash_id: '2026_12_31_185800__20270101T080000', run: 'n1', folder: '/results/2026_12_31_185800', bytes: 4000, complete: true, trashed: '2027-01-01T08:00:00Z' };
      /** @type {Array<[string, string]>} */ const posts = [];
      await withTab((u, o) => {
        if (!u.includes('/night_')) return jsonRes(DOC);
        if (!o || o.method !== 'POST') return jsonRes({ items: [item], count: 1, bytes: 4000 });
        posts.push([u, o.body]);
        return jsonRes(JSON.parse(o.body).confirm ? { deleted: 1, bytes: 4000, failed: [] } : { items: [item], count: 1, bytes: 4000, complete: true, token: 'tok2' });
      }, async (root) => {
        await wait(() => (root.textContent || '').includes('Trash: results of nights'));
        expect(root.textContent).toContain('2026_12_31_185800');
        button(root, 'Delete for good').click();
        await wait(() => !!root.querySelector('dialog[open]'));
        const dlg = /** @type {Element} */ (root.querySelector('dialog'));
        expect(dlg.textContent).toContain('results of 1 overnight run (4.0 KB): 2026_12_31_185800');
        expect(posts.map((p) => p[1])).toEqual(['{}']);
        button(dlg, 'Delete 1 for good').click();
        await wait(() => posts.length > 1);
        expect(posts[1]).toEqual(['/api/x/launcher/night_trash_empty', '{"confirm":"tok2"}']);
        await wait(() => !root.querySelector('dialog[open]'));
      });
    });

    it('a backend refusal is shown, not swallowed, and the tab says when the add-on is switched off', async () => {
      await withTab(() => jsonRes({ error: { code: 'not_found', message: 'storage is switched off (setting storage.enabled)' } }, 404), async (root) => {
        await wait(() => (root.textContent || '').includes('switched off'));
        expect(root.textContent).toContain('storage is switched off');
        expect(root.querySelector('.st-run')).toBeNull();
      });
    });
  });
}
