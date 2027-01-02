// @ts-check
/** The versions of the data in the card "Results store": the line, the note at a result, "What changed" on request, and nothing for one version. */
import { describe, it, expect } from './runner.js';

const V = [
  { id: 'n2', ids: ['n2', 'n1'], dataset: 'my_set', number: 2, split: 'test', created_utc: '2026-12-24T10:00:00+00:00', sequences: 340, labels: 9 },
  { id: 'o1', ids: ['o1'], dataset: 'my_set', number: 1, split: 'test', created_utc: '2026-12-23T10:00:00+00:00', sequences: 1, labels: null },
];

/** @param {string} base */
export async function register(base) {
  const L = await import(base + 'js/tabs/ext/dataset_versions_logic.js');
  const S = await import(base + 'js/tabs/ext/storage_results.js');

  describe('versions of the data: words', () => {
    it('one line for two versions, none for one', () => {
      expect(L.versionsLine(V)).toBe('Versions of the data: 2. Newest: my_set version 2, built 2026-12-24, 340 sequences. Before: my_set version 1, built 2026-12-23, 1 sequence.');
      expect([L.versionsLine([V[0]]), L.versionsLine([]), L.versionsLine(null)]).toEqual(['', '', '']);
      expect(L.versionText({ ...V[0], number: null, created_utc: null })).toBe('my_set, 340 sequences');
    });
    it('only a result of other data says so', () => {
      expect([L.olderText(V, 'n1'), L.olderText(V, 'n2'), L.olderText(V, null), L.olderText([V[0]], 'x')]).toEqual(['', '', '', '']);
      expect(L.olderText(V, 'o1')).toBe('its scores belong to older data: my_set version 1, built 2026-12-23, 1 sequence');
      expect(L.olderText(V, 'gone')).toBe('');                    // not known: nothing is claimed
    });
    it('says when the scene facts in use are not the newest version', () => {
      expect(L.inUseText(V, 'o1')).toBe('In use here: my_set version 1, built 2026-12-23, 1 sequence, not the newest.');
      expect([L.inUseText(V, 'n1'), L.inUseText(V, 'gone'), L.inUseText(V, null), L.inUseText(null, 'o1')]).toEqual(['', '', '', '']);
    });
    it('keeps the order of the module: version 1 built last is still "before"', () => {
      const late = { ...V[1], created_utc: '2026-12-30T10:00:00+00:00' };
      expect(L.versionsLine([V[0], late])).toContain('Newest: my_set version 2, built 2026-12-24, 340 sequences. Before: my_set version 1, built 2026-12-30');
    });
    it('another split or name is no older version; the split is shown when there are several', () => {
      const val = { ...V[0], id: 'x', ids: ['x'], split: 'val' };
      expect(L.versionsLine([val, V[1]])).toBe('');
      expect([L.olderText([val, V[1]], 'o1'), L.olderText([{ ...V[0], dataset: 'other' }, V[1]], 'o1')]).toEqual(['', '']);
      expect(L.versionsLine([val, ...V])).toBe('Versions of the data: 2. Newest: my_set version 2, split test, built 2026-12-24, 340 sequences. Before: my_set version 1, split test, built 2026-12-23, 1 sequence.');
      expect(L.olderText([val, ...V], 'o1')).toContain('version 1, split test');
    });
  });

  describe('versions of the data: the card', () => {
    const model = { id: 'A', run_id: 'rA', model_key: 'k', name: 'Model A', role: '', about: '', slot: 0, line: 'solid', state: 'not_matched', note: null, n_recordings: 1, imported: 1, waiting: 1, matched_version: 'o1', bytes: 1,
      matching_bytes: 0, distances: [], release_limit: null, release_limit_per_class: false, limits: {}, meta: {} };
    const cat = { version: 1, dataset_version: 'n2', words: 'none', recordings: [], models: [model],
      store: { name: 's', path: '/s', rehearsal: false, changed_utc: null, dataset_folder: true, bytes: { boxes: 1, matching: 0 }, facts: { id: 'n2', created_utc: null, dataset_name: 'd', recordings: 1, frames: 1, bytes: 1, complete: true } } };
    const WORDS = ['Sequences: 1 new.', 'Car: 2 moved'];
    /** @param {any[]} versions @param {(host: HTMLElement, urls: string[]) => Promise<void>} body @param {{words?: string[], used?: string}} [o] */
    async function withCard(versions, body, { words = WORDS, used = 'n2' } = {}) {
      const host = document.createElement('div');
      document.body.append(host);
      /** @type {string[]} */ const urls = [];
      const fetchImpl = /** @type {any} */ (async (/** @type {string} */ u) => {
        urls.push(u);
        const doc = u.endsWith('/catalogue') ? { ...cat, dataset_version: used } : u.endsWith('/versions') ? { versions } : u.endsWith('/changes') ? { changes: { words } } : { state: 'idle' };
        return { ok: true, status: 200, statusText: '', text: async () => JSON.stringify(doc), json: async () => doc };
      });
      const ctx = /** @type {any} */ ({ client: { base: '' }, tabState: () => ({}), bus: { emit() {} }, navigate() {} });
      const card = S.mountResultsStore(host, { ctx, scan: () => null, rescan: () => {}, fetchImpl });
      await until(() => urls.some((u) => u.endsWith('/versions')) && (host.textContent || '').includes('Model A'));
      await new Promise((r) => setTimeout(r, 30));
      try { await body(host, urls); } finally { card.destroy(); host.remove(); }
    }
    const until = async (/** @type {() => boolean} */ ok) => { for (let i = 0; i < 100 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); };

    it('the line, the note and what changed on request', async () => {
      await withCard(V, async (host, urls) => {
        expect(host.textContent).toContain('Versions of the data: 2');
        expect(host.textContent).toContain('its scores belong to older data: my_set version 1');
        expect(urls.some((u) => u.endsWith('/changes'))).toBe(false);
        /** @type {HTMLButtonElement} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'What changed')).click();
        await until(() => (host.textContent || '').includes('2 moved'));
        expect(host.textContent).toContain('Car: 2 moved');
      });
    });
    it('what was not compared stands on the page, and which version is in use', async () => {
      const words = ['Sequences: 0 new, 0 gone, 1 changed, 0 the same, 3 with the same labels (sensor data not compared), 1 not compared.', 'Frames: 12 gone with 30 labels. Their labels are counted only here.',
        '1 sequence not compared, other frame times: no frame has the same time in both versions.'];
      await withCard(V, async (host) => {
        expect(host.textContent).toContain('In use here: my_set version 1');
        /** @type {HTMLButtonElement} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'What changed')).click();
        await until(() => (host.textContent || '').includes('other frame times'));
        expect([...host.querySelectorAll('[role=status] > div')].map((d) => d.textContent)).toEqual(words);
      }, { words, used: 'o1' });
    });
    it('one press uses the newest version, and it is offered only where that is possible', async () => {
      expect([L.newerVersion(V, 'o1'), L.newerVersion(V, 'n1'), L.newerVersion(V, 'gone'), L.newerVersion(null, 'o1')]).toEqual([V[0], null, null, null]);
      const find = (/** @type {HTMLElement} */ host) => /** @type {HTMLButtonElement | undefined} */ ([...host.querySelectorAll('button')].find((b) => b.textContent === 'Use version 2'));
      await withCard(V, async (host, urls) => {
        /** @type {HTMLButtonElement} */ (find(host)).click();
        await until(() => urls.some((u) => u.endsWith('/versions/use')));
        expect(urls.filter((u) => u.endsWith('/versions/use')).length).toBe(1);
        await until(() => urls.filter((u) => u.endsWith('/catalogue')).length > 1);
      }, { used: 'o1' });
      await withCard(V, async (host) => { expect(find(host)).toBe(undefined); });
    });
    it('a store with one version shows nothing of it', async () => {
      await withCard([], async (host) => {
        expect(/Versions of the data|What changed|older data|In use here/.test(host.textContent || '')).toBe(false);
      });
    });
  });
}
