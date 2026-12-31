// @ts-check
/** The overnight runs of the run menu in the top bar (js/tabs/ext/night_menu.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/tabs/ext/night_menu.js');
  const night = (/** @type {string} */ name, /** @type {number} */ started, /** @type {any} */ o = {}) => ({ name, command: 'overnight', status: 'ok', exit_code: 0, started, ...o,
    facts: { mode: 'night', store: `/s_${name}`, data: '/d', split: 'TEST', run: 'night', config: 'config_a', ...(o.facts || {}) } });
  const names = (/** @type {any[]} */ rows) => M.nightList(rows).map((/** @type {any} */ e) => e.name).join();
  const ctx = /** @type {any} */ ({ client: { base: '' } });

  describe('night menu', () => {
    it('finished nights, newest first; not Tune, a running or a stopped one, or another command', () => {
      expect(names([night('a', 1), night('b', 3, { status: 'failed', exit_code: 1 }), night('c', 4, { facts: { mode: 'tune' } }), night('d', 5, { status: 'running', exit_code: null }),
        night('e', 6, { status: 'stopped', exit_code: null }), { name: 'x', command: 'capture', status: 'ok', started: 9 }])).toBe('b,a');
    });
    it('a night that was continued is one entry: the last start', () => {
      expect(names([night('a', 1, { facts: { store: '/s' } }), night('b', 2, { facts: { store: '/s' } })])).toBe('b');
    });
    it('says when and which config, and marks a rehearsal; all of them, not the newest eight', () => {
      const [e] = M.nightList([night('a', 1000, { facts: { mode: 'rehearse' } })]);
      expect(`${e.started}|${e.config}|${e.rehearsal}|${e.use.store}`).toBe('1000|config_a|true|/s_a_rehearsal');
      expect(M.nightList(Array.from({ length: 30 }, (_, i) => night(`n${i}`, i + 1))).length).toBe(30);
    });
    it('draws the menu only when the list changed; no Run Control = an empty list', async () => {
      let drawn = 0, rows = [night('a', 1)], broken = false;
      const api = { runs: async () => { if (broken) throw new Error('404'); return { runs: rows }; }, log: async () => ({ text: '' }) };
      const menu = M.createNightMenu(ctx, () => { drawn += 1; }, /** @type {any} */ (api));
      await menu.refresh(); await menu.refresh();
      expect(`${drawn}|${menu.list().length}|${menu.infos()}`).toBe('1|1|null');
      broken = true;
      await menu.refresh();
      expect(`${drawn}|${menu.list().length}`).toBe('2|0');
    });
    it('reads what each night evaluated and what is in the trash; a backend without these routes gives a list without them', async () => {
      let drawn = 0, status = 200;
      const info = { a: { folder: '/r/2026_12_30_220000', recordings: 120, evaluated: 118, can_delete: true, why: '' } };
      const api = { runs: async () => ({ runs: [night('a', 1)] }), log: async () => ({ text: '' }),
        nights: async () => { if (status !== 200) throw Object.assign(new Error('no route'), { status }); return { nights: info }; },
        nightTrashList: async () => ({ items: [{ trash_id: 't', run: 'z', folder: '/r/2026_12_29_220000' }] }) };
      const menu = M.createNightMenu(ctx, () => { drawn += 1; }, /** @type {any} */ (api));
      await menu.refresh();
      expect(`${drawn}|${menu.infos().a.evaluated}|${menu.trashed().join()}`).toBe('1|118|/r/2026_12_29_220000');
      info.a.evaluated = 120;                    // the numbers changed: drawn again
      await menu.refresh();
      expect(drawn).toBe(2);
      status = 404;
      await menu.refresh();
      expect(`${drawn}|${menu.list().length}|${menu.infos()}|${menu.trashed().length}`).toBe('3|1|null|0');
    });
  });
}
