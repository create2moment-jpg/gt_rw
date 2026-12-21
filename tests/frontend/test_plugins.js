// @ts-check
/** Plugins and the tab table (tabs/plugins.js): switched-off built-ins leave it, plugin tabs join it, nothing else changes. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const P = await import(base + 'js/tabs/plugins.js');
  const R = await import(base + 'js/tabs/registry.js');
  const { parseHash } = await import(base + 'js/core/router.js');
  const fresh = () => ({ tabs: R.TABS.slice(), ids: R.TAB_IDS.slice(), off: new Map() });
  const TAB = { id: 'demo', label: 'Demo tab', section: 'debug', module: 'tab.js', title: '', needs: ['temporal_memory'] };
  /** @param {any} [o] */
  const ext = (o = {}) => ({ id: 'app.demo', origin: 'local', state: 'active', usable: true, tabs: [TAB], ...o });
  /** @param {any} [o] */
  const aeb = (o = {}) => ({ id: 'app.aeb', origin: 'builtin', state: 'disabled', usable: false, tabs: [{ id: 'aeb' }], ...o });

  describe('plugins', () => {
    it('a missing, empty or malformed listing changes nothing', () => {
      for (const doc of [null, undefined, {}, { plugins: null }, { plugins: [null, 3, {}, { tabs: 'x' }, { origin: 'builtin', state: 'disabled', tabs: [null] }, { origin: 'builtin', state: 'disabled', tabs: [{}] }] }]) {
        const s = fresh();
        expect(P.applyPlugins(doc, s)).toEqual({ added: [], removed: [] });
        expect(s.ids).toEqual(R.TAB_IDS);
      }
    });

    it('a switched-off built-in plugin loses its tab; an active or broken one keeps it', () => {
      const s = fresh();
      expect(P.applyPlugins({ plugins: [aeb()] }, s).removed).toEqual(['aeb']);
      expect(s.ids.includes('aeb')).toBe(false);
      expect(s.ids.length).toBe(R.TAB_IDS.length - 1);
      expect(s.off.get('aeb')).toBe('app.aeb');
      for (const state of ['active', 'error']) {
        const k = fresh();
        P.applyPlugins({ plugins: [aeb({ state })] }, k);
        expect(k.ids.includes('aeb')).toBe(true);
      }
    });

    it('the URL of a switched-off tab stays on that tab, so its card is shown', () => {
      const s = fresh();
      P.applyPlugins({ plugins: [aeb()] }, s);
      expect(parseHash('#/aeb?run=r1', P.routableTabs(s.ids, s.off), 'overview').tab).toBe('aeb');
      expect(parseHash('#/nope', P.routableTabs(s.ids, s.off), 'overview').tab).toBe('overview');
      expect(s.ids.includes('aeb')).toBe(false);
    });

    it('a plugin tab is added with its needs and loads from the route of its plugin', () => {
      const s = fresh();
      expect(P.applyPlugins({ plugins: [ext()] }, s).added).toEqual(['demo']);
      const t = s.tabs[s.tabs.length - 1];
      expect([t.id, t.section, t.label, t.short, t.key]).toEqual(['demo', 'debug', 'Demo tab', 'DE', '']);
      expect(t.needs).toEqual(['temporal_memory']);
      expect(s.ids[s.ids.length - 1]).toBe('demo');
      expect(P.pluginUrl('app.demo', 'sub/tab.js')).toBe('/plugins/app.demo/static/sub/tab.js');
    });

    it('plugin tabs that are unusable, taken or not allowed are ignored', () => {
      const bad = [ext({ usable: false }), ext({ tabs: [{ ...TAB, id: 'overview' }] }), ext({ tabs: [{ ...TAB, section: 'nowhere' }] }),
        ext({ id: '../x' }), ext({ tabs: [{ ...TAB, module: '../tab.js' }] }), ext({ tabs: [{ ...TAB, module: 'https://example.org/x.js' }] }),
        ext({ tabs: [{ ...TAB, module: '//example.org/x.js' }] }), ext({ tabs: [{ ...TAB, id: 'a"b' }] }), ext({ tabs: [{ id: 'demo' }] })];
      for (const p of bad) {
        const s = fresh();
        expect(P.applyPlugins({ plugins: [p] }, s).added).toEqual([]);
        expect(s.ids).toEqual(R.TAB_IDS);
      }
      const s = fresh();
      expect(P.applyPlugins({ plugins: [ext()] }, { ...s, external: false }).added).toEqual([]);
    });

    it('a plugin cannot take the id of a switched-off tab', () => {
      const s = fresh();
      expect(P.applyPlugins({ plugins: [aeb(), ext({ tabs: [{ ...TAB, id: 'aeb' }] })] }, s)).toEqual({ added: [], removed: ['aeb'] });
    });

    it('the card of a switched-off tab names the plugin and opens Solution', () => {
      let opened = 0;
      const el = P.offCard('app.aeb', () => { opened += 1; });
      expect((el.textContent || '').includes('app.aeb')).toBe(true);
      /** @type {HTMLButtonElement} */ (el.querySelector('button')).click();
      expect(opened).toBe(1);
    });

    it('the running backend lists a plugin for every tab', async () => {
      const doc = await (await fetch('/api/plugins')).json();
      const owned = doc.plugins.filter((/** @type {any} */ p) => p.origin === 'builtin' || p.origin === 'workspace').flatMap((/** @type {any} */ p) => p.tabs.map((/** @type {any} */ t) => t.id));
      for (const id of R.TAB_IDS) expect(owned.includes(id)).toBe(true);
    });
  });
}
