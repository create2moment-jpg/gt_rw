// @ts-check
/** The button that hides the side panel (components/navFold.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const { navFold } = await import(`${base}js/components/navFold.js`);
  describe('navFold', () => {
    it('hides and shows the side panel by click and by Ctrl+B, says which, and remembers it', () => {
      /** @type {Record<string, string>} */ const kept = {};
      const storage = { getItem: (/** @type {string} */ k) => kept[k] ?? null, setItem: (/** @type {string} */ k, /** @type {string} */ v) => { kept[k] = v; } };
      const root = document.createElement('div');
      const a = navFold({ root, storage });
      expect(`${root.dataset.nav}|${a.button.getAttribute('aria-expanded')}|${a.button.title}`).toBe('undefined|true|Hide the side panel (Ctrl+B)');
      a.button.click();
      expect(`${root.dataset.nav}|${a.button.getAttribute('aria-expanded')}|${a.button.title}`).toBe('hidden|false|Show the side panel (Ctrl+B)');
      a.dispose();
      const again = document.createElement('div');
      const b = navFold({ root: again, storage });
      expect(again.dataset.nav).toBe('hidden');
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'b' }));   // the bookmark key is another one
      expect(again.dataset.nav).toBe('hidden');
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'b', ctrlKey: true }));
      expect(again.dataset.nav).toBe(undefined);
      b.dispose();
      const c = navFold({ root: document.createElement('div'), storage: { getItem() { throw new Error('private'); }, setItem() { throw new Error('private'); } } });
      c.toggle();
      expect(c.button.getAttribute('aria-expanded')).toBe('false');
      c.dispose();
    });
  });
}
