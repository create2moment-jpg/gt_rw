// @ts-check
/** The full text of a shortened path on hover and focus (js/components/fullText.js), where Run Control uses it, and its Stop (launcher_logic.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const F = await import(base + 'js/components/fullText.js');
  const L = await import(base + 'js/tabs/ext/launcher_logic.js');
  const CARD = await import(base + 'js/tabs/ext/launcher_card.js');
  const LONG = `/data/${'a_long_folder_name/'.repeat(10)}last.ckpt`;   // about 200 characters
  const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
  const box = () => /** @type {HTMLElement | null} */ (document.querySelector('.full-text:not([hidden])'));
  /** @param {(host: HTMLElement) => Promise<void> | void} fn */
  const onPage = async (fn) => {
    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;left:0;top:0;width:260px';
    document.body.append(host);
    const off = F.attachFullText(host);
    try { await fn(host); } finally { off(); host.remove(); }
    expect(document.querySelector('.full-text')).toBe(null);
  };
  /** @param {string} value */
  const input = (value) => { const i = document.createElement('input'); i.type = 'text'; i.value = value; i.dataset.fullValue = ''; i.style.width = '200px'; return i; };

  describe('full text', () => {
    it('a path of 200 characters is shown in full on hover and goes away', () => onPage(async (host) => {
      expect(LONG.length > 190).toBe(true);
      const i = input(LONG);
      host.append(i);
      i.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
      await wait(350);
      expect(box() && box().textContent).toBe(LONG);
      expect(i.getAttribute('aria-describedby')).toBe(box().id);
      i.dispatchEvent(new MouseEvent('mouseout', { bubbles: true, relatedTarget: document.body }));
      await wait(250);
      expect(box()).toBe(null);
      expect(i.hasAttribute('aria-describedby')).toBe(false);
    }));
    it('the pointer may go onto the box; Esc hides it', () => onPage(async (host) => {
      const i = input(LONG);
      host.append(i);
      i.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
      await wait(350);
      i.dispatchEvent(new MouseEvent('mouseout', { bubbles: true, relatedTarget: box() }));
      await wait(250);
      expect(!!box()).toBe(true);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
      expect(box()).toBe(null);
    }));
    it('what fits says nothing', () => onPage(async (host) => {
      const i = input('/m/a');
      host.append(i);
      i.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
      await wait(350);
      expect(box()).toBe(null);
      const s = document.createElement('span');
      s.textContent = 'same'; s.dataset.full = 'same';
      host.append(s);
      expect(F.fullTextOf(s)).toBe('');
    }));
    it('a closed line of the run card gives its full path, not its short one', () => onPage((host) => {
      const el = CARD.line({ cmdId: 'x', key: 'checkpoint', label: 'Checkpoint', open: false, onToggle: () => {}, says: () => ({ text: 'a/last.ckpt', title: LONG, warn: '' }) }, {});
      host.append(el);
      expect(F.fullTextOf(el.querySelector('.lc-fold-sum'))).toBe(LONG);
    }));
  });

  describe('stop a run', () => {
    it('live runs with a group, never the workbench itself or a finished one', () => {
      const r = [{ name: 'a', group: 5, status: 'running' }, { name: 'b', group: 6, status: 'ok' }, { name: 'c', group: 7, status: 'running', is_workbench: true }, { name: 'd', status: 'running' }, { name: 'e', group: 8, status: 'stopping' }];
      expect(L.stoppable(r).map((/** @type {any} */ x) => x.name).join()).toBe('a,e');
      expect(L.stoppable(/** @type {any} */ (null)).length).toBe(0);
    });
    it('says what is kept, only where that is true', () => {
      expect(L.stopQuestion({ command: 'overnight', title: 'Overnight' }, 20)).toContain('Finished parts are kept');
      expect(L.stopQuestion({ command: 'eval_capture', title: 'Export' }, 20).includes('Finished parts are kept')).toBe(false);
    });
  });
}
