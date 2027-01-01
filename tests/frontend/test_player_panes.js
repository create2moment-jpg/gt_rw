// @ts-check
/** The dividers on the player's stage (js/tabs/ext/player_panes.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const { paneSizes, createPanes } = await import(base + 'js/tabs/ext/player_panes.js');
  const o = { width: 1408, height: 700, aspect: 1.6, stacked: true, sideWidth: 340 };

  describe('player panes: sizes', () => {
    it('nothing chosen: the facts have their width, the picture half of the height', () => {
      const s = paneSizes(o, {});
      expect(s.side).toBe(340);
      expect(s.cam).toBe(560);
      expect(s.row).toBe(350);
      expect(s.image).toBe(560);
    });
    it('a wider camera column stops at the height the 3D view leaves', () => {
      const s = paneSizes(o, { cam: 0.85, row: 0.5 });
      expect(s.cam).toBe(Math.round(0.85 * 1052));
      expect(s.row).toBe(350);
      expect(s.image).toBe(560);
    });
    it('several cameras take more of the height, until somebody moves the divider', () => {
      expect(paneSizes({ ...o, tall: true }, {}).row).toBeGreaterThan(paneSizes(o, {}).row);
      expect(paneSizes({ ...o, tall: true }, { cam: 0.5 }).cam).toBe(paneSizes(o, { cam: 0.5 }).cam);
    });
    it('one view: no 3D view under the camera, so no limit but the height', () => {
      expect(paneSizes({ ...o, aspect: 0.5, stacked: false }, { row: 0.2 }).row).toBe(640);
    });
    it('shares out of range are limited; without a camera there is no row', () => {
      expect(paneSizes(o, { side: 5 }).side).toBe(Math.round(0.6 * 1408));
      expect(paneSizes({ ...o, aspect: null }, {}).row).toBe(null);
      expect(paneSizes({ ...o, sideWidth: null }, { side: 0.3 }).side).toBe(null);
    });
  });

  describe('player panes: swap', () => {
    it('either button swaps the two views, the choice is kept and the next page starts with it', async () => {
      const { createSwap } = await import(base + 'js/tabs/ext/player_panes.js');
      const KEY = 'gtwb.player.swapped', before = localStorage.getItem(KEY);
      localStorage.removeItem(KEY);
      const make = (/** @type {() => void} */ changed) => {
        const main = document.createElement('div'), hosts = [document.createElement('div'), document.createElement('div')];
        createSwap({ main, hosts, changed });
        return { main, press: hosts.map((x) => /** @type {HTMLButtonElement} */ (x.querySelector('.view-swap-btn'))) };
      };
      try {
        let n = 0;
        const a = make(() => { n += 1; });
        expect(a.main.classList.contains('swapped')).toBe(false);
        a.press[0].click();
        expect(a.main.classList.contains('swapped')).toBe(true);
        expect(a.press[1].getAttribute('aria-pressed')).toBe('true');
        expect(make(() => {}).main.classList.contains('swapped')).toBe(true);
        a.press[1].click();
        expect(a.main.classList.contains('swapped')).toBe(false);
        expect(n).toBe(2);
      } finally {
        if (before === null) localStorage.removeItem(KEY); else localStorage.setItem(KEY, before);
      }
    });
  });

  describe('player panes: a divider', () => {
    it('drag sets the share and keeps it, a double-click forgets it', () => {
      const KEY = 'gtwb.player.panes', before = localStorage.getItem(KEY);
      localStorage.removeItem(KEY);
      let n = 0;
      const p = createPanes({ changed: () => { n += 1; } });
      const box = document.createElement('div');
      box.style.cssText = 'position:fixed;left:0;top:0;width:1000px;height:400px';
      const cam = document.createElement('div');
      cam.className = 'stage-cam';
      box.append(cam, p.cam, p.row);
      document.body.append(box);
      try {
        const at = (/** @type {string} */ t, /** @type {number} */ x) => p.cam.dispatchEvent(new PointerEvent(t, { pointerId: 7, clientX: x, clientY: 9, bubbles: true }));
        at('pointermove', 300);
        expect(n).toBe(0);
        at('pointerdown', 500);
        at('pointermove', 500);
        at('pointerup', 500);
        expect(p.shares.cam > 0.49 && p.shares.cam < 0.51).toBe(true);
        expect(JSON.parse(localStorage.getItem(KEY) || '{}').cam).toBe(p.shares.cam);
        p.cam.dispatchEvent(new MouseEvent('dblclick'));
        expect(p.shares.cam).toBe(undefined);
        expect(localStorage.getItem(KEY)).toBe('{}');
      } finally {
        box.remove();
        if (before === null) localStorage.removeItem(KEY); else localStorage.setItem(KEY, before);
      }
    });
  });
}
