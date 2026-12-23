// @ts-check
/** Software Update (js/tabs/update_logic.js): top-bar badge and page headline. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const U = await import(base + 'js/tabs/update_logic.js');
  const st = (/** @type {any} */ o) => ({ available: true, behind: 0, running: { stale: false }, head: 'abc1234', branch: 'main', upstream: 'origin/main', ...o });

  describe('update.badge', () => {
    it('shows new commits, then the restart, else nothing', () => {
      expect(U.badgeState(st({ behind: 3 })).text).toBe('Update · 3');
      expect(U.badgeState(st({ running: { stale: true } })).kind).toBe('restart');
      expect(U.badgeState(st({})).show).toBe(false);
      expect(U.badgeState(null).show).toBe(false);
      expect(U.badgeState({ available: false }).show).toBe(false);
    });
  });

  describe('update.oldserver', () => {
    it('recognises a server that predates Software Update', () => {
      expect(U.isOldServer({ status: 404, message: "no extension 'update' (available: [...])" })).toBe(true);
      expect(U.isOldServer({ status: 500, message: 'boom' })).toBe(false);
      expect(U.isOldServer(null)).toBe(false);
      expect(U.headline({ available: false, old_server: true }).title).toBe('Restart the workbench once');
    });
  });

  describe('update.headline', () => {
    it('follows the state of the checkout and of a running update', () => {
      expect(U.headline(st({})).state).toBe('current');
      expect(U.headline(st({ behind: 1 })).title).toBe('1 update available');
      expect(U.headline(st({ behind: 2 })).title).toBe('2 updates available');
      expect(U.headline(st({ running: { stale: true } })).state).toBe('restart');
      const failed = { done: true, exit: 2 };
      expect(U.headline(st({ running: { stale: true } }), failed).state).toBe('restart');        // the code is new: restarting is the way on
      expect(U.headline(st({ behind: 3 }), failed).state).toBe('failed');
      expect(U.headline(st({ behind: 2 }), { running: true }).state).toBe('running');
      expect(U.headline(st({ behind: 2 }), { done: true, exit: 2 }).state).toBe('failed');
      expect(U.headline({ available: false, reason: 'no git' }).sub).toBe('no git');
    });
    it('reads times, subjects and local changes', () => {
      const now = Date.parse('2026-12-05T12:00:00Z');
      expect(U.ago('2026-12-05T11:57:00Z', now)).toBe('3 min ago');
      expect(U.ago(now / 1000 - 30, now)).toBe('just now');
      expect(U.ago('2026-12-04T11:00:00Z', now)).toBe('yesterday');
      expect(U.ago(null, now)).toBe('never');
      expect(U.shortSubject('x'.repeat(200)).length).toBe(108);
      const c = U.localChanges([' M commands/env.local.sh', 'A  new.py', '?? x']);
      expect(c[0].path).toBe('commands/env.local.sh');
      expect(c[0].what).toBe('changed');
      expect(c[1].what).toBe('added');
    });
  });
}
