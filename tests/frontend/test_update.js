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

  describe('update.restart', () => {
    it('follows an update by itself only when it went through and brought something', () => {
      const stale = st({ running: { stale: true } });
      expect(U.restartsNow(stale, 0, true, 'abc1234')).toBe(true);
      expect(U.restartsNow(st({ head: 'new' }), 0, true, 'abc1234')).toBe(true);      // only page files changed
      expect(U.restartsNow(st({}), 0, true, 'abc1234')).toBe(false);                   // nothing new came
      expect([U.restartsNow(stale, 2, true, 'a'), U.restartsNow(stale, 0, false, 'a'), U.restartsNow(null, 0, true, 'a')].join()).toBe('false,false,false');
    });
    it('the choice is remembered, and the page says once what happened', () => {
      const m = new Map(), box = /** @type {any} */ ({ getItem: (/** @type {string} */ k) => m.get(k) ?? null, setItem: (/** @type {string} */ k, /** @type {string} */ v) => m.set(k, v), removeItem: (/** @type {string} */ k) => m.delete(k) });
      expect(U.autoRestart(box)).toBe(true);
      U.setAutoRestart(false, box);
      expect(U.autoRestart(box)).toBe(false);
      U.noteRestart('v5.1', box);
      expect(U.restartedText(st({ version: 'v5.2' }), box)).toBe('Workbench updated from v5.1 to v5.2 and restarted');
      expect(U.restartedText(st({ version: 'v5.2' }), box)).toBe('');
    });
  });

  describe('update.isBack', () => {
    const server = (/** @type {Record<string, any>} */ o) => async (/** @type {any} */ url, /** @type {any} */ init) => {
      if (o.hangs === url) return new Promise((_, no) => init.signal.addEventListener('abort', () => no(new Error('timeout'))));
      return { ok: o.missing !== url, json: async () => ({ code: { started: o.started ?? 2 } }), text: async () => '' };
    };
    it('only when the new server answers and sends the page; a silent one is not waited for without end', async () => {
      expect(await U.isBack(1, server({}), 50)).toBe(true);
      expect(await U.isBack(2, server({}), 50)).toBe(false);                                  // still the old one
      expect(await U.isBack(1, server({ hangs: '/api/health' }), 50)).toBe(false);
      expect(await U.isBack(1, server({ hangs: '/static/css/base.css' }), 50)).toBe(false);
      expect(await U.isBack(1, server({ missing: '/static/js/main.js' }), 50)).toBe(false);
    });
  });

  describe('update.page', () => {
    it('one click updates, restarts and reloads; a version that does not start leaves the workbench as it is', async () => {
      const P = await import(base + 'js/tabs/settings_update.js'), calls = /** @type {string[]} */ ([]), pane = document.createElement('div'), keep = localStorage.getItem('gtwb.update.restart');
      let refuse = true, updated = false, reloads = 0;
      const ctx = { client: { _send: async (/** @type {string} */ method, /** @type {string} */ path) => {
        calls.push(`${method} ${path.split('?')[0].split('/').pop()}`);
        if (path.includes('/status')) return st({ can_update: true, behind: updated ? 0 : 2, head: updated ? 'new' : 'old', running: { stale: updated, started: -1, running_version: 'v5.1' } });
        if (path.includes('/run')) { updated = true; return { job: 'j1' }; }
        if (path.includes('/job')) return { text: 'done', exit_code: 0 };
        if (refuse) throw new Error('Not restarted: the version on disk does not start');
        return { restarting: true };
      } } };
      const draw = () => { pane.replaceChildren(); P.renderUpdate(pane, ctx, draw); };
      const until = async (/** @type {() => any} */ ok) => { for (let i = 0; i < 300 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); expect(!!ok()).toBe(true); };
      const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...pane.querySelectorAll('button')].find((b) => b.textContent === t));
      const old = { ...P._state, job: null, st: null, err: null }, real = P.page.reload;
      Object.assign(P._state, old);
      P.page.reload = () => { reloads++; };
      try {
        localStorage.removeItem('gtwb.update.restart');
        draw();
        await until(() => button('Update and restart'));
        button('Update and restart').click();
        await until(() => (pane.textContent || '').includes('does not start'));
        expect(reloads).toBe(0);
        refuse = false;
        button('Restart workbench').click();                                                  // can be tried again
        await until(() => (pane.textContent || '').includes('Restarting…'));
        await until(() => reloads);
        expect(calls.filter((c) => c.startsWith('POST')).join()).toBe('POST run,POST restart,POST restart');
      } finally {
        P.page.reload = real;
        Object.assign(P._state, { st: null, job: null, err: null, restarting: false });
        sessionStorage.removeItem('gtwb.update.from');
        if (keep === null) localStorage.removeItem('gtwb.update.restart'); else localStorage.setItem('gtwb.update.restart', keep);
      }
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
