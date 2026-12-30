// @ts-check
/** The Debug page (tabs/ext/debug_runs.js): which commands it lists, one click, the answer of this start only, an error in words. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const D = await import(base + 'js/tabs/ext/debug_runs.js');
  const wait = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (/** @type {() => any} */ ok) => { for (let i = 0; i < 100 && !ok(); i++) await wait(10); expect(!!ok()).toBe(true); };
  const CATALOG = [{ id: 'why', group: 'Debug', title: 'Why did it fail?', goal: 'The reason', params: [{}] }, { id: 'old', group: 'Debug', hidden: true, title: 'x' }, { id: 'night', group: 'Evaluate', title: 'Overnight' }];

  /** @param {any} [o] */
  function page(o = {}) {
    const root = document.createElement('div'), states = /** @type {any} */ ({ debug_runs: o.state || {} }), went = /** @type {string[]} */ ([]), asked = /** @type {any[]} */ ([]);
    document.body.append(root);
    const other = { name: 'other_run', job: 'j0', status: 'failed', started: 1 };
    const live = { runs: [other], jobs: [{ job: 'j1', title: 'Why', status: 'running', started: 2 }] };
    const now = { list: live };
    const api = { catalog: async () => ({ commands: CATALOG }), start: async (/** @type {string} */ id, /** @type {any} */ v) => { asked.push([id, v]); return { job: 'j1', group: 7 }; },
      runs: async () => now.list, job: async () => ({ text: 'reading …' }), log: async (/** @type {string} */ name) => ({ text: `ERROR from ${name}\n` }), ...o.api };
    const ctx = /** @type {any} */ ({ client: { base: '', mode: 'api' }, tabState: (/** @type {string} */ id) => (states[id] ||= {}), navigate: (/** @type {string} */ t) => went.push(t) });
    const view = D.mount(root, ctx, api, 10);
    const button = (/** @type {string} */ t) => /** @type {HTMLButtonElement} */ ([...root.querySelectorAll('button')].find((b) => b.textContent === t));
    return { root, states, went, asked, button, now, other, end: () => { view.unmount(); root.remove(); } };
  }

  describe('debug page', () => {
    it('one card per command of the group; a click starts it and its own answer stands below', async () => {
      const p = page();
      await until(() => p.button('Start'));
      expect([...p.root.querySelectorAll('[data-command]')].map((x) => /** @type {HTMLElement} */ (x).dataset.command).join()).toBe('why');
      expect(/** @type {HTMLElement} */ (p.root.querySelector('pre')).hidden).toBe(true);        // nothing of an earlier run
      p.button('Start').click();
      await until(() => (p.root.querySelector('pre')?.textContent || '').includes('reading'));
      expect(p.asked).toEqual([['why', {}]]);
      expect(p.button('Running …').disabled).toBe(true);
      p.now.list = { runs: [p.other, { name: 'my_run', job: 'j1', status: 'done', started: 2, updated: 5 }], jobs: [] };
      await until(() => p.button('Start again'));
      expect(p.root.querySelector('pre')?.textContent).toBe('ERROR from my_run\n');
      expect(p.root.querySelector('.ll-err')).toBeTruthy();
      p.button('Open in Run Control').click();
      expect([p.states.launcher.run, p.went.join()].join()).toBe('my_run,launcher');
      p.end();
    });
    it('a start that is refused says why and can be tried again', async () => {
      const p = page({ api: { start: async () => { throw new Error('the server is read-only'); } } });
      await until(() => p.button('Start'));
      p.button('Start').click();
      await until(() => p.root.querySelector('[role=alert]'));
      expect(p.root.querySelector('[role=alert]')?.textContent).toBe('Not started: the server is read-only');
      expect(p.button('Start').disabled).toBe(false);
      p.end();
    });
    it('coming back shows the answer again; a deleted run is said, not an error', async () => {
      const p = page({ state: { started: { why: 'my_run' } }, api: { runs: async () => ({ runs: [{ name: 'my_run', status: 'done', started: 2, updated: 5 }], jobs: [] }) } });
      await until(() => (p.root.querySelector('pre')?.textContent || '').includes('my_run'));
      p.end();
      const gone = page({ state: { started: { why: 'my_run' } }, api: { log: async () => { throw Object.assign(new Error('no'), { status: 404 }); } } });
      await until(() => (gone.root.textContent || '').includes('not kept any more'));
      expect(gone.button('Start').disabled).toBe(false);
      gone.end();
    });
  });
}
