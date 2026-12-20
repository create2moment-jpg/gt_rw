// @ts-check
/**
 * Gadgets (js/gadgets), the host with fake gadgets: error cards and isolation, pacing (debounce, one in flight while playing, abort of the older
 * update), paused while collapsed / maximised / released. The gadget modules and the camera dock: test_gadgets_modules.js. Pure rules: test_gadgets.js.
 */
import { describe, it, expect } from './runner.js';

const sleep = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} fn @param {number} [ms] */
async function until(fn, ms = 2000) {
  const t0 = Date.now();
  while (!fn()) {
    if (Date.now() - t0 > ms) throw new Error('timeout waiting for a condition');
    await sleep(10);
  }
}

export async function register(/** @type {string} */ base) {
  const HOST = await import(base + 'js/gadgets/host.js');
  const { createStore } = await import(base + 'js/core/store.js');
  const { createEmitter } = await import(base + 'js/core/events.js');


  /** @param {string[]} initial */
  function makeCtx(initial) {
    const store = createStore({ run: 'r', seq: 's', frame: 0, tab: 'queries' });
    const bus = createEmitter();
    /** @type {any[]} */ const toasts = [];
    /** @type {any[]} */ const rendered = [];
    bus.on('toast', (t) => toasts.push(t));
    bus.on('frame-rendered', (e) => rendered.push(e));
    let list = initial.slice();
    /** @type {Record<string, any>} */ const panels = {};
    /** @type {Record<string, number>} */ const splits = {};
    const lay = { enabled: true, gadgets: () => list.slice(), setGadgets: (/** @type {string[]} */ l) => { list = l.slice(); },
      panel: (/** @type {string} */ n, d = true) => (n in panels ? panels[n] : d), setPanel: (/** @type {string} */ n, v = true) => { panels[n] = v; },
      split: (/** @type {string} */ n, /** @type {number} */ d) => (n in splits ? splits[n] : d), setSplit: (/** @type {string} */ n, /** @type {number} */ v) => { splits[n] = v; } };
    const ctx = /** @type {any} */ ({ store, bus, navigate: () => {}, layout: () => lay, layoutManager: { onChange: () => () => {} } });
    return { ctx, store, toasts, rendered, lay, get list() { return list; }, panels, splits };
  }

  /**
   * A fake gadget definition. ``b``: mount / update behaviour; the counters are on the returned ``stat``.
   * @param {string} id @param {{mount?: () => void, update?: (snap: any, signal: AbortSignal, stat: any) => any, unmount?: () => void}} [b]
   */
  function fake(id, b = {}) {
    const stat = { mounted: 0, unmounted: 0, calls: 0, frames: /** @type {number[]} */ ([]), inflight: 0, maxInflight: 0, signals: /** @type {AbortSignal[]} */ ([]) };
    const def = { id, title: id, icon: '*', needs: /** @type {any[]} */ (['run', 'seq', 'frame']), defaultSize: /** @type {'s'} */ ('s'), load: async () => ({
      mount: (/** @type {HTMLElement} */ el) => {
        if (b.mount) b.mount();
        stat.mounted++;
        el.append(Object.assign(document.createElement('i'), { textContent: id }));
        return {
          async update(/** @type {any} */ snap, /** @type {AbortSignal} */ signal) {
            stat.calls++; stat.frames.push(snap.frame); stat.signals.push(signal);
            stat.inflight++; stat.maxInflight = Math.max(stat.maxInflight, stat.inflight);
            try { if (b.update) await b.update(snap, signal, stat); } finally { stat.inflight--; }
          },
          unmount() { stat.unmounted++; if (b.unmount) b.unmount(); },
        };
      } }) };
    return { def, stat };
  }

  /** Spy on console.error (the host reports the first failure of a gadget there). @returns {{errs: any[][], restore: () => void}} */
  function spyConsole() {
    const orig = console.error;
    /** @type {any[][]} */ const errs = [];
    console.error = (...a) => { errs.push(a); };
    return { errs, restore: () => { console.error = orig; } };
  }

  /**
   * @param {string[]} initial @param {Array<{def: any, stat: any}>} fakes
   * @param {string} [tabId] @param {{updateTimeoutMs?: number}} [hostOpts]
   */
  async function setup(initial, fakes, tabId = 'queries', hostOpts = {}) {
    const c = makeCtx(initial);
    const table = new Map(fakes.map((f) => [f.def.id, f.def]));
    const host = HOST.createGadgetHost(c.ctx, { lookup: (/** @type {string} */ id) => table.get(id), list: () => Array.from(table.values()), ...hostOpts });
    const workspace = document.createElement('div');
    document.body.append(workspace);
    const tabHost = host.wrap(workspace, tabId);
    const tabContent = document.createElement('p');
    tabContent.id = 'tab-content';
    tabContent.append(document.createElement('span'));
    tabHost.append(tabContent);
    const section = (/** @type {string} */ id) => /** @type {HTMLElement | null} */ (workspace.querySelector(`section[data-gadget="${id}"]`));
    const cleanup = () => { host.release(); workspace.remove(); document.documentElement.classList.remove('has-maximized'); };
    return { ...c, get list() { return c.list; }, host, workspace, tabHost, tabContent, section, cleanup };
  }

  /** @param {HTMLElement | null} sec @param {string} text */
  const cardButton = (sec, text) => /** @type {HTMLElement} */ (Array.from(/** @type {HTMLElement} */ (sec).querySelectorAll('.gad-err button')).find((b) => b.textContent === text));

  describe('gadgets host: rail, placement, tab untouched', () => {
    it('wraps the tab in a split with a rail; the tab mounts into the returned element and keeps its DOM', async () => {
      const a = fake('a');
      const t = await setup(['a:m'], [a]);
      try {
        expect(t.workspace.querySelector('.split-pane.gad-split')).toBeTruthy();
        expect(t.tabHost.parentElement?.classList.contains('gad-tab')).toBe(true);
        expect(t.tabHost.classList.contains('tab-host')).toBe(true);
        expect(t.workspace.querySelector('aside.gad-rail')).toBeTruthy();
        expect(document.getElementById('gadgets-css')).toBeTruthy();
        await until(() => a.stat.calls >= 1);
        expect((/** @type {HTMLElement} */ (t.section('a')?.querySelector('.gad-body'))).style.height).toBe('280px');
        expect(t.workspace.querySelector('.gad-count')?.textContent).toBe('gadgets (1)');
        expect(t.tabContent.isConnected).toBe(true);
        expect(t.tabContent.children.length).toBe(1);
      } finally { t.cleanup(); }
    });
    it('the header has title, S / M / L, up / down and remove as real buttons; they edit the placement', async () => {
      const a = fake('a'), b = fake('b');
      const t = await setup(['a:s', 'b:s'], [a, b]);
      try {
        const sec = /** @type {HTMLElement} */ (t.section('a'));
        const btns = Array.from(sec.querySelectorAll('header button'));
        expect(btns.length).toBe(6);
        expect(btns.every((x) => x.tagName === 'BUTTON' && !!x.getAttribute('aria-label'))).toBe(true);
        /** @param {string} re */ const byLabel = (re) => /** @type {HTMLElement} */ (btns.find((x) => new RegExp(re).test(x.getAttribute('aria-label') || '')));
        byLabel('height L').click();
        expect(t.list).toEqual(['a:l', 'b:s']);
        expect((/** @type {HTMLElement} */ (sec.querySelector('.gad-body'))).style.height).toBe('420px');
        byLabel('down').click();
        expect(t.list).toEqual(['b:s', 'a:l']);
        expect(Array.from(t.workspace.querySelectorAll('section.gad')).map((x) => /** @type {HTMLElement} */ (x).dataset.gadget)).toEqual(['b', 'a']);
        byLabel('^Remove').click();
        expect(t.list).toEqual(['b:s']);
        expect(t.section('a')).toBeNull();
        await until(() => a.stat.unmounted === 1);
      } finally { t.cleanup(); }
    });
    it('the "+ gadget" menu adds a gadget (default size) and expands the rail', async () => {
      const a = fake('a');
      const t = await setup([], [a]);
      try {
        expect(t.workspace.querySelector('.gad-split')?.classList.contains('gad-collapsed')).toBe(true);   // nothing placed: a thin strip
        t.host.openMenu();
        const item = /** @type {HTMLElement} */ (document.querySelector('.gad-menu .gad-menu-item'));
        expect(item).toBeTruthy();
        item.click();
        expect(t.list).toEqual(['a:s']);
        expect(document.querySelector('.gad-menu')).toBeNull();
        expect(t.workspace.querySelector('.gad-split')?.classList.contains('gad-collapsed')).toBe(false);
        await until(() => a.stat.calls >= 1);
      } finally { t.cleanup(); }
    });
    it('unknown ids are not shown or loaded, and the layout is not rewritten behind the user', async () => {
      const a = fake('a');
      const t = await setup(['zzz:m', 'a:s'], [a]);
      try {
        expect(t.workspace.querySelectorAll('section.gad').length).toBe(1);
        expect(t.list).toEqual(['zzz:m', 'a:s']);
      } finally { t.cleanup(); }
    });
    it('no rail without Layouts, on Settings, or when the host itself fails: the tab mounts as without gadgets', async () => {
      const ws = document.createElement('div');
      document.body.append(ws);
      try {
        const none = HOST.createGadgetHost(/** @type {any} */ ({ store: createStore(), bus: createEmitter(), navigate: () => {} }));
        const h1 = none.wrap(ws, 'queries');
        expect(h1.parentElement).toBe(ws);
        expect(ws.querySelector('.gad-split')).toBeNull();
        const c = makeCtx(['a:s']);
        const ws1 = document.createElement('div');
        const h2 = HOST.createGadgetHost(c.ctx, { lookup: () => undefined, list: () => [] }).wrap(ws1, 'settings');
        expect(h2.parentElement).toBe(ws1);
        expect(ws1.querySelector('.gad-split')).toBeNull();
        const spy = spyConsole();
        try {
          c.ctx.layoutManager.onChange = () => { throw new Error('layout manager broke'); };
          const ws2 = document.createElement('div');
          const h3 = HOST.createGadgetHost(c.ctx, { lookup: () => undefined, list: () => [] }).wrap(ws2, 'queries');
          expect(h3.parentElement).toBe(ws2);
          expect(ws2.querySelector('.gad-split')).toBeNull();
          expect(spy.errs.length).toBe(1);
        } finally { spy.restore(); }
      } finally { ws.remove(); }
    });
  });

  describe('gadgets host: a failing gadget is isolated', () => {
    it('a gadget that throws in mount or update, or rejects, gets an error card; the others keep updating and the tab is untouched', async () => {
      const spy = spyConsole();
      const good = fake('good');
      const bm = fake('bad_mount', { mount: () => { throw new Error('mount boom'); } });
      const bu = fake('bad_update', { update: () => { throw new Error('update boom'); } });
      const br = fake('bad_reject', { update: () => Promise.reject(new Error('reject boom')) });
      const t = await setup(['good:s', 'bad_mount:s', 'bad_update:s', 'bad_reject:s'], [good, bm, bu, br]);
      try {
        const card = (/** @type {string} */ id) => /** @type {HTMLElement} */ (t.section(id)?.querySelector('.gad-err'));
        await until(() => good.stat.calls >= 1 && bu.stat.calls >= 1 && br.stat.calls >= 1 && !card('bad_mount').hidden && !card('bad_update').hidden && !card('bad_reject').hidden);
        expect(card('bad_mount').textContent).toContain('Gadget bad_mount failed: mount boom');
        expect(card('bad_update').textContent).toContain('Gadget bad_update failed: update boom');
        expect(card('bad_reject').textContent).toContain('reject boom');
        expect(card('good').hidden).toBe(true);
        expect(Array.from(card('bad_update').querySelectorAll('button')).map((b) => b.textContent)).toEqual(['Retry', 'Remove']);
        t.store.set({ frame: 1 });
        await until(() => good.stat.frames.includes(1));
        expect(t.tabContent.isConnected).toBe(true);
        expect(t.tabContent.children.length).toBe(1);
        expect(t.workspace.querySelector('.gad-split')).toBeTruthy();
        // one console.error and one toast per failing gadget, however often it fails again
        t.store.set({ frame: 2 });
        await until(() => good.stat.frames.includes(2) && bu.stat.calls >= 3);
        await sleep(100);
        expect(spy.errs.filter((e) => String(e[0]).startsWith('gadget ')).length).toBe(3);
        expect(t.toasts.length).toBe(3);
        expect(t.toasts[0].kind).toBe('error');
        expect(t.toasts.some((x) => x.message === 'Gadget bad_update failed: update boom')).toBe(true);
        expect(t.rendered.length).toBe(0);
      } finally { spy.restore(); t.cleanup(); }
    });
    it('an update that never settles times out: error card, the slot is freed (the next frame is served), a late result is ignored', async () => {
      const spy = spyConsole();
      let hang = true;
      let finishFirst = () => {};
      const hung = fake('hung', { update: (_s, _sig, stat) => (hang && stat.calls === 1 ? new Promise((res) => { finishFirst = () => res(undefined); }) : undefined) });
      const t = await setup(['hung:s'], [hung], 'queries', { updateTimeoutMs: 120 });
      try {
        await until(() => hung.stat.calls >= 1);
        await until(() => !!t.section('hung')?.querySelector('.gad-err:not([hidden])'), 1500);
        expect(t.section('hung')?.querySelector('.gad-err')?.textContent).toContain('did not finish');
        expect(hung.stat.signals[0].aborted).toBe(true);                       // the stuck update is told to stop
        expect(spy.errs.length).toBe(1);
        expect(t.toasts.length).toBe(1);
        hang = false;
        t.store.set({ frame: 5 });                                             // not blocked by the stuck call: a new update runs
        await until(() => hung.stat.frames.includes(5), 1500);
        finishFirst();                                                         // the old promise settles late: nothing changes
        await sleep(40);
        expect(spy.errs.length).toBe(1);
        expect(t.section('hung')).toBeTruthy();
      } finally { spy.restore(); t.cleanup(); }
    });
    it('after 3 failures in a row a gadget stops updating until Retry; Remove drops it and unmounts it', async () => {
      const spy = spyConsole();
      const bu = fake('bad_update', { update: () => { throw new Error('nope'); } });
      const t = await setup(['bad_update:s'], [bu]);
      try {
        await until(() => bu.stat.calls >= 1);
        for (const f of [1, 2]) { t.store.set({ frame: f }); await until(() => bu.stat.calls >= f + 1); await sleep(40); }
        expect(bu.stat.calls).toBe(3);
        expect(t.section('bad_update')?.querySelector('.gad-err')?.textContent).toContain('stopped');
        t.store.set({ frame: 3 });
        await sleep(200);
        expect(bu.stat.calls).toBe(3);                                         // halted
        cardButton(t.section('bad_update'), 'Retry').click();
        await until(() => bu.stat.calls >= 4);
        expect(bu.stat.frames[3]).toBe(3);
        await sleep(40);
        cardButton(t.section('bad_update'), 'Remove').click();
        expect(t.list).toEqual([]);
        expect(t.section('bad_update')).toBeNull();
        expect(bu.stat.unmounted).toBe(1);
      } finally { spy.restore(); t.cleanup(); }
    });
    it('a Retry after a failed mount mounts again; a gadget whose unmount throws does not break the rail', async () => {
      const spy = spyConsole();
      let fail = true;
      const flaky = fake('flaky', { mount: () => { if (fail) throw new Error('first time'); } });
      const bad = fake('bad_unmount', { unmount: () => { throw new Error('unmount boom'); } });
      const t = await setup(['flaky:s', 'bad_unmount:s'], [flaky, bad]);
      try {
        await until(() => !t.section('flaky')?.querySelector('.gad-err')?.hasAttribute('hidden'));
        fail = false;
        cardButton(t.section('flaky'), 'Retry').click();
        await until(() => flaky.stat.mounted === 1 && flaky.stat.calls >= 1);
        expect(t.section('flaky')?.querySelector('.gad-err')?.hasAttribute('hidden')).toBe(true);
        await until(() => bad.stat.calls >= 1);
        t.host.release();                                                       // must not throw
        expect(bad.stat.unmounted).toBe(1);
        expect(flaky.stat.unmounted).toBe(1);
        expect(spy.errs.some((e) => String(e[0]).includes('unmount failed'))).toBe(true);
      } finally { spy.restore(); t.cleanup(); }
    });
  });

  describe('gadgets host: pacing and paused states', () => {
    it('a newer frame aborts the older update and the newest one is shown (idle)', async () => {
      const slow = fake('slow', { update: (_s, signal) => new Promise((res, rej) => { const t = setTimeout(res, 150); signal.addEventListener('abort', () => { clearTimeout(t); rej(new DOMException('aborted', 'AbortError')); }); }) });
      const t = await setup(['slow:s'], [slow]);
      try {
        await until(() => slow.stat.calls >= 1);
        await sleep(250);
        const before = slow.stat.calls;
        t.store.set({ frame: 1 });
        await until(() => slow.stat.calls === before + 1);                      // update for frame 1 started
        const first = slow.stat.signals[slow.stat.signals.length - 1];
        t.store.set({ frame: 2 });
        await until(() => first.aborted);
        await until(() => slow.stat.frames[slow.stat.frames.length - 1] === 2);
        expect(slow.stat.maxInflight).toBe(1);
        expect(t.section('slow')?.querySelector('.gad-err')?.hasAttribute('hidden')).toBe(true);   // an abort is not a failure
      } finally { t.cleanup(); }
    });
    it('during playback a gadget never has two updates in flight, runs fewer updates than frames and ends on the latest frame', async () => {
      const slow = fake('slow', { update: () => sleep(120) });                  // ignores its signal: the host must still not overlap
      const t = await setup(['slow:s'], [slow]);
      try {
        await until(() => slow.stat.calls >= 1);
        await sleep(200);
        const before = slow.stat.calls;
        t.store.set({ playing: true });
        for (let f = 1; f <= 25; f++) { t.store.set({ frame: f }); await sleep(20); }
        t.store.set({ playing: false });
        await until(() => slow.stat.frames[slow.stat.frames.length - 1] === 25, 3000);
        const n = slow.stat.calls - before;
        expect(slow.stat.maxInflight).toBe(1);
        expect(n > 1).toBe(true);
        expect(n < 12).toBe(true);
        expect(t.rendered.length).toBe(0);                                      // gadgets never take part in play mode's "frame rendered" wait
      } finally { t.cleanup(); }
    });
    it('a collapsed rail pauses updates, expanding it brings the gadget to the current frame', async () => {
      const a = fake('a');
      const t = await setup(['a:s'], [a]);
      try {
        await until(() => a.stat.calls >= 1);
        const fold = /** @type {HTMLElement} */ (t.workspace.querySelector('.gad-rail-head button[aria-expanded]'));
        fold.click();
        expect(t.panels.gadgets).toBe(false);
        expect(t.workspace.querySelector('.gad-split')?.classList.contains('gad-collapsed')).toBe(true);
        await sleep(60);
        const n = a.stat.calls;
        t.store.set({ frame: 7 });
        await sleep(200);
        expect(a.stat.calls).toBe(n);
        /** @type {HTMLElement} */ (t.workspace.querySelector('.gad-strip')).click();
        expect(t.panels.gadgets).toBe(true);
        await until(() => a.stat.frames[a.stat.frames.length - 1] === 7);
      } finally { t.cleanup(); }
    });
    it('no updates while a view is maximised; they resume afterwards', async () => {
      const a = fake('a');
      const t = await setup(['a:s'], [a]);
      try {
        await until(() => a.stat.calls >= 1);
        document.documentElement.classList.add('has-maximized');
        await sleep(40);
        const n = a.stat.calls;
        t.store.set({ frame: 4 });
        await sleep(200);
        expect(a.stat.calls).toBe(n);
        document.documentElement.classList.remove('has-maximized');
        await until(() => a.stat.frames[a.stat.frames.length - 1] === 4);
      } finally { t.cleanup(); }
    });
    it('release stops the gadgets and unmounts them once; later store changes do nothing', async () => {
      const a = fake('a');
      const t = await setup(['a:s'], [a]);
      try {
        await until(() => a.stat.calls >= 1);
        t.host.release();
        t.host.release();
        expect(a.stat.unmounted).toBe(1);
        const n = a.stat.calls;
        t.store.set({ frame: 9 });
        await sleep(150);
        expect(a.stat.calls).toBe(n);
        expect(t.host.hasRail()).toBe(false);
      } finally { t.cleanup(); }
    });
    it('a gadget that does not need the frame is not updated by frame changes', async () => {
      const sel = fake('sel');
      sel.def.needs = ['selection'];
      const t = await setup(['sel:s'], [sel]);
      try {
        await until(() => sel.stat.calls >= 1);
        const n = sel.stat.calls;
        t.store.set({ frame: 5 });
        await sleep(150);
        expect(sel.stat.calls).toBe(n);
        t.store.set({ selectedDet: 3 });
        await until(() => sel.stat.calls === n + 1);
      } finally { t.cleanup(); }
    });
  });
}
