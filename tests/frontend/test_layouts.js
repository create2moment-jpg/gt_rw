// @ts-check
/** Layouts add-on (js/layouts, components/SplitPane.js): pure logic, SplitPane keyboard / pointer / bounds, nav hiding, the banner, copy-on-write and
 * the debounced save with a stubbed backend, the settings overlay. */
import { describe, it, expect } from './runner.js';

const ALL = ['launcher', 'overview', 'detections', 'player', 'settings', 'queries'];
/** @param {any} [o] */
const lay = (o = {}) => ({ id: 'a', title: 'A', tabs: ['overview', 'launcher'], start_tab: 'launcher', values: {}, tab: {}, source: 'local', ...o });

export async function register(/** @type {string} */ base) {
  const L = await import(base + 'js/layouts/layouts_logic.js');
  const S = await import(base + 'js/components/SplitPane.js');
  const M = await import(base + 'js/layouts/manager.js');
  const SC = await import(base + 'js/core/settings.js');
  const R = await import(base + 'js/tabs/registry.js');
  const { bus } = await import(base + 'js/core/events.js');

  describe('layouts logic: tabs', () => {
    it('no layout or no tabs list shows every tab in the usual order', () => {
      expect(L.visibleTabs(null, ALL)).toEqual(ALL);
      expect(L.visibleTabs(lay({ tabs: null }), ALL)).toEqual(ALL);
    });
    it('a layout shows its tabs in its order, drops unknown ids and always adds Settings', () => {
      expect(L.visibleTabs(lay({ tabs: ['overview', 'gone', 'launcher', 'overview'] }), ALL)).toEqual(['overview', 'launcher', 'settings']);
      expect(L.visibleTabs(lay({ tabs: ['settings', 'overview'] }), ALL)).toEqual(['settings', 'overview']);
      expect(L.visibleTabs(lay({ tabs: [] }), ALL)).toEqual(['settings']);
      expect(L.isHidden(lay(), 'detections', ALL)).toBe(true);
      expect(L.isHidden(lay(), 'settings', ALL)).toBe(false);
      expect(L.isHidden(null, 'detections', ALL)).toBe(false);
    });
    it('a start tab an add-on probe found unavailable is skipped for the first usable tab', () => {
      expect(L.startTab(lay({ start_tab: 'launcher' }), ALL, 'overview', ['launcher'])).toBe('overview');
      expect(L.startTab(lay({ start_tab: 'launcher', tabs: ['launcher', 'queries'] }), ALL, 'x', ['launcher'])).toBe('queries');
    });
    it('the start tab is the layout one when shown, else the first tab, else the fallback', () => {
      expect(L.startTab(lay(), ALL, 'overview')).toBe('launcher');
      expect(L.startTab(lay({ start_tab: 'detections' }), ALL, 'overview')).toBe('overview');
      expect(L.startTab(lay({ start_tab: '' }), ALL, 'x')).toBe('overview');
      expect(L.startTab(lay({ tabs: [], start_tab: '' }), ALL, 'x')).toBe('settings');
      expect(L.startTab(lay({ tabs: null, start_tab: '' }), ALL, 'overview')).toBe('overview');
      expect(L.startTab(null, ALL, 'overview')).toBe('overview');
    });
    it('showing, hiding and moving a tab never mutate the input and never hide Settings', () => {
      const a = lay();
      const b = L.withTabShown(a, 'detections', true, ALL);
      expect(b.tabs).toEqual(['overview', 'launcher', 'detections']);
      expect(a.tabs).toEqual(['overview', 'launcher']);
      expect(L.withTabShown(a, 'settings', false, ALL)).toBe(a);
      const c = L.withTabShown(a, 'launcher', false, ALL);
      expect(c.tabs).toEqual(['overview']);
      expect(c.start_tab).toBe('');
      expect(L.withTabShown(lay({ tabs: null }), 'player', false, ALL).tabs).toEqual(['launcher', 'overview', 'detections', 'settings', 'queries']);
      expect(L.withTabMoved(a, 'launcher', -1, ALL).tabs).toEqual(['launcher', 'overview']);
      expect(L.withTabMoved(a, 'overview', -1, ALL)).toBe(a);
      expect(L.withTabDropped(lay({ tabs: ['a', 'b', 'c'] }), 'c', 'a', ALL).tabs).toEqual(['c', 'a', 'b']);
      expect(L.withTabDropped(lay({ tabs: ['a', 'b', 'c'] }), 'a', null, ALL).tabs).toEqual(['b', 'c', 'a']);
    });
  });

  describe('layouts logic: panels, splits, ids, copy-on-write', () => {
    it('panel and split state are read with defaults and written clamped', () => {
      let l = lay();
      expect(L.panelShown(l, 'player', 'side', true)).toBe(true);
      expect(L.splitFraction(l, 'player', 'main', 0.6)).toBe(0.6);
      l = L.withPanel(l, 'player', 'side', false);
      l = L.withSplit(l, 'player', 'main', 0.7);
      expect(L.panelShown(l, 'player', 'side', true)).toBe(false);
      expect(L.splitFraction(l, 'player', 'main', 0.6)).toBe(0.7);
      expect(L.withSplit(l, 'player', 'main', 5).tab.player.splits.main).toBe(L.SPLIT_MAX);
      expect(L.withSplit(l, 'player', 'main', NaN).tab.player.splits.main).toBe(0.5);
      expect(L.withPanelsReset(l, 'player').tab).toEqual({});
      expect(L.withPanelsReset(l).tab).toEqual({});
      expect(L.clampFraction(-1)).toBe(L.SPLIT_MIN);
    });
    it('ids are slugs, unique against the taken ones and at most 40 characters', () => {
      expect(L.slug('My View #2!')).toBe('my-view-2');
      expect(L.uniqueId('x', ['x', 'x-2'])).toBe('x-3');
      expect(L.uniqueId('', [])).toBe('layout');
      const long = L.uniqueId('a'.repeat(60), ['a'.repeat(40)]);
      expect(long.length <= 40 && /^[a-z0-9][a-z0-9_-]*$/.test(long)).toBe(true);
    });
    it('a fork of a repo layout is a local copy "<title> (mine)" that remembers the repo file', () => {
      const repo = lay({ id: 'focused', title: 'Focused', source: 'repo', sha: 'abc', warnings: ['w'], repo_changed: false });
      const f = L.forkOf(repo, ['focused']);
      expect(f.id).toBe('focused-mine');
      expect(f.title).toBe('Focused (mine)');
      expect(f.based_on).toBe('focused');
      expect(f.based_on_sha).toBe('abc');
      expect(f.tabs).toEqual(repo.tabs);
      expect('sha' in f || 'source' in f || 'warnings' in f).toBe(false);
      expect(L.forkOf(repo, ['focused', 'focused-mine']).id).toBe('focused-mine-2');
    });
    it('re-base takes the repo tabs and values but keeps the user panels and splits; keep mine only takes the sha', () => {
      const repo = lay({ id: 'r', source: 'repo', sha: 'new', tabs: ['overview'], start_tab: 'overview', values: { 'appearance.density': 'compact' }, tab: { player: { panels: { a: true }, splits: { s: 0.4 } } } });
      const mine = lay({ id: 'm', based_on: 'r', based_on_sha: 'old', tabs: ['launcher'], tab: { player: { panels: { b: false }, splits: { s: 0.8 } }, detections: { panels: { c: true }, splits: {} } } });
      const rb = L.rebase(mine, repo);
      expect(rb.tabs).toEqual(['overview']);
      expect(rb.values).toEqual({ 'appearance.density': 'compact' });
      expect(rb.based_on_sha).toBe('new');
      expect(rb.tab.player).toEqual({ panels: { a: true, b: false }, splits: { s: 0.8 } });
      expect(rb.tab.detections.panels.c).toBe(true);
      const km = L.keepMine(mine, repo);
      expect(km.tabs).toEqual(['launcher']);
      expect(km.based_on_sha).toBe('new');
    });
    it('the saved document has no read-only fields and omits tabs when every tab is shown', () => {
      const d = L.toSave(lay({ tabs: null, sha: 'x', source: 'local', warnings: [] }));
      expect(Object.keys(d).sort()).toEqual(['based_on', 'based_on_sha', 'description', 'id', 'start_tab', 'tab', 'tabs', 'title', 'values']);
      expect(JSON.parse(JSON.stringify(d)).tabs).toBe(undefined);
    });
  });

  describe('SplitPane', () => {
    /** @param {any} [o] */
    const mk = (o = {}) => {
      const a = document.createElement('div');
      const b = document.createElement('div');
      const log = /** @type {number[]} */ ([]);
      const commits = /** @type {number[]} */ ([]);
      const sp = S.createSplit({ first: a, second: b, fraction: 0.5, min: 0.2, max: 0.8, onChange: (/** @type {number} */ f) => log.push(f), onCommit: (/** @type {number} */ f) => commits.push(f), ...o });
      sp.el.style.cssText += ';position:fixed;left:0;top:0;width:808px;height:300px';
      document.body.append(sp.el);
      return { sp, log, commits };
    };
    /** @param {any} sp @param {string} key @param {boolean} [shift] */
    const key = (sp, key, shift = false) => sp.handle.dispatchEvent(new KeyboardEvent('keydown', { key, shiftKey: shift, bubbles: true, cancelable: true }));

    it('pure helpers clamp, map a pointer to a fraction and name the keys', () => {
      expect(S.clamp(2, 0.2, 0.8)).toBe(0.8);
      expect(S.clamp(NaN, 0.2, 0.8)).toBe(0.5);
      expect(S.fractionFromPointer(450, 50, 800, 0.1, 0.9)).toBe(0.5);
      expect(S.fractionFromPointer(0, 50, 800, 0.1, 0.9)).toBe(0.1);
      expect(S.fractionFromPointer(5000, 50, 800, 0.1, 0.9)).toBe(0.9);
      expect(S.fractionFromPointer(5, 0, 0, 0.1, 0.9)).toBe(0.5);
      expect(S.keyAction('ArrowLeft')).toBe(-0.02);
      expect(S.keyAction('ArrowRight', true)).toBe(0.1);
      expect(S.keyAction('ArrowDown')).toBe(0.02);
      expect(S.keyAction('Home')).toBe('min');
      expect(S.keyAction('a')).toBe(null);
    });
    it('arrow keys step, Shift steps more, Home / End go to the limits and nothing leaves [min, max]', () => {
      const { sp, log, commits } = mk();
      key(sp, 'ArrowRight');
      expect(sp.getFraction()).toBeCloseTo(0.52);
      key(sp, 'ArrowLeft', true);
      expect(sp.getFraction()).toBeCloseTo(0.42);
      key(sp, 'End');
      expect(sp.getFraction()).toBe(0.8);
      key(sp, 'ArrowRight', true);
      expect(sp.getFraction()).toBe(0.8);
      key(sp, 'Home');
      expect(sp.getFraction()).toBe(0.2);
      key(sp, 'ArrowLeft');
      expect(sp.getFraction()).toBe(0.2);
      expect(log.every((f) => f >= 0.2 && f <= 0.8)).toBe(true);
      expect(commits.length).toBe(4);                        // a key that changes nothing (at a limit) commits nothing
      expect(sp.handle.getAttribute('aria-valuetext')).toContain('20 %');
      expect(sp.handle.getAttribute('aria-valuenow')).toBe('20');
      expect(sp.handle.getAttribute('role')).toBe('separator');
      sp.el.remove();
    });
    it('a double-click or Enter resets to the default fraction', () => {
      const { sp, commits } = mk({ fraction: 0.7, defaultFraction: 0.4 });
      expect(sp.getFraction()).toBe(0.7);
      sp.handle.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
      expect(sp.getFraction()).toBe(0.4);
      sp.setFraction(0.6);
      key(sp, 'Enter');
      expect(sp.getFraction()).toBe(0.4);
      expect(commits).toEqual([0.4, 0.4]);
      sp.el.remove();
    });
    it('dragging the divider moves the fraction with the pointer, clamped, and commits once at the end', () => {
      const { sp, log, commits } = mk();
      const r = sp.el.getBoundingClientRect();
      const hs = sp.handle.offsetWidth;
      const pe = (/** @type {string} */ type, /** @type {number} */ x) => sp.handle.dispatchEvent(new PointerEvent(type, { clientX: x, pointerId: 7, bubbles: true, cancelable: true, button: 0 }));
      pe('pointerdown', r.left + r.width / 2);
      expect(sp.el.classList.contains('dragging')).toBe(true);
      pe('pointermove', r.left + hs / 2 + (r.width - hs) * 0.3);
      expect(sp.getFraction()).toBeCloseTo(0.3, 0.01);
      pe('pointermove', r.left - 500);
      expect(sp.getFraction()).toBe(0.2);
      pe('pointermove', r.left + 5000);
      expect(sp.getFraction()).toBe(0.8);
      expect(commits.length).toBe(0);
      pe('pointerup', r.left + 5000);
      expect(commits).toEqual([0.8]);
      expect(sp.el.classList.contains('dragging')).toBe(false);
      pe('pointermove', r.left + 100);                       // after the drag the pointer does nothing
      expect(sp.getFraction()).toBe(0.8);
      expect(log.length > 0).toBe(true);
      sp.el.remove();
    });
    it('a click on the divider without movement commits nothing, and a lost pointer capture ends the drag cleanly', () => {
      const { sp, commits } = mk();
      const r = sp.el.getBoundingClientRect();
      const pe = (/** @type {string} */ type, /** @type {number} */ x) => sp.handle.dispatchEvent(new PointerEvent(type, { clientX: x, pointerId: 3, bubbles: true, cancelable: true, button: 0 }));
      pe('pointerdown', r.left + r.width / 2);
      pe('pointerup', r.left + r.width / 2);
      expect(commits).toEqual([]);
      expect(sp.el.classList.contains('dragging')).toBe(false);
      pe('pointerdown', r.left + r.width / 2);
      pe('pointermove', r.left + r.width * 0.3);
      sp.handle.dispatchEvent(new PointerEvent('lostpointercapture', { pointerId: 3 }));
      expect(sp.el.classList.contains('dragging')).toBe(false);
      expect(commits.length).toBe(1);
      pe('pointermove', r.left + r.width * 0.7);
      expect(sp.getFraction() < 0.5).toBe(true);
      sp.el.remove();
    });
    it('a vertical (stacked) split moves with Up / Down and the pointer height, resets on double-click and commits only a change', () => {
      const { sp, commits } = mk({ direction: 'vertical', fraction: 0.5, defaultFraction: 0.6 });
      expect(sp.el.classList.contains('split-column')).toBe(true);
      expect(sp.handle.getAttribute('aria-orientation')).toBe('horizontal');
      expect(sp.handle.getAttribute('aria-valuemin')).toBe('20');
      key(sp, 'ArrowDown');
      expect(sp.getFraction()).toBeCloseTo(0.52);
      key(sp, 'ArrowUp', true);
      expect(sp.getFraction()).toBeCloseTo(0.42);
      key(sp, 'Home');
      key(sp, 'ArrowUp');
      expect(sp.getFraction()).toBe(0.2);
      expect(commits.length).toBe(3);                         // the last Up changed nothing
      sp.handle.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
      expect(sp.getFraction()).toBe(0.6);
      const r = sp.el.getBoundingClientRect();
      const hs = sp.handle.offsetHeight;
      const pe = (/** @type {string} */ type, /** @type {number} */ y) => sp.handle.dispatchEvent(new PointerEvent(type, { clientY: y, clientX: 0, pointerId: 5, bubbles: true, cancelable: true, button: 0 }));
      pe('pointerdown', r.top + r.height / 2);
      pe('pointermove', r.top + hs / 2 + (r.height - hs) * 0.4);
      expect(sp.getFraction()).toBeCloseTo(0.4, 0.02);
      pe('pointermove', r.top - 900);
      expect(sp.getFraction()).toBe(0.2);
      pe('pointerup', r.top - 900);
      expect(commits[commits.length - 1]).toBe(0.2);
      sp.el.remove();
    });
    it('the start value is clamped and the column direction uses the vertical axis', () => {
      const { sp } = mk({ fraction: 9, direction: 'column' });
      expect(sp.getFraction()).toBe(0.8);
      expect(sp.handle.getAttribute('aria-orientation')).toBe('horizontal');
      expect(sp.el.classList.contains('split-column')).toBe(true);
      sp.el.remove();
    });
  });

  // ------------------------------------------------------------------ manager with stubs
  /** @param {any[]} layouts @param {string} active */
  function makeMgr(layouts, active = '') {
    const calls = /** @type {any[]} */ ([]);
    const toasts = /** @type {any[]} */ ([]);
    let tab = 'overview';
    const subs = /** @type {Array<() => void>} */ ([]);
    const settingsStub = { vals: /** @type {any} */ ({ 'ui.layout.active': active }), overlay: /** @type {any} */ ({}), get(/** @type {string} */ k, /** @type {any} */ d) { return k in this.vals ? this.vals[k] : d; },
      async put(/** @type {any} */ v) { Object.assign(this.vals, v); }, setOverlay(/** @type {any} */ o) { this.overlay = o; } };
    const ctx = {
      client: { async _send(/** @type {string} */ method, /** @type {string} */ url, /** @type {any} */ _p, /** @type {any} */ body) {
        calls.push({ method, url, body });
        if (method === 'GET' && url.endsWith('/layouts/')) return { enabled: true, layouts, problems: [], local_dir: '/x', repo_dir: 'config/layouts' };
        if (method === 'PUT') return { layout: { ...body, tabs: body.tabs === undefined ? null : body.tabs, source: 'local', sha: 's' }, warnings: [] };
        return {};
      } },
      store: { getState: () => ({ tab }), subscribe: (/** @type {() => void} */ fn) => { subs.push(fn); return () => {}; } },
      navigate: (/** @type {string} */ t) => { tab = t; subs.forEach((f) => f()); },
    };
    const off = bus.on('toast', (/** @type {any} */ t) => toasts.push(t));
    const mgr = new M.LayoutManager(ctx, { settings: settingsStub });
    return { mgr, calls, toasts, settingsStub, setTab: (/** @type {string} */ t) => { tab = t; subs.forEach((f) => f()); }, off };
  }
  function fakeNav() {
    const nav = document.createElement('nav');
    const secs = [['run', ['launcher']], ['results', ['overview', 'detections']], ['workbench', ['settings', 'queries', 'player']]];
    for (const [sid, tabs] of /** @type {any[]} */ (secs)) {
      const sec = document.createElement('div'); sec.className = 'nav-sec'; sec.dataset.sec = sid;
      const items = document.createElement('div'); items.className = 'nav-sec-items';
      for (const t of tabs) { const b = document.createElement('button'); b.className = 'nav-btn'; b.dataset.tab = t; items.append(b); }
      sec.append(items); nav.append(sec);
    }
    return nav;
  }
  /** @param {HTMLElement} nav @param {string} sec */
  const order = (nav, sec) => Array.from(nav.querySelectorAll(`[data-sec="${sec}"] .nav-btn`)).map((b) => /** @type {HTMLElement} */ (b).dataset.tab);
  /** @param {HTMLElement} nav */
  const hiddenTabs = (nav) => Array.from(nav.querySelectorAll('.nav-btn.nav-off-layout')).map((b) => /** @type {HTMLElement} */ (b).dataset.tab);

  describe('layouts manager: nav', () => {
    it('hides the tabs a layout leaves out (class nav-off-layout), keeps Settings and hides an empty section', async () => {
      const { mgr, off } = makeMgr([lay({ tabs: ['overview', 'launcher'], source: 'repo' })], 'a');
      await mgr.load();
      const nav = fakeNav();
      mgr.attachNav(nav);
      expect(hiddenTabs(nav).sort()).toEqual(['detections', 'player', 'queries']);
      expect(nav.querySelector('[data-tab="settings"]')?.classList.contains('nav-off-layout')).toBe(false);
      expect(nav.querySelector('[data-sec="workbench"]')?.classList.contains('nav-off-layout')).toBe(false);
      mgr.layouts = [lay({ tabs: ['overview'] })];
      mgr.applyNav();
      expect(nav.querySelector('[data-sec="run"]')?.classList.contains('nav-off-layout')).toBe(true);
      expect(nav.querySelector('[data-sec="results"]')?.classList.contains('nav-off-layout')).toBe(false);
      off();
    });
    it('follows the order of the layout inside a section and restores the usual order without a layout', async () => {
      const { mgr, off } = makeMgr([lay({ tabs: ['settings', 'player', 'queries'] })], 'a');
      await mgr.load();
      const nav = fakeNav();
      mgr.attachNav(nav);
      expect(order(nav, 'workbench')).toEqual(['settings', 'player', 'queries']);
      await mgr.activate('');
      expect(order(nav, 'workbench')).toEqual(['settings', 'queries', 'player']);
      expect(hiddenTabs(nav)).toEqual([]);
      off();
    });
    it('switching the layout navigates away from a tab the new layout hides, to its start tab', async () => {
      const { mgr, setTab, settingsStub, off } = makeMgr([lay({ id: 'a', tabs: ['overview'] }), lay({ id: 'b', tabs: ['launcher', 'queries'], start_tab: 'launcher' })], '');
      await mgr.load();
      setTab('overview');
      await mgr.activate('b');
      expect(mgr.ctx.store.getState().tab).toBe('launcher');
      expect(settingsStub.vals['ui.layout.active']).toBe('b');
      off();
    });
    it('applies the allowlisted values as a settings overlay and clears them when the layout goes', async () => {
      const { mgr, settingsStub, off } = makeMgr([lay({ values: { 'appearance.density': 'compact' } })], 'a');
      await mgr.load();
      expect(settingsStub.overlay).toEqual({ 'appearance.density': 'compact' });
      await mgr.activate('');
      expect(settingsStub.overlay).toEqual({});
      off();
    });
    it('an active id that no layout has is ignored', async () => {
      const { mgr, off } = makeMgr([lay()], 'gone');
      await mgr.load();
      expect(mgr.active()).toBe(null);
      expect(mgr.isHidden('detections')).toBe(false);
      off();
    });
  });

  describe('layouts manager: banner', () => {
    it('shows "hidden in layout" with show / switch buttons only on a hidden tab', async () => {
      const full = lay({ id: 'full', title: 'Full', tabs: null, source: 'repo' });
      const { mgr, setTab, off } = makeMgr([lay({ tabs: ['overview'], title: 'Mini' }), full], 'a');
      await mgr.load();
      const host = document.createElement('div');
      mgr.mountBanner(host);
      setTab('overview');
      expect(host.hidden).toBe(true);
      setTab('detections');
      expect(host.hidden).toBe(false);
      expect(host.textContent).toContain('hidden in layout "Mini"');
      const labels = Array.from(host.querySelectorAll('button')).map((b) => b.textContent);
      expect(labels).toEqual(['Show this tab', 'Switch to full']);
      host.querySelectorAll('button')[1].click();
      await new Promise((r) => setTimeout(r, 20));
      expect(mgr.activeId).toBe('full');
      expect(host.hidden).toBe(true);
      off();
    });
    it('keeps the host visible for text it already carried (the MOCK banner) and offers re-base / keep mine for a changed repo layout', async () => {
      const repo = lay({ id: 'r', title: 'R', source: 'repo', sha: 'n', tabs: null });
      const mine = lay({ id: 'm', title: 'M', based_on: 'r', based_on_sha: 'o', repo_changed: true, tabs: null });
      const { mgr, setTab, off } = makeMgr([repo, mine], 'm');
      await mgr.load();
      const host = document.createElement('div');
      host.append(document.createTextNode('MOCK mode'));
      mgr.mountBanner(host);
      setTab('overview');
      expect(host.hidden).toBe(false);
      expect(Array.from(host.querySelectorAll('button')).map((b) => b.textContent)).toEqual(['Re-base', 'Keep mine']);
      await mgr.resolveRepoChange('keep');
      expect(mgr.active()?.based_on_sha).toBe('n');
      off();
    });
    it('"Show this tab" adds the tab to a copy of a repo layout, not to the repo layout', async () => {
      const { mgr, calls, off } = makeMgr([lay({ id: 'focused', title: 'Focused', tabs: ['overview'], source: 'repo', sha: 'h' })], 'focused');
      await mgr.load();
      const host = document.createElement('div');
      mgr.mountBanner(host);
      mgr.ctx.store.getState = () => ({ tab: 'detections' });
      mgr.renderBanner();
      host.querySelectorAll('button')[0].click();
      expect(mgr.activeId).toBe('focused-mine');
      expect(mgr.byId('focused')?.tabs).toEqual(['overview']);
      expect(mgr.active()?.tabs).toEqual(['overview', 'detections']);
      await mgr.flush();
      const put = calls.find((c) => c.method === 'PUT');
      expect(put.url).toContain('/layouts/local');
      expect(put.body.based_on).toBe('focused');
      expect(put.body.based_on_sha).toBe('h');
      off();
    });
  });

  describe('layouts manager: ctx.layout and copy-on-write saving', () => {
    it('the first split change on a repo layout forks "<title> (mine)" with a toast and saves it debounced', async () => {
      const { mgr, calls, toasts, settingsStub, off } = makeMgr([lay({ id: 'focused', title: 'Focused', source: 'repo', sha: 'h', tabs: ['overview'] })], 'focused');
      await mgr.load();
      const t = mgr.forTab('player');
      expect(t.enabled).toBe(true);
      expect(t.split('main', 0.65)).toBe(0.65);
      t.setSplit('main', 0.4);
      t.setSplit('main', 0.45);
      t.setPanel('side', false);
      expect(mgr.activeId).toBe('focused-mine');
      expect(settingsStub.vals['ui.layout.active']).toBe('focused-mine');
      expect(toasts.length).toBe(1);
      expect(toasts[0].message).toContain('Focused (mine)');
      expect(calls.filter((c) => c.method === 'PUT').length).toBe(0);        // debounced
      expect(mgr.forTab('player').split('main', 0.65)).toBe(0.45);
      expect(mgr.forTab('player').panel('side', true)).toBe(false);
      await new Promise((r) => setTimeout(r, 700));
      const puts = calls.filter((c) => c.method === 'PUT');
      expect(puts.length).toBe(1);
      expect(puts[0].body.tab.player).toEqual({ panels: { side: false }, splits: { main: 0.45 } });
      expect(mgr.byId('focused')?.tab).toEqual({});
      t.setSplit('main', 0.5);                                              // a second change: same local layout, no new toast
      expect(toasts.length).toBe(1);
      await mgr.flush();
      off();
    });
    it('with no layout active an edit creates "My layout" and a local layout is edited in place', async () => {
      const { mgr, toasts, off } = makeMgr([], '');
      await mgr.load();
      mgr.forTab('detections').set({ splits: { main: 0.3 }, panels: { tools: true } });
      expect(mgr.active()?.title).toBe('My layout');
      expect(toasts.length).toBe(1);
      expect(mgr.forTab('detections').split('main', 0.5)).toBe(0.3);
      await mgr.flush();
      expect(mgr.active()?.id).toBe('my-layout');
      off();
    });
    it('a failed save keeps the change dirty, tells the user and does not lose the layout', async () => {
      const { mgr, toasts, off } = makeMgr([lay()], 'a');
      await mgr.load();
      mgr.ctx.client._send = async () => { throw new Error('disk full'); };
      mgr.forTab('player').setSplit('main', 0.3);
      await mgr.flush();
      expect(mgr.saveError).toContain('disk full');
      expect(mgr.dirty.has('a')).toBe(true);
      expect(toasts.some((t) => String(t.message).includes('was not saved'))).toBe(true);
      expect(mgr.forTab('player').split('main', 0.5)).toBe(0.3);
      off();
    });
    it('a save that finishes after a newer edit does not overwrite it', async () => {
      const { mgr, off } = makeMgr([lay()], 'a');
      await mgr.load();
      mgr.ctx.client._send = async (/** @type {string} */ _m, /** @type {string} */ _u, /** @type {any} */ _p, /** @type {any} */ body) => {
        mgr.forTab('player').setSplit('main', 0.9);                          // an edit while the save is in flight
        return { layout: { ...body, source: 'local' }, warnings: [] };
      };
      mgr.forTab('player').setSplit('main', 0.3);
      await mgr.flush();
      expect(mgr.forTab('player').split('main', 0.5)).toBe(0.9);
      expect(mgr.dirty.has('a')).toBe(true);
      mgr.dirty.clear();
      off();
    });
  });

  describe('layouts manager: review fixes', () => {
    it('a change that equals the stored value neither forks a repo layout nor saves', async () => {
      const { mgr, calls, toasts, off } = makeMgr([lay({ id: 'focused', title: 'Focused', source: 'repo', sha: 'h', tab: { player: { panels: {}, splits: { main: 0.5 } } } })], 'focused');
      await mgr.load();
      mgr.forTab('player').setSplit('main', 0.5);
      mgr.forTab('player').set({ splits: { main: 0.5 } });
      expect(mgr.activeId).toBe('focused');
      expect(toasts.length).toBe(0);
      await mgr.flush();
      expect(calls.filter((c) => c.method === 'PUT').length).toBe(0);
      off();
    });
    it('switching layout while a save is pending saves the old layout first and keeps the new one untouched', async () => {
      const { mgr, calls, off } = makeMgr([lay({ id: 'a' }), lay({ id: 'b', title: 'B', tabs: ['overview', 'detections'] })], 'a');
      await mgr.load();
      let switched = 0;
      mgr.onSwitch(() => { switched++; });
      mgr.forTab('player').setSplit('main', 0.3);
      await mgr.activate('b');
      const puts = calls.filter((c) => c.method === 'PUT');
      expect(puts.length).toBe(1);
      expect(puts[0].body.id).toBe('a');
      expect(mgr.activeId).toBe('b');
      expect(mgr.byId('b')?.tab).toEqual({});
      expect(mgr.byId('a')?.tab.player.splits.main).toBe(0.3);
      expect(mgr.dirty.size).toBe(0);
      expect(switched).toBe(1);
      off();
    });
    it('deleting the active layout goes back to no layout, shows every tab and tells the switch listeners', async () => {
      const { mgr, calls, off } = makeMgr([lay({ id: 'a' })], 'a');
      await mgr.load();
      let switched = 0;
      mgr.onSwitch(() => { switched++; });
      await mgr.remove('a');
      expect(calls.some((c) => c.method === 'DELETE')).toBe(true);
      expect(mgr.activeId).toBe('');
      expect(mgr.active()).toBe(null);
      expect(mgr.isHidden('detections')).toBe(false);
      expect(switched).toBe(1);
      off();
    });
    it('an imported layout is added to the list as a local layout', async () => {
      const { mgr, calls, off } = makeMgr([], '');
      await mgr.load();
      mgr.ctx.client._send = async (/** @type {string} */ m, /** @type {string} */ u, /** @type {any} */ _p, /** @type {any} */ body) => { calls.push({ method: m, url: u, body }); return { layout: lay({ id: 'imp', title: 'Imp' }), warnings: [] }; };
      await mgr.importText('id = "imp"');
      expect(calls[calls.length - 1].url.endsWith('/layouts/import')).toBe(true);
      expect(mgr.byId('imp')?.source).toBe('local');
      off();
    });
    it('a local layout that collides with a pulled repo id is renamed under a free id, also when it is the active one', async () => {
      const { mgr, off } = makeMgr([lay({ id: 'team', source: 'repo' })], 'team');
      await mgr.load();
      mgr.collisions = [{ id: 'team', title: 'Mine' }];
      mgr.ctx.client._send = async () => ({ layout: lay({ id: 'team-mine', title: 'Mine' }) });
      const out = await mgr.renameCollision('team');
      expect(out.id).toBe('team-mine');
      expect(mgr.collisions).toEqual([]);
      expect(mgr.byId('team-mine')).toBeTruthy();
      off();
    });
    it('a save that comes back with warnings tells the user, and "schema missing" registers the browser settings and saves again', async () => {
      const { mgr, settingsStub, toasts, off } = makeMgr([lay({ values: { 'appearance.density': 'compact' } })], 'a');
      await mgr.load();
      let registered = 0;
      /** @type {any} */ (settingsStub).registerSchema = async () => { registered++; };
      let n = 0;
      mgr.ctx.client._send = async (/** @type {string} */ _m, /** @type {string} */ _u, /** @type {any} */ _p, /** @type {any} */ body) => {
        n++;
        return { layout: { ...body, source: 'local' }, warnings: n === 1 ? [] : ['values.x: unknown setting'], schema_registered: n > 1 };
      };
      mgr.forTab('player').setSplit('main', 0.3);
      await mgr.flush();
      expect(registered).toBe(1);
      expect(n).toBe(2);
      expect(toasts.some((t) => String(t.message).includes('unknown setting'))).toBe(true);
      off();
    });
  });

  describe('layouts: panel sizes in Settings', () => {
    it('the catalog lists valid splits, a split reset forgets one size only', () => {
      for (const [, sps] of Object.entries(L.SPLIT_CATALOG)) for (const sp of sps) {
        expect(sp.min < sp.dflt && sp.dflt < sp.max).toBe(true);
        expect(sp.axis === 'width' || sp.axis === 'height').toBe(true);
      }
      expect(L.SPLIT_CATALOG.launcher.map((sp) => `${sp.name} ${sp.axis}`)).toEqual(['main width', 'rows height']);
      expect(L.SPLIT_CATALOG.detections.some((sp) => sp.name === 'rows' && sp.axis === 'height')).toBe(true);
      const l = L.withSplit(L.withSplit(lay(), 'detections', 'main', 0.4), 'detections', 'rows', 0.5);
      const r = L.withSplitReset(l, 'detections', 'rows');
      expect(r.tab.detections.splits).toEqual({ main: 0.4 });
      expect(L.withSplitReset(r, 'detections', 'rows')).toBe(r);
      expect(L.withSplitReset(lay(), 'player', 'main').tab).toEqual({});
    });
    it('the list of tabs is searched and sorted without touching the layout, until its order is taken', async () => {
      const SEC = await import(base + 'js/layouts/settings_section.js');
      const { mgr, off } = makeMgr([lay({ id: 'focused', title: 'Focused', source: 'repo', sha: 'h', tab: {}, tabs: ['scorecard', 'launcher', 'docs'] })], 'focused');
      await mgr.load();
      const pane = document.createElement('div');
      document.body.append(pane);
      const again = () => SEC.renderLayouts(pane, mgr, again);
      again();
      const get = (/** @type {string} */ s) => /** @type {any} */ (pane.querySelector(s));
      const rows = () => [...pane.querySelectorAll('.lay-tab')].map((x) => /** @type {HTMLElement} */ (x).dataset.tab);
      const count = rows().length, use = () => /** @type {HTMLButtonElement} */ ([...pane.querySelectorAll('button')].find((b) => b.textContent === 'Use in the sidebar'));
      expect(rows().slice(0, 3).join() + use().hidden).toBe('scorecard,launcher,docstrue');
      const search = get('[aria-label="Find a tab in this list"]');
      search.value = 'launcher'; search.dispatchEvent(new Event('input'));
      expect(rows().join()).toBe('launcher');
      search.value = ''; search.dispatchEvent(new Event('input'));
      const order = get('[aria-label="Order of this list"]');
      order.value = 'shown'; order.dispatchEvent(new Event('change'));
      expect(rows().slice(0, 3).join()).toBe('docs,launcher,scorecard');
      expect(rows().length).toBe(count);
      expect(mgr.activeId).toBe('focused');
      use().click();
      expect(mgr.activeId).toBe('focused-mine');
      expect(mgr.active()?.tabs.filter((/** @type {string} */ t) => t !== 'settings').join()).toBe('docs,launcher,scorecard');
      expect(get('[aria-label="Order of this list"]').value).toBe('sidebar');
      await mgr.flush();
      pane.remove();
      off();
    });
    it('the Settings section shows each split as a percentage; typing a number saves it in a copy, Reset forgets it', async () => {
      const SEC = await import(base + 'js/layouts/settings_section.js');
      const { mgr, off } = makeMgr([lay({ id: 'focused', title: 'Focused', source: 'repo', sha: 'h', tab: {} })], 'focused');
      await mgr.load();
      const pane = document.createElement('div');
      document.body.append(pane);
      let rerenders = 0;
      const again = () => { rerenders++; SEC.renderLayouts(pane, mgr, again); };
      SEC.renderLayouts(pane, mgr, again);
      const input = () => /** @type {HTMLInputElement} */ (pane.querySelector('[data-split="detections.rows"]'));
      expect(input().value).toBe('63');
      expect(input().max).toBe('85');
      input().value = '90';                                  // above the limit: clamped to 85
      input().dispatchEvent(new Event('change'));
      expect(mgr.activeId).toBe('focused-mine');
      expect(mgr.active()?.tab.detections.splits.rows).toBe(0.85);
      expect(input().value).toBe('85');
      input().value = 'abc';
      input().dispatchEvent(new Event('change'));
      expect(mgr.active()?.tab.detections.splits.rows).toBe(0.85);
      const reset = /** @type {HTMLButtonElement} */ (pane.querySelector('[data-split-row="detections.rows"] button'));
      reset.click();
      await new Promise((r) => setTimeout(r, 20));
      expect(mgr.active()?.tab.detections.splits.rows).toBe(undefined);
      expect(input().value).toBe('63');
      expect(rerenders > 0).toBe(true);
      await mgr.flush();
      pane.remove();
      off();
    });
  });

  describe('layouts: gadget placement', () => {
    it('withGadgets sets, copies, caps at four, removes the key when empty and returns the same layout when nothing changes', () => {
      const a = lay();
      const b = L.withGadgets(a, 'player', ['camera:m', 'bev_mini:s']);
      expect(b.tab.player).toEqual({ panels: {}, splits: {}, gadgets: ['camera:m', 'bev_mini:s'] });
      expect(a.tab).toEqual({});
      expect(L.withGadgets(b, 'player', ['camera:m', 'bev_mini:s'])).toBe(b);
      expect(L.withGadgets(a, 'player', [])).toBe(a);
      expect(L.gadgetsOf(L.withGadgets(a, 'player', ['a', 'b', 'c', 'd', 'e']), 'player')).toEqual(['a', 'b', 'c', 'd']);
      expect(L.withGadgets(b, 'player', []).tab.player).toEqual({ panels: {}, splits: {}, gadgets: [] });   // explicit: none here
      expect(L.gadgetsOf(null, 'player')).toEqual([]);
    });
    it('panel, split and split-reset edits keep the gadgets; a tab reset keeps them too', () => {
      let l = L.withGadgets(lay(), 'player', ['camera:m']);
      l = L.withSplit(L.withPanel(l, 'player', 'side', false), 'player', 'main', 0.4);
      expect(l.tab.player.gadgets).toEqual(['camera:m']);
      expect(L.withSplitReset(l, 'player', 'main').tab.player.gadgets).toEqual(['camera:m']);
      expect(L.withPanelsReset(l, 'player').tab.player).toEqual({ panels: {}, splits: {}, gadgets: ['camera:m'] });
      expect(L.withPanelsReset(l).tab.player.splits).toEqual({});
      expect(L.withPanelsReset(L.withPanel(lay(), 'player', 'x', true), 'player').tab).toEqual({});
    });
    it('re-base keeps the local gadgets and takes the repo ones where the user has none', () => {
      const repo = lay({ id: 'r', source: 'repo', sha: 'new', tab: { player: { panels: {}, splits: {}, gadgets: ['bev_mini:s'] }, detections: { panels: {}, splits: {}, gadgets: ['camera:l'] } } });
      const mine = lay({ id: 'm', based_on: 'r', tab: { player: { panels: {}, splits: {}, gadgets: ['camera:m'] }, detections: { panels: { a: true }, splits: {} } } });
      const rb = L.rebase(mine, repo);
      expect(rb.tab.player.gadgets).toEqual(['camera:m']);
      expect(rb.tab.detections.gadgets).toEqual(['camera:l']);
    });
    it('gadgets removed in a fork stay removed after a re-base, also after a tab reset; a tab that never had any gets no key', () => {
      const repo = lay({ id: 'r', source: 'repo', sha: 'new', tab: { player: { panels: {}, splits: {}, gadgets: ['camera:m'] } } });
      let mine = lay({ id: 'm', based_on: 'r', tab: { player: { panels: {}, splits: {}, gadgets: ['camera:m'] } } });   // the fork copied them
      mine = L.withGadgets(mine, 'player', []);                       // the user removes them all
      expect(mine.tab.player.gadgets).toEqual([]);
      expect(L.rebase(mine, repo).tab.player.gadgets).toEqual([]);
      expect(L.rebase(L.withPanelsReset(mine, 'player'), repo).tab.player.gadgets).toEqual([]);
      expect(L.rebase(L.withPanelsReset(mine), repo).tab.player.gadgets).toEqual([]);
      expect(L.gadgetsOf(L.rebase(mine, repo), 'player')).toEqual([]);
      expect(L.withGadgets(lay(), 'queries', []).tab).toEqual({});
    });
    it('the rail width is a generic split listed in Panel sizes only for a tab that has gadgets', () => {
      expect(L.splitsFor(lay(), 'queries')).toEqual([]);
      const l = L.withGadgets(lay(), 'queries', ['camera']);
      expect(L.splitsFor(l, 'queries').map((s) => s.name)).toEqual(['gadgets']);
      expect(L.splitsFor(l, 'player').map((s) => s.name)).toEqual(['main']);
      for (const sp of L.GENERIC_SPLITS) expect(sp.min < sp.dflt && sp.dflt < sp.max).toBe(true);
    });
    it('forTab().setGadgets forks a repo layout on the first change, saves the list, and an unchanged list edits nothing', async () => {
      const { mgr, calls, toasts, off } = makeMgr([lay({ id: 'focused', title: 'Focused', source: 'repo', sha: 'h', tabs: ['overview'] })], 'focused');
      await mgr.load();
      const t = mgr.forTab('player');
      expect(t.gadgets()).toEqual([]);
      t.setGadgets([]);
      expect(mgr.activeId).toBe('focused');                                 // no change: no fork, no toast
      expect(toasts.length).toBe(0);
      t.setGadgets(['camera:m']);
      expect(mgr.activeId).toBe('focused-mine');
      expect(toasts.length).toBe(1);
      expect(mgr.forTab('player').gadgets()).toEqual(['camera:m']);
      expect(mgr.byId('focused')?.tab).toEqual({});
      t.setGadgets(['camera:m']);
      expect(mgr.dirty.size).toBe(1);
      await mgr.flush();
      const puts = calls.filter((c) => c.method === 'PUT');
      expect(puts.length).toBe(1);
      expect(puts[0].body.tab.player).toEqual({ panels: {}, splits: {}, gadgets: ['camera:m'] });
      off();
    });
  });

  describe('layouts: settings overlay and registration', () => {
    it('the settings client puts an overlay over the stored values, tells the listeners and drops it again', () => {
      const s = new SC.SettingsClient();
      s.local = true;
      const heard = /** @type {any[]} */ ([]);
      s.on('appearance.', (/** @type {string} */ k, /** @type {any} */ v) => heard.push([k, v]));
      expect(s.get('appearance.density')).toBe('normal');
      s.setOverlay({ 'appearance.density': 'compact' });
      expect(s.get('appearance.density')).toBe('compact');
      expect(heard).toEqual([['appearance.density', 'compact']]);
      s._apply({ settings: [{ key: 'appearance.density', value: 'comfortable' }] }, false);   // a refresh keeps the overlay on top
      expect(s.get('appearance.density')).toBe('compact');
      s.setOverlay({});
      expect(s.get('appearance.density')).toBe('comfortable');
      expect(heard[heard.length - 1]).toEqual(['appearance.density', 'comfortable']);
    });
    it('ui.layout.active is a frontend setting that no layout may set, and layouts.enabled is read through settings.get', async () => {
      const SS = await import(base + 'js/core/settingsSchema.js');
      const row = SS.FRONTEND_SETTINGS.find((/** @type {any} */ r) => r.key === 'ui.layout.active');
      expect(row.default).toBe('');
      expect(row.group).toBe('advanced');
      expect(SC.settings.get('layouts.enabled', false)).toBe(false);
    });
    it('the tab registry offers every tab id the layouts use and Settings exists', () => {
      expect(R.TAB_IDS.includes(L.PINNED_TAB)).toBe(true);
      for (const id of ['launcher', 'mf_bridge', 'overview', 'detections', 'refpoints']) expect(R.TAB_IDS.includes(id)).toBe(true);
    });
  });
}
