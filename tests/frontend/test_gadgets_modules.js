// @ts-check
/**
 * Gadgets (js/gadgets): the gadget modules (camera, mini BEV, frame card), the camera dock stepping aside while a camera gadget is on screen,
 * and "switched off = the tab host is a direct child of the workspace, exactly as before".
 */
import { describe, it, expect } from './runner.js';

const sleep = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));

export async function register(/** @type {string} */ base) {
  const HOST = await import(base + 'js/gadgets/host.js');
  const DL = await import(base + 'js/components/cameraDock_logic.js');
  const { createStore } = await import(base + 'js/core/store.js');
  const { createEmitter } = await import(base + 'js/core/events.js');

  describe('gadgets: the camera gadget', () => {
    function camCtx() {
      const store = createStore({ run: 'r', seq: 's', frame: 2, tab: 'refpoints' });
      const cam = (/** @type {string} */ id) => ({ id, image: `images/s/2/${id}.jpeg`, image_size: [200, 100], intrinsics: { fx: 100, fy: 100, cx: 100, cy: 50 }, R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] });
      const frame = { cameras: [cam('tv_front'), cam('fc1')], detections: [], gt: [] };
      /** @type {any[]} */ const asked = [];
      const ctx = /** @type {any} */ ({ store, bus: createEmitter(), navigate: () => {}, client: { artifactUrl: () => null },
        data: { bundle: async (/** @type {string} */ run, /** @type {string} */ seq, /** @type {number} */ index, /** @type {any} */ o) => {
          asked.push({ run, seq, index, o });
          return { run, seq, index, frame, fi: { detAna: new Map(), gtAna: new Map(), detById: new Map(), gtById: new Map() }, model: { classes: [], profile: null }, tensors: null };
        } } });
      return { ctx, asked };
    }
    const snap = (/** @type {any} */ o = {}) => ({ run: 'r', seq: 's', frame: 2, selection: { det: null, gt: null, query: null, track: null }, filters: createStore().getState().filters, playing: false, ...o });
    const api = (/** @type {string[]} */ opened = []) => ({ tabId: 'refpoints', size: /** @type {'m'} */ ('m'), setTitle: () => {}, openTab: (/** @type {string} */ t) => { opened.push(t); } });

    it('says "pick a sequence" without one, else loads the bundle without tensors and offers the cameras, fc1 first', async () => {
      const m = await import(base + 'js/gadgets/g_camera.js');
      const { ctx, asked } = camCtx();
      const el = document.createElement('div');
      document.body.append(el);
      const inst = await m.mount(el, ctx, api());
      try {
        await inst.update(snap({ seq: null }), new AbortController().signal);
        expect(el.querySelector('.gad-msg')?.textContent).toBe('pick a sequence');
        expect(asked.length).toBe(0);
        await inst.update(snap(), new AbortController().signal);
        expect(asked.length).toBe(1);
        expect(asked[0].o.tensors).toBe(false);
        expect(asked[0].index).toBe(2);
        expect((/** @type {HTMLElement} */ (el.querySelector('.gad-msg'))).hidden).toBe(true);
        const sel = /** @type {HTMLSelectElement} */ (el.querySelector('select'));
        expect(Array.from(sel.options).map((o) => o.value)).toEqual(['fc1', 'tv_front']);
        expect(sel.value).toBe('fc1');
        expect(el.querySelector('canvas')).toBeTruthy();
        expect(el.querySelector('.cam-title')?.textContent).toContain('fc1');
      } finally { inst.unmount(); el.remove(); }
    });
    it('an aborted update draws nothing; the title opens the Sensor Player; unmount removes the view', async () => {
      const m = await import(base + 'js/gadgets/g_camera.js');
      const { ctx } = camCtx();
      const el = document.createElement('div');
      document.body.append(el);
      /** @type {string[]} */ const opened = [];
      const inst = await m.mount(el, ctx, api(opened));
      try {
        const ac = new AbortController();
        ac.abort();
        await inst.update(snap(), ac.signal);
        expect((/** @type {HTMLElement} */ (el.querySelector('.gad-cam'))).hidden).toBe(true);
        await inst.update(snap(), new AbortController().signal);
        /** @type {HTMLElement} */ (el.querySelector('.cam-title')).click();
        expect(opened).toEqual(['player']);
      } finally { inst.unmount(); }
      expect(el.querySelector('canvas')).toBeNull();
      el.remove();
    });
  });

  describe('gadgets: the other modules', () => {
    /** @param {any} [frameOver] */
    function dataCtx(frameOver = {}) {
      const store = createStore({ run: 'r', seq: 's', frame: 4, tab: 'queries' });
      const det = { id: 7, center: [10, 1, 0], size: [4, 2, 1.5], yaw: 0, score: 0.9, cls: 0, query: 0, track_id: 1 };
      const gt = { id: 3, center: [20, -2, 0], size: [4, 2, 1.5], yaw: 0 };
      const frame = { cameras: [], detections: [det], gt: [gt], ...frameOver };
      const fi = { detAna: new Map([[7, { status: 'TP', gt_id: 3, dist: 0.5 }]]), gtAna: new Map([[3, { status: 'TP' }]]), detById: new Map([[7, det]]), gtById: new Map([[3, gt]]),
        counts: { tp: 5, fp: 2, below: 1, fn: 3, ignored: 0 } };
      /** @type {string[]} */ const nav = [];
      const ctx = /** @type {any} */ ({ store, bus: createEmitter(), navigate: (/** @type {string} */ t) => nav.push(t), client: { artifactUrl: () => null },
        data: { bundle: async (/** @type {string} */ run, /** @type {string} */ seq, /** @type {number} */ index) => ({ run, seq, index, frame, fi, model: { classes: ['car'], profile: null, kindOf: () => 'learned' }, tensors: null }) } });
      return { ctx, nav };
    }
    const snap = (/** @type {any} */ o = {}) => ({ run: 'r', seq: 's', frame: 4, selection: { det: null, gt: null, query: null, track: null }, filters: createStore().getState().filters, playing: false, ...o });
    const api = (/** @type {string[]} */ opened = []) => ({ tabId: 'queries', size: /** @type {'m'} */ ('m'), setTitle: () => {}, openTab: (/** @type {string} */ t) => { opened.push(t); } });

    it('the frame card shows seq / frame, TP / FP / FN and the selected object, and opens Detections', async () => {
      const m = await import(base + 'js/gadgets/g_frame.js');
      const { ctx } = dataCtx();
      const el = document.createElement('div');
      /** @type {string[]} */ const opened = [];
      const inst = await m.mount(el, ctx, api(opened));
      await inst.update(snap({ seq: null }), new AbortController().signal);
      expect(el.textContent).toContain('pick a sequence');
      await inst.update(snap({ selection: { det: 7, gt: null, query: null, track: null } }), new AbortController().signal);
      expect(el.textContent).toContain('s · frame 4');
      expect(el.textContent).toContain('5 / 2 / 3');
      expect(el.textContent).toContain('det 7');
      /** @type {HTMLElement} */ (el.querySelector('button')).click();
      expect(opened).toEqual(['detections']);
      inst.unmount();
      expect(el.children.length).toBe(0);
    });
    it('the mini BEV draws the frame with a canvas, says "pick a sequence" without one and unmounts cleanly', async () => {
      const m = await import(base + 'js/gadgets/g_bev.js');
      const { ctx } = dataCtx();
      const el = document.createElement('div');
      document.body.append(el);
      const inst = await m.mount(el, ctx, api());
      try {
        await inst.update(snap({ seq: null }), new AbortController().signal);
        expect(el.querySelector('.gad-msg')?.textContent).toBe('pick a sequence');
        await inst.update(snap({ selection: { det: 7, gt: null, query: null, track: null } }), new AbortController().signal);
        expect((/** @type {HTMLElement} */ (el.querySelector('.gad-bev'))).hidden).toBe(false);
        expect(el.querySelector('canvas.bev-canvas')).toBeTruthy();
        expect(el.querySelector('.bev-hud')?.textContent).toContain('1 det / 1 gt');
      } finally { inst.unmount(); }
      expect(el.querySelector('canvas')).toBeNull();
      el.remove();
    });
    it('the registry offers the three gadgets; the camera is the only one that marks itself as showing the camera', async () => {
      const REG = await import(base + 'js/gadgets/registry.js');
      expect(REG.gadgetsFor('refpoints').map((/** @type {any} */ d) => d.id)).toEqual(['camera', 'bev_mini', 'frame']);
      expect(REG.gadgetsFor('detections').map((/** @type {any} */ d) => d.id)).toEqual(['frame']);
      expect(REG.allGadgets().filter((/** @type {any} */ d) => d.showsCamera).map((/** @type {any} */ d) => d.id)).toEqual(['camera']);
    });
  });

  describe('gadgets: pick, menu, Settings', () => {
    it('a click on a box of the camera gadget is a linked selection (applyPick) in the store', async () => {
      const m = await import(base + 'js/gadgets/g_camera.js');
      const store = createStore({ run: 'r', seq: 's', frame: 4, tab: 'queries' });
      const det = { id: 7, center: [10, 1, 0], size: [4, 2, 1.5], yaw: 0, score: 0.9, cls: 0, query: 12, track_id: 5 };
      const cam = { id: 'fc1', image: 'images/fc1.jpeg', image_size: [200, 100], intrinsics: { fx: 100, fy: 100, cx: 100, cy: 50 }, R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] };
      const frame = { cameras: [cam], detections: [det], gt: [] };
      const ctx = /** @type {any} */ ({ store, bus: createEmitter(), navigate: () => {}, client: { artifactUrl: () => null },
        data: { bundle: async (/** @type {string} */ run, /** @type {string} */ seq, /** @type {number} */ index) => ({ run, seq, index, frame, fi: { detAna: new Map(), gtAna: new Map(), detById: new Map([[7, det]]), gtById: new Map() }, model: { classes: [], profile: null }, tensors: null }) } });
      const el = document.createElement('div');
      document.body.append(el);
      const inst = await m.mount(el, ctx, { tabId: 'refpoints', size: 'm', setTitle: () => {}, openTab: () => {} });
      try {
        await inst.update({ run: 'r', seq: 's', frame: 4, selection: { det: null, gt: null, query: null, track: null }, filters: store.getState().filters, playing: false }, new AbortController().signal);
        inst.view.opts.onPick({ type: 'det', id: 7 });         // what CameraView calls for a click that hits a box
        expect(store.getState().selectedDet).toBe(7);
        expect(store.getState().selectedQuery).toBe(12);
        expect(store.getState().selectedTrack).toBe(5);
        inst.view.opts.onPick(null);                             // a click on nothing clears it
        expect(store.getState().selectedDet).toBeNull();
      } finally { inst.unmount(); el.remove(); }
    });

    const pressKey = (/** @type {string} */ key) => {
      const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
      (document.activeElement || document.body).dispatchEvent(ev);
      return ev;
    };
    /** @param {any} [over] */
    const menuItemsOf = (over = {}) => ['a', 'b', 'c'].map((id) => ({ def: { id, title: id.toUpperCase(), icon: '*' }, disabled: false, reason: '', ...over }));

    it('the menu is one at a time: the same trigger toggles it, another trigger replaces it, aria-expanded follows', async () => {
      const MENU = await import(base + 'js/gadgets/menu.js');
      const a = document.createElement('button'), b = document.createElement('button');
      document.body.append(a, b);
      try {
        MENU.openMenu(a, menuItemsOf(), () => {});
        expect(document.querySelectorAll('.gad-menu').length).toBe(1);
        expect(a.getAttribute('aria-expanded')).toBe('true');
        MENU.openMenu(a, menuItemsOf(), () => {});                    // the double click that used to stack a second menu
        expect(document.querySelectorAll('.gad-menu').length).toBe(0);
        expect(a.getAttribute('aria-expanded')).toBe('false');
        MENU.openMenu(a, menuItemsOf(), () => {});
        MENU.openMenu(b, menuItemsOf(), () => {});
        expect(document.querySelectorAll('.gad-menu').length).toBe(1);
        expect(a.getAttribute('aria-expanded')).toBe('false');
        expect(b.getAttribute('aria-expanded')).toBe('true');
      } finally { document.querySelectorAll('.gad-menu').forEach((x) => x.remove()); pressKey('Escape'); a.remove(); b.remove(); }
    });
    it('the menu: arrows move inside it only, Escape closes and is not passed on, a pick closes and reports the id, Tab away closes', async () => {
      const MENU = await import(base + 'js/gadgets/menu.js');
      const a = document.createElement('button');
      const other = document.createElement('button');
      document.body.append(a, other);
      /** @type {string[]} */ const picked = [];
      let escapeSeen = 0;
      const spy = (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Escape') escapeSeen++; };
      document.addEventListener('keydown', spy);                      // bubble phase: the menu's capture handler must stop Escape before it
      try {
        MENU.openMenu(a, menuItemsOf(), (id) => picked.push(id));
        const items = Array.from(document.querySelectorAll('.gad-menu-item'));
        expect(document.activeElement).toBe(items[0]);
        pressKey('ArrowDown');
        expect(document.activeElement).toBe(items[1]);
        pressKey('ArrowUp'); pressKey('ArrowUp');
        expect(document.activeElement).toBe(items[2]);                // wraps
        const leave = () => document.querySelector('.gad-menu')?.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: other }));
        leave();                                                      // the focus moves to another control (Tab): the menu closes
        expect(document.querySelectorAll('.gad-menu').length).toBe(0);
        MENU.openMenu(a, menuItemsOf(), (id) => picked.push(id));
        document.querySelector('.gad-menu')?.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: document.querySelector('.gad-menu-item') }));   // moving inside it does not
        expect(document.querySelectorAll('.gad-menu').length).toBe(1);
        leave();
        MENU.openMenu(a, menuItemsOf(), (id) => picked.push(id));
        const ev = pressKey('Escape');
        expect(ev.defaultPrevented).toBe(true);
        expect(escapeSeen).toBe(0);
        expect(document.querySelectorAll('.gad-menu').length).toBe(0);
        expect(a.getAttribute('aria-expanded')).toBe('false');
        MENU.openMenu(a, menuItemsOf({ disabled: true }), (id) => picked.push(id));
        expect(document.querySelectorAll('.gad-menu-item:disabled').length).toBe(3);
        pressKey('Escape');
        MENU.openMenu(a, menuItemsOf(), (id) => picked.push(id));
        /** @type {HTMLElement} */ (document.querySelectorAll('.gad-menu-item')[1]).click();
        expect(picked).toEqual(['b']);
        expect(document.querySelectorAll('.gad-menu').length).toBe(0);
        // arrows while the focus is elsewhere are not taken (the page keeps them)
        MENU.openMenu(a, menuItemsOf(), () => {});
        a.focus();
        const arrow = pressKey('ArrowDown');
        expect(arrow.defaultPrevented).toBe(false);
        pressKey('Escape');
      } finally { document.removeEventListener('keydown', spy); a.remove(); other.remove(); }
    });

    it('Settings > Gadgets lists the placements per tab, marks one a tab does not show, and edits through the manager', async () => {
      const SEC = await import(base + 'js/gadgets/settings_section.js');
      const LL = await import(base + 'js/layouts/layouts_logic.js');
      /** @type {any} */ let layout = { id: 'm', title: 'M', source: 'local', tab: { detections: { panels: {}, splits: {}, gadgets: ['camera:m', 'frame:s', 'zzz:s'] } } };
      let edits = 0;
      const mgr = /** @type {any} */ ({ allTabs: ['queries', 'detections', 'settings'], tabLabel: (/** @type {string} */ t) => `Tab ${t}`, active: () => layout,
        edit: (/** @type {any} */ fn) => { edits++; layout = fn(layout); } });
      let rerenders = 0;
      const pane = document.createElement('div');
      document.body.append(pane);
      try {
        SEC.renderGadgets(pane, mgr, () => { rerenders++; });
        expect(pane.querySelector('[data-gadget-tab="settings"]')).toBeNull();                 // Settings never gets a rail
        expect(pane.querySelector('[data-gadget-tab="queries"]')).toBeTruthy();
        const row = /** @type {HTMLElement} */ (pane.querySelector('[data-gadget-tab="detections"]'));
        const cam = /** @type {HTMLElement} */ (row.querySelector('[data-gadget="camera"]'));
        expect(cam.textContent).toContain('(not shown on this tab)');                              // Detections has its own camera
        expect((/** @type {HTMLElement} */ (row.querySelector('[data-gadget="frame"]')).textContent || '').includes('not shown')).toBe(false);
        expect(/** @type {HTMLElement} */ (row.querySelector('[data-gadget="zzz"]')).textContent).toContain('unknown');
        const btn = (/** @type {string} */ label) => /** @type {HTMLElement} */ (Array.from(row.querySelectorAll('[data-gadget="frame"] button')).find((b) => (b.getAttribute('aria-label') || '').includes(label)));
        btn('height L').click();
        expect(LL.gadgetsOf(layout, 'detections')).toEqual(['camera:m', 'frame:l', 'zzz:s']);
        btn('Move Frame card up').click();
        expect(LL.gadgetsOf(layout, 'detections')).toEqual(['frame:l', 'camera:m', 'zzz:s']);
        btn('Remove').click();
        expect(LL.gadgetsOf(layout, 'detections')).toEqual(['camera:m', 'zzz:s']);
        expect(edits).toBe(3);
        expect(rerenders).toBe(3);
        const add = /** @type {HTMLSelectElement} */ (pane.querySelector('[data-gadget-tab="queries"] select'));
        add.value = 'bev_mini';
        add.dispatchEvent(new Event('change'));
        expect(LL.gadgetsOf(layout, 'queries')).toEqual(['bev_mini:m']);
        SEC.renderGadgets(pane, null, () => {});
        expect(pane.textContent).toContain('Gadgets need Layouts');
      } finally { pane.remove(); }
    });

    it('Settings: Gadgets on and Layouts off shows "Turn on Layouts too", which switches layouts.enabled on; a stale gadgets section is not drawn', async () => {
      const ST = await import(base + 'js/tabs/settings.js');
      const { settings } = await import(base + 'js/core/settings.js');
      const orig = { doc: settings.doc, rows: settings.rows, get: settings.get, put: settings.put, refresh: settings.refresh, on: settings.on };
      /** @type {any[]} */ const puts = [];
      /** @type {any} */ const S = settings;
      S.doc = { settings: [], groups: [], layers: [], user_file: '' };
      S.rows = () => [];
      S.get = (/** @type {string} */ k, /** @type {any} */ d) => (k === 'ui.gadgets.enabled' ? true : d);
      S.put = async (/** @type {any} */ v) => { puts.push(v); return { ok: true }; };
      S.refresh = async () => {};
      /** @type {any} */ const tabState = { cat: 'gadgets' };
      const toasts = /** @type {any[]} */ ([]);
      const { bus: gbus } = await import(base + 'js/core/events.js');       // settings.js toasts on the global bus
      const offToast = gbus.on('toast', (/** @type {any} */ t) => toasts.push(t));
      const bus = createEmitter();
      const ctx = /** @type {any} */ ({ store: createStore(), bus, navigate: () => {}, tabState: () => tabState, client: { _send: async () => ({}), mode: 'api' } });
      const root = document.createElement('div');
      document.body.append(root);
      /** @type {any} */ let inst = null;
      try {
        inst = ST.mount(root, ctx);
        await sleep(50);
        const turnOn = Array.from(root.querySelectorAll('button')).find((b) => b.textContent === 'Turn on Layouts too');
        expect(!!turnOn).toBe(true);
        expect(Array.from(root.querySelectorAll('.sx-item')).some((b) => (b.textContent || '').includes('Gadgets'))).toBe(true);
        /** @type {HTMLElement} */ (turnOn).click();
        await sleep(30);
        expect(puts).toEqual([{ 'layouts.enabled': true }]);
        expect(toasts.some((t) => String(t.message).includes('reload'))).toBe(true);
        inst.unmount && inst.unmount();
        root.replaceChildren();
        // with a host: the late section of an abandoned render is dropped (the page already shows another category)
        let release = () => {};
        const gate = new Promise((res) => { release = () => res(undefined); });
        let drawn = 0;
        ctx.gadgets = { settingsSection: async (/** @type {HTMLElement} */ pane, /** @type {() => void} */ _re, /** @type {() => boolean} */ stale) => { await gate; if (!stale()) { drawn++; pane.textContent = 'GADGETS'; } } };
        ctx.layoutManager = { active: () => null, layouts: [], allTabs: [], tabLabel: (/** @type {string} */ t) => t, activeId: '' };
        tabState.cat = 'gadgets';
        inst = ST.mount(root, ctx);
        await sleep(50);
        const search = /** @type {HTMLInputElement} */ (root.querySelector('.sx-search'));
        search.value = 'theme';                                                 // the user searches before the section is ready: the page shows results, not the category
        search.dispatchEvent(new Event('input', { bubbles: true }));
        await sleep(400);
        release();
        await sleep(50);
        expect(drawn).toBe(0);
        expect((root.querySelector('.sx-pane')?.textContent || '').includes('GADGETS')).toBe(false);
      } finally {
        if (inst && inst.unmount) inst.unmount();
        if (typeof offToast === 'function') offToast();
        Object.assign(S, orig);
        root.remove();
      }
    });
  });

  describe('gadgets: the camera dock steps aside, switched off changes nothing', () => {
    const base0 = { enabled: true, tab: 'queries', run: 'r', seq: 's' };
    it('dockVisibility hides the dock while a camera gadget covers the image, and only then', () => {
      expect(DL.dockVisibility({ ...base0, covered: true })).toEqual({ show: false, reason: 'covered' });
      expect(DL.dockVisibility({ ...base0, covered: false }).show).toBe(true);
      expect(DL.dockVisibility(base0).show).toBe(true);
      expect(DL.dockVisibility({ ...base0, enabled: false, covered: true }).reason).toBe('off');
    });
    it('the host announces a camera gadget on screen and its end on the bus', async () => {
      const store = createStore({ run: 'r', seq: 's', frame: 0, tab: 'queries' });
      const bus = createEmitter();
      /** @type {boolean[]} */ const seen = [];
      bus.on('gadgets-shown', (e) => seen.push(e.camera));
      let list = ['cam:s'];
      const lay = { enabled: true, gadgets: () => list.slice(), setGadgets: (/** @type {string[]} */ l) => { list = l; }, panel: () => true, setPanel: () => {}, split: (/** @type {string} */ _n, /** @type {number} */ d) => d, setSplit: () => {} };
      const ctx = /** @type {any} */ ({ store, bus, navigate: () => {}, layout: () => lay, layoutManager: { onChange: () => () => {} } });
      const def = { id: 'cam', title: 'cam', icon: '*', needs: ['frame'], defaultSize: 's', showsCamera: true, load: async () => ({ mount: () => ({ update() {}, unmount() {} }) }) };
      const host = HOST.createGadgetHost(ctx, { lookup: () => def, list: () => [def] });
      const ws = document.createElement('div');
      document.body.append(ws);
      try {
        host.wrap(ws, 'queries');
        await sleep(30);                              // the gadget module loads and mounts
        expect(seen).toEqual([true]);
        host.release();
        expect(seen).toEqual([true]);                 // not at once: a rail that follows (tab switch) must not flash the dock
        await sleep(400);
        expect(seen).toEqual([true, false]);
      } finally { host.release(); ws.remove(); }
    });
    it('a tab switch (release, then a new rail with the camera gadget) never tells the dock "gone"; a camera gadget that failed does not cover it', async () => {
      const store = createStore({ run: 'r', seq: 's', frame: 0, tab: 'queries' });
      const bus = createEmitter();
      /** @type {boolean[]} */ const seen = [];
      bus.on('gadgets-shown', (e) => seen.push(e.camera));
      const lay = { enabled: true, gadgets: () => ['cam:s'], setGadgets: () => {}, panel: () => true, setPanel: () => {}, split: (/** @type {string} */ _n, /** @type {number} */ d) => d, setSplit: () => {} };
      const ctx = /** @type {any} */ ({ store, bus, navigate: () => {}, layout: () => lay, layoutManager: { onChange: () => () => {} } });
      let broken = false;
      const def = { id: 'cam', title: 'cam', icon: '*', needs: ['frame'], defaultSize: 's', showsCamera: true, load: async () => ({ mount: () => { if (broken) throw new Error('no camera'); return { update() {}, unmount() {} }; } }) };
      const host = HOST.createGadgetHost(ctx, { lookup: () => def, list: () => [def] });
      const ws = document.createElement('div');
      document.body.append(ws);
      const spy = console.error;
      console.error = () => {};
      try {
        host.wrap(ws, 'queries');
        await sleep(30);
        host.release();
        host.wrap(ws, 'overview');                     // what showTab does
        await sleep(400);
        expect(seen).toEqual([true]);                  // no false, no second true
        host.release();
        broken = true;
        await sleep(400);
        expect(seen).toEqual([true, false]);
        host.wrap(ws, 'queries');                      // the gadget fails to mount: it shows no image, so it does not cover the dock
        await sleep(100);
        expect(seen).toEqual([true, false]);
        expect(ws.querySelector('.gad-err:not([hidden])')).toBeTruthy();
      } finally { console.error = spy; host.release(); ws.remove(); }
    });
    it('without a host (switched off) or without a rail the tab host is the only child of the workspace, as before', async () => {
      const ws = document.createElement('div');
      document.body.append(ws);
      try {
        const noGadgets = HOST.createGadgetHost(/** @type {any} */ ({ store: createStore(), bus: createEmitter(), navigate: () => {} }));
        const host = noGadgets.wrap(ws, 'queries');
        expect(host.parentElement).toBe(ws);
        expect(ws.children.length).toBe(1);
        expect(host.className).toBe('tab-host');
        expect(noGadgets.hasRail()).toBe(false);
        await sleep(0);
      } finally { ws.remove(); }
    });
  });
}
