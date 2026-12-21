// @ts-check
/** Camera layout shared by every view with camera images (components/cameraLayout.js): one saved choice, the switch, the grid, each view. */
import { describe, it, expect } from './runner.js';

const sleep = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {() => any} fn @param {string} what */
async function until(fn, what) {
  for (let i = 0; i < 200; i++) { const v = fn(); if (v) return v; await sleep(25); }
  throw new Error(`timed out waiting for ${what}`);
}

/** @param {string} base */
export async function register(base) {
  const CL = await import(base + 'js/components/cameraLayout.js');
  const { settings } = await import(base + 'js/core/settings.js');
  const { FRONTEND_SETTINGS } = await import(base + 'js/core/settingsSchema.js');
  const { bus, createEmitter } = await import(base + 'js/core/events.js');
  const { createStore } = await import(base + 'js/core/store.js');
  const { ApiClient } = await import(base + 'js/api/client.js');
  const { DataService } = await import(base + 'js/api/data.js');
  const { MockBackend } = await import(base + 'js/api/mock.js');
  const { applySession } = await import(base + 'js/tabs/sessions.js');

  const cams = (/** @type {string[]} */ ...ids) => ids.map((id) => ({ id }));
  const FULL = cams('fc1', 'tv_front', 'tv_left', 'tv_right', 'tv_rear');

  /** Run with a stand-in for the saved settings; the layout starts at `list` and is put back. @param {(saved: any[]) => any} fn @param {(v: any) => Promise<any>} [put] */
  async function withSettings(fn, put) {
    const orig = settings.put;
    const save = async (/** @type {any} */ v) => {
      const prev = settings.values;
      settings.values = { ...prev, ...v };
      settings._notify(prev, settings.values);
    };
    /** @type {any[]} */ const saved = [];
    settings.put = async (/** @type {any} */ v) => { saved.push(v); await (put || save)(v); };
    try { return await fn(saved); } finally {
      settings.put = save;
      await CL.chooseLayout('list');
      settings.put = orig;
    }
  }
  /** @param {HTMLElement} el @param {string} label */
  const press = (el, label) => {
    const b = Array.from(el.querySelectorAll('[aria-label="Camera layout"] button')).find((x) => x.textContent === label);
    if (!b) throw new Error(`no "${label}" button in the camera layout switch`);
    /** @type {HTMLButtonElement} */ (b).click();
  };
  const at = (/** @type {HTMLElement} */ el) => `${el.style.gridRowStart}/${el.style.gridColumnStart}`;
  const RING = { tv_front: '1/2', tv_left: '2/1', fc1_front: '2/2', tv_right: '2/3', tv_rear: '3/2' };
  /** id -> cell of the cameras in a grid @param {Element} grid */
  const placed = (grid) => Object.fromEntries(Array.from(grid.querySelectorAll('.cam')).map((c) => [(c.querySelector('.cam-title')?.textContent || '').split(' ')[0], at(/** @type {HTMLElement} */ (c))]));

  /** Mount a tab on the mock backend. @param {string} path @param {any} state @param {(root: HTMLElement, ctx: any) => Promise<void>} fn @param {(data: any, ctx: any) => void} [patch] */
  async function withTab(path, state, fn, patch) {
    const client = new ApiClient({ mock: new MockBackend() });
    const store = createStore({ run: 'mock_baseline', seq: 'seq_0001', frame: 5, ...state });
    const states = /** @type {Record<string, any>} */ ({});
    const data = new DataService(client, store);
    const ctx = { store, client, bus: createEmitter(), data, navigate: () => {}, tabState: (/** @type {string} */ id) => states[id] || (states[id] = {}) };
    if (patch) patch(data, ctx);
    const root = document.createElement('div');
    root.style.cssText = 'width:1000px;height:700px';
    document.body.append(root);
    const inst = (await import(base + path)).mount(root, ctx);
    try { await fn(root, ctx); } finally { inst.unmount(); root.remove(); }
  }

  /** The mock stores BEV maps only: add a small u8 map per camera to every tensor bundle. @param {any} data */
  function withCameraMaps(data) {
    const names = ['fm.fc1_front_s8', 'fm.tv_front_s16', 'fm.tv_left_s16', 'fm.tv_rear_s16', 'fm.tv_right_s16'];
    let n = 0;
    const wrap = (/** @type {any} */ T) => {
      if (!T) return T;
      const fill = 10 * ++n;
      const mine = (/** @type {string} */ k) => names.includes(k);
      return Object.assign(Object.create(T), {
        has: (/** @type {string} */ k) => mine(k) || T.has(k), names: () => [...T.names(), ...names],
        shape: (/** @type {string} */ k) => (mine(k) ? [2, 4] : T.shape(k)), entry: (/** @type {string} */ k) => (mine(k) ? { dtype: 'u8', shape: [2, 4] } : T.entry(k)),
        get: (/** @type {string} */ k) => (mine(k) ? new Uint8Array(8).fill(fill) : T.get(k)),
      });
    };
    const { current, tensors } = { current: data.current.bind(data), tensors: data.tensors.bind(data) };
    data.current = async (/** @type {any[]} */ ...a) => { const b = await current(...a); return b && { ...b, tensors: wrap(b.tensors) }; };
    data.tensors = async (/** @type {any[]} */ ...a) => wrap(await tensors(...a));
  }

  describe('cameraLayout: one choice for every view', () => {
    it('is a declared user setting: normal by default, in the camera group (so workbench layouts may set it)', () => {
      const s = FRONTEND_SETTINGS.find((/** @type {any} */ x) => x.key === CL.LAYOUT_KEY);
      expect([s.default, s.group, s.choices.join()]).toEqual(['list', 'camera', 'list,ring,strip']);
    });
    it('applies a choice at once in every listener and saves it', async () => {
      await withSettings(async (saved) => {
        /** @type {string[]} */ const heard = [];
        const off = CL.onLayoutChange(() => heard.push(CL.currentLayout()));
        const p = CL.chooseLayout('ring');
        expect(CL.currentLayout()).toBe('ring');   // before the save has answered
        await p;
        expect(saved).toEqual([{ 'ui.camera_layout': 'ring' }]);
        expect(heard).toEqual(['ring']);           // once, not again when the saved value arrives
        off();
        await CL.chooseLayout('strip');
        expect(heard.length).toBe(1);
      });
    });
    it('keeps the last of two quick choices when the first save answers late', async () => {
      /** @type {Array<() => void>} */ const answers = [];
      await withSettings(async () => {
        const a = CL.chooseLayout('ring');
        const b = CL.chooseLayout('strip');
        answers.forEach((f) => f());
        await Promise.all([a, b]);
        expect(CL.currentLayout()).toBe('strip');
      }, (v) => new Promise((resolve) => { answers.push(() => { const prev = settings.values; settings.values = { ...prev, ...v }; settings._notify(prev, settings.values); resolve(undefined); }); }));
    });
    it('a failed save keeps the choice for this page and says so', async () => {
      /** @type {any[]} */ const toasts = [];
      const off = bus.on('toast', (/** @type {any} */ t) => toasts.push(t));
      await withSettings(async () => {
        await CL.chooseLayout('ring');
        expect(CL.currentLayout()).toBe('ring');
        expect(toasts.length).toBe(1);
        expect(toasts[0].kind).toBe('error');
      }, async () => { throw new Error('disk full'); });
      off();
    });
    it('a change in the Settings tab wins over a restored session, which is never saved', async () => {
      await withSettings(async (saved) => {
        const ctx = { store: createStore(), tabState: () => ({}) };
        applySession(ctx, { state: {}, view_state: { detections: { layout: 'strip' } } });
        expect(CL.currentLayout()).toBe('strip');
        expect(saved.length).toBe(0);
        applySession(ctx, { state: {}, view_state: { detections: { layout: 'cube' } } });
        expect(CL.currentLayout()).toBe('strip');   // unknown value ignored
        await settings.put({ 'ui.camera_layout': 'ring' });
        expect(CL.currentLayout()).toBe('ring');
      });
    });
  });

  describe('cameraLayout: switch and grid', () => {
    it('offers the switch only with tv_* cameras, names the missing ones', () => {
      expect(CL.layoutSwitch(cams('fc1'))).toBeNull();
      expect(CL.layoutSwitch(null)).toBeNull();
      const el = CL.layoutSwitch(FULL);
      expect(Array.from(el.querySelectorAll('button')).map((/** @type {any} */ b) => b.textContent)).toEqual(['normal', 'surround', '360° strip']);
      expect(CL.layoutSwitch(cams('fc1', 'tv_front')).textContent).toContain('no tv_left, tv_right, tv_rear in this frame');
    });
    it('places cameras in the grid and leaves no trace when it goes back to normal', async () => {
      await withSettings(async () => {
        const host = document.createElement('div');
        const cell = document.createElement('div');
        await CL.chooseLayout('ring');
        let g = CL.applyGrid(host, FULL);
        g.place(cell, 'tv_right');
        expect([g.surround, at(cell), host.classList.contains('cam-grid-surround')]).toEqual([true, '2/3', true]);
        g = CL.applyGrid(host, cams('fc1'));   // a frame without surround cameras
        g.place(cell, 'fc1');
        expect([g.surround, host.getAttribute('style'), cell.getAttribute('style'), host.className]).toEqual([false, null, null, '']);
      });
    });
  });

  describe('cameraLayout: the views', () => {
    it('Detections: surround and strip place every camera, normal is the old list', () => withSettings(() => withTab('js/tabs/detections.js', {}, async (root) => {
      const grid = await until(() => root.querySelector('.cam') && root.querySelector('.cam-grid'), 'the cameras');
      expect(grid.getAttribute('style')).toBeNull();
      press(root, 'surround');
      expect(placed(grid)).toEqual(RING);
      expect(root.querySelector('.det-main')?.classList.contains('det-surround')).toBe(true);
      press(root, '360° strip');
      expect(placed(grid)).toEqual({ tv_left: '1/1', tv_front: '1/2', tv_right: '1/3', tv_rear: '1/4', fc1_front: '2/2' });
      press(root, 'normal');
      expect(grid.getAttribute('style')).toBeNull();
      expect(root.querySelector('.det-main')?.classList.contains('det-surround')).toBe(false);
    })));
    it('sampling card (Microscope): the same views move, their sample points are untouched', () => withSettings(() => withTab('js/tabs/microscope.js', { selectedQuery: 3 }, async (root) => {
      const grid = await until(() => root.querySelector('.cam') && root.querySelector('.cam-grid-thumbs'), 'the thumbnails');
      const before = Array.from(grid.querySelectorAll('.cam'));
      expect(before.length).toBe(5);
      press(root, 'surround');
      expect(placed(grid)).toEqual(RING);
      expect(Array.from(grid.querySelectorAll('.cam')).every((c, i) => c === before[i])).toBe(true);
      press(root, 'normal');
      expect(grid.getAttribute('style')).toBeNull();
      expect(before.every((c) => c.getAttribute('style') === null)).toBe(true);
    })));
    it('Feature maps: every camera with its own map; a title click selects that map; no switch on a BEV map', () => withSettings(() => withTab('js/tabs/ext/featuremaps.js', {}, async (root, ctx) => {
      await until(() => root.querySelector('.fm-view canvas'), 'the view');
      expect(root.querySelector('[aria-label="Camera layout"]')).toBeNull();   // default selection: a BEV map
      const camBtn = /** @type {HTMLButtonElement} */ (root.querySelector('[aria-label="Camera feature maps"] button:not([disabled])'));
      camBtn.click();
      expect(root.querySelectorAll('.fm-view .cam').length).toBe(1);
      press(root, 'surround');
      const grid = /** @type {Element} */ (root.querySelector('.fm-view .cam-grid'));
      expect(placed(grid)).toEqual(RING);
      const rear = Array.from(grid.querySelectorAll('.cam-title')).find((t) => (t.textContent || '').startsWith('tv_rear'));
      expect(rear?.textContent).toContain('fm.tv_rear');
      /** @type {HTMLElement} */ (rear).click();
      expect(ctx.tabState('featuremaps').map).toBe('tv_rear_s16');
      const mode = (/** @type {string} */ label) => /** @type {any} */ (Array.from(root.querySelectorAll('[aria-label="View mode"] button')).find((x) => x.textContent === label)).click();
      mode('Δ previous frame');   // every camera gets its own difference, not only the selected one
      await until(() => Array.from(root.querySelectorAll('.fm-view .cam-title')).every((t) => (t.textContent || '').endsWith('Δ previous frame')), 'the five Δ maps');
      expect(placed(/** @type {Element} */ (root.querySelector('.fm-view .cam-grid')))).toEqual(RING);
      mode('Multiscale');         // no camera image there
      expect(root.querySelector('[aria-label="Camera layout"]')).toBeNull();
      mode('Overlay');
      press(root, 'normal');
      expect(root.querySelectorAll('.fm-view .cam').length).toBe(1);
    }, withCameraMaps)));
    it('Sensor Player: large, dragged and focused cameras all go into the grid and come back; no reaction after unmount', () => withSettings(async () => {
      /** @type {any} */ let left = null;
      await withTab('js/tabs/ext/player.js', {}, async (root, ctx) => {
        const grid = /** @type {HTMLElement} */ (await until(() => root.querySelector('.player-cams .cam') && root.querySelector('.player-cams'), 'the cameras'));
        const look = () => [grid.className, grid.getAttribute('style'), ...Array.from(root.querySelectorAll('.player-cams .cam')).map((c) => { const s = /** @type {HTMLElement} */ (c).style; return [c.className, s.gridRow, s.gridColumn, s.width, s.order].join(';'); })];
        const cells = () => Object.fromEntries(Array.from(grid.querySelectorAll('.cam')).map((c) => [c.querySelector('.cam-title-text')?.textContent, at(/** @type {HTMLElement} */ (c))]));
        const ts = ctx.tabState('player');
        await until(() => grid.classList.contains('hero-layout'), 'the large primary camera');
        const hero = look();
        press(root, 'surround');
        expect(cells()).toEqual(RING);
        expect([grid.classList.contains('hero-layout'), grid.querySelector('.cam-hero')]).toEqual([false, null]);
        press(root, 'normal');
        expect(look()).toEqual(hero);
        ts.camWidths = { tv_left: 200 };   // as after dragging a corner
        press(root, '360° strip');
        expect(Array.from(grid.querySelectorAll('.cam')).every((c) => /** @type {HTMLElement} */ (c).style.width === '')).toBe(true);
        press(root, 'normal');
        expect(grid.classList.contains('free-layout')).toBe(true);
        expect(Array.from(grid.querySelectorAll('.cam')).some((c) => /** @type {HTMLElement} */ (c).style.width === '200px')).toBe(true);
        ts.camFocus = 'tv_left';
        press(root, 'surround');           // leaves the focus
        expect(ts.camFocus).toBeNull();
        expect(cells()).toEqual(RING);
        left = { grid, before: look };
      }, (_data, ctx) => {                 // the player needs an API client; this one has no point sensors
        ctx.client = Object.assign(Object.create(ctx.client), { mode: 'api', artifactUrl: () => null, get: async (/** @type {string} */ path) => (path.endsWith('/sensors') ? { sensors: [], cameras: [] } : {}) });
      });
      const cls = left.grid.className;
      await CL.chooseLayout('list');
      expect(left.grid.className).toBe(cls);
    }));
    it('frames arriving do not replace the switch (a press during playback is not lost)', () => withSettings(async () => {
      const host = document.createElement('div');
      CL.updateSwitch(host, FULL);
      const button = host.querySelector('button');
      CL.updateSwitch(host, FULL.map((c) => ({ ...c })));   // the next frame
      expect(host.querySelector('button') === button).toBe(true);
      await CL.chooseLayout('ring');
      CL.updateSwitch(host, FULL);
      expect(host.querySelector('.seg-btn.on')?.textContent).toBe('surround');
      CL.updateSwitch(host, cams('fc1'));
      expect([host.hidden, host.children.length]).toEqual([true, 0]);
    }));
    it('camera gadget: one camera, or all of them in their places with the same boxes', () => withSettings(async () => {
      const client = new ApiClient({ mock: new MockBackend() });
      client.artifactUrl = () => 'data:image/gif;base64,R0lGODlhAQABAAAAACwAAAAAAQABAAA=';
      const store = createStore({ run: 'mock_baseline', seq: 'seq_0001', frame: 5 });
      const data = new DataService(client, store);
      const orig = data.bundle.bind(data);
      data.bundle = async (/** @type {any[]} */ ...a) => { const b = await /** @type {any} */ (orig)(...a); return { ...b, frame: { ...b.frame, cameras: b.frame.cameras.map((/** @type {any} */ c) => ({ ...c, image: `${c.id}.png` })) } }; };
      const el = document.createElement('div');
      document.body.append(el);
      const inst = await (await import(base + 'js/gadgets/g_camera.js')).mount(el, { store, client, data, bus: createEmitter() }, { openTab: () => {} });
      try {
        await inst.update({ run: 'mock_baseline', seq: 'seq_0001', frame: 5, selection: null, filters: null }, new AbortController().signal);
        const single = /** @type {HTMLElement} */ (el.querySelector('.gad-cam'));
        const grid = /** @type {HTMLElement} */ (el.querySelector('.gad-cam-grid'));
        expect([single.hidden, grid.hidden]).toEqual([false, true]);
        press(el, 'surround');
        expect([single.hidden, grid.hidden]).toEqual([true, false]);
        expect(placed(grid)).toEqual(RING);
        press(el, 'normal');
        expect([single.hidden, grid.hidden, grid.children.length]).toEqual([false, true, 0]);
      } finally { inst.unmount(); el.remove(); }
    }));
    it('camera dock: one image, or every camera image in its place; a broken image leaves only its own cell empty', () => withSettings(async () => {
      const { mountCameraDock } = await import(base + 'js/components/cameraDock.js');
      const PX = 'data:image/gif;base64,R0lGODlhAQABAAAAACwAAAAAAQABAAA=';
      const store = createStore({ run: 'r', seq: 's', frame: 1, tab: 'queries' });
      const frame = { cameras: FULL.map((c) => ({ ...c, image: c.id })) };
      const host = document.createElement('div');
      document.body.append(host);
      const dock = mountCameraDock(host, { store, data: { frame: async () => frame }, client: { artifactUrl: (/** @type {string} */ _r, /** @type {string} */ id) => (id === 'tv_left' ? 'data:image/png;base64,xx' : PX) }, navigate: () => {} });
      const grid = /** @type {HTMLElement} */ (host.querySelector('.cam-dock-grid'));
      const img = /** @type {HTMLImageElement} */ (host.querySelector('.cam-dock-img'));
      try {
        await until(() => !img.hidden, 'the single image');
        expect(grid.hidden).toBe(true);
        press(host, 'surround');
        await until(() => !grid.hidden, 'the grid');
        expect(img.hidden).toBe(true);
        const cells = Object.fromEntries(Array.from(grid.children).map((c) => [/** @type {HTMLImageElement} */ (c).alt, at(/** @type {HTMLElement} */ (c))]));
        expect(cells).toEqual({ fc1: '2/2', tv_front: '1/2', tv_right: '2/3', tv_rear: '3/2' });
        press(host, 'normal');
        await until(() => !img.hidden, 'the single image again');
        expect([grid.hidden, grid.children.length]).toEqual([true, 0]);
      } finally { dock.dispose(); host.remove(); }
    }));
  });

  describe('cameraLayout: overlays', () => {
    it('a box projects to the same image pixel whatever the size of the grid cell', async () => {
      const { CameraView } = await import(base + 'js/components/CameraView.js');
      const mock = new ApiClient({ mock: new MockBackend() });
      const store = createStore({ run: 'mock_baseline', seq: 'seq_0001', frame: 5 });
      const b = await new DataService(mock, store).bundle('mock_baseline', 'seq_0001', 5, { tensors: false });
      const cam = b.frame.cameras.find((/** @type {any} */ c) => c.id === 'tv_left');
      const box = { center: [2, 12, 0.8], size: [4, 2, 1.6], yaw: 0, color: '#f00', pick: 1 };
      const seen = [900, 240].map((w) => {
        const host = document.createElement('div');
        host.style.width = `${w}px`;
        document.body.append(host);
        const cv = new CameraView(host);
        cv.setCamera(cam, null);
        cv.setBoxes([box]);
        cv.draw();
        const p = cv.pickables[0];
        const out = { u: p.u, v: p.v, scale: cv.scale };
        cv.destroy();
        host.remove();
        return out;
      });
      expect([seen[0].u, seen[0].v]).toEqual([seen[1].u, seen[1].v]);
      expect(seen[0].scale).toBeCloseTo(900 / cam.image_size[0]);
      expect(seen[1].scale).toBeCloseTo(240 / cam.image_size[0]);
    });
  });
}
