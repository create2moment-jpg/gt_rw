// @ts-check
/**
 * The stage of the Sensor Player: with the sensor state on, one camera above the 3D view, the bird's-eye view beside them and the facts on
 * the right fill the tab; everything else sits in one section below. This module owns the arrangement (elements, sizes, which camera),
 * player.js draws. Off, the player looks as before.
 */
import { h } from '../../core/util.js';
import { createPanes, paneSizes } from './player_panes.js';
import { FC1_VIEWS, isFc1View } from '../../components/cameraDock_logic.js';
import { hasSurround, ringShape, surroundLayout, tvRole } from '../surround_logic.js';

const AROUND_KEY = 'gtwb.player.around';
/** The 3D view in the tall, narrow pane looks from further away, so that our car stays in the picture. */
const TALL = 1.6;

/**
 * @typedef {Object} StageEnv set once the views exist (`wire`)
 * @property {any} ss sensor_state_layer.js @property {any} rl result_layers.js (may be missing) @property {any} bev @property {any} orbit
 * @property {HTMLElement} tab @property {HTMLElement} body @property {HTMLElement} main
 * @property {HTMLElement} views the element that holds the views (`main`, or the first pane of a split)
 * @property {() => any} bundle @property {() => {x: number[], y: number[]}} bevExtent
 * @property {() => void} loadSide load the inspector @property {() => void} showBelow compute the section below
 * @property {() => void} renderAll @property {() => void} refreshViews
 * @property {() => string | null} primaryCam @property {() => void} syncFocus
 */

/** @param {{ctx: import('../registry.js').AppContext, ts: any, inspector: HTMLElement, below: HTMLElement[]}} o */
export function createStage({ ctx, ts, inspector, below }) {
  /** @type {StageEnv} */
  let env = /** @type {any} */ (null);
  const ring = h('div', { class: 'stage-ring', hidden: true });
  const cam = h('div', { class: 'stage-cam', hidden: true }, ring);
  /** All around: the surround cameras at their sides, the front camera (or the chosen crop of it) in the middle. */
  let around = false;
  try { around = localStorage.getItem(AROUND_KEY) === 'on'; } catch { /* private window */ }
  let middle = 'fc1';
  const frameCams = () => { const b = env.bundle(); return (b && b.frame.cameras) || []; };
  /** The ring of this frame, null while one camera is shown. */
  function ringNow() {
    const list = frameCams();
    if (!around || !hasSurround(list)) return null;
    const mid = list.some((/** @type {any} */ c) => c.id === middle) ? middle : 'fc1';
    return surroundLayout(list.filter((/** @type {any} */ c) => tvRole(c.id) !== null || c.id === mid), 'ring');
  }
  /** One camera (an id or auto), or all around. @param {string} id */
  function pick(id) {
    const on = id === 'around' || (around && isFc1View(id)) || (around && id === 'full');
    if (on && id !== 'around') middle = id === 'full' ? 'fc1' : id;
    if (!on) env.ss.setCamera(id === 'full' ? 'fc1' : id);
    if (on !== around) { around = on; try { localStorage.setItem(AROUND_KEY, on ? 'on' : 'off'); } catch { /* kept while the tab is open */ } }
    env.refreshViews();
  }
  const box = /** @type {HTMLDetailsElement} */ (h('details', { class: 'ss-sidebox plain', open: true, ontoggle: () => { if (stage.on) { ts.sideOpen = box.open; if (box.open) env.loadSide(); } } },
    h('summary', null, 'Sensor statistics and hints'), inspector));
  const side = h('div', { class: 'player-side' }, box);
  const more = /** @type {HTMLDetailsElement} */ (h('details', { class: 'player-more', open: true, ontoggle: () => { if (stage.on) { ts.moreOpen = more.open; if (more.open) env.showBelow(); } } },
    h('summary', { hidden: true }, 'All cameras, point statistics, sensor health, boxes table'), h('div', { class: 'player-more-body' }, below)));
  /** Says which of the two arrangements is on screen. */
  const tag = h('span', { class: 'stage-tag', role: 'status' });
  /** width : height of the picture on the stage as it is drawn (a rectified view has another shape than the camera) @type {number | null} */ let shape = null;
  const playing = () => ctx.store.getState().playing;
  const ro = new ResizeObserver(() => size());
  const panes = createPanes({ changed: () => size() });

  /** The stage fills what the bar and the table leave of the tab; the camera takes the width its image needs. */
  function size() {
    if (!stage.on) return;
    const { body, main, views } = env, b = env.bundle();
    let used = 18 + 34;                                                      // padding, the closed section below
    for (const e of /** @type {HTMLElement[]} */ (Array.from(body.children))) if (e !== main && e !== more && e.offsetHeight && !e.classList.contains('overlay')) used += e.offsetHeight + 8;
    const H = Math.max(env.ss.tableOpen() ? 260 : 420, body.clientHeight - used);     // the table needs rows to show: the views give way
    main.style.height = `${H}px`;
    const c = ((b && b.frame.cameras) || []).find((/** @type {any} */ x) => x.id === stage.camId);
    const own = views === main;                                              // else the facts have the divider of the layout
    const stacked = !main.classList.contains('one-view');                    // one view alone stands beside the camera
    const px = paneSizes({ width: own ? main.clientWidth : views.clientWidth - 4, height: H, aspect: c ? shape || c.image_size[0] / c.image_size[1] : null, stacked, sideWidth: own ? 340 : null, tall: !!ringNow() }, panes.shares);
    const put = (/** @type {string} */ name, /** @type {number | null} */ v) => (v === null ? views.style.removeProperty(name) : views.style.setProperty(name, `${v}px`));
    put('--stage-cam', px.cam);
    put('--stage-side', px.side);
    put('--stage-row', px.row);
    put('--stage-image', px.image);
  }

  /** Two frames: the view takes over the size of its pane at the end of the first. */
  const fitBev = () => requestAnimationFrame(() => requestAnimationFrame(() => { env.bev.fit(env.bevExtent()); stage.showSelected(); }));

  const stage = {
    on: false,
    /** camera on the stage @type {string | null} */
    camId: null,
    cam, side, more, size, tag,

    /** @param {'on' | 'opening' | ''} state */
    name(state) {
      tag.textContent = state === 'on' ? 'Sensor state view' : state === 'opening' ? 'Sensor state view · opening' : 'Raw sensor view';
      tag.title = state ? 'Camera, 3D and bird\'s-eye view with the stored facts and the boxes of the models. The button "Sensor state" changes to the raw sensor view'
        : 'Points, cameras and labels of the recording without stored facts or models. The button "Sensor state" changes to the other view';
      tag.classList.toggle('on', state === 'on');
    },

    /** @param {StageEnv} e */
    wire(e) {
      env = e;
      e.body.insertBefore(e.ss.setupHost, e.main);
      e.body.insertBefore(e.ss.bar, e.main);
      const layers = e.rl ? [e.rl.bar, e.rl.stripHost] : [];
      if (e.rl) { e.body.insertBefore(e.rl.bar, e.main); e.body.insertBefore(e.rl.stripHost, more); side.prepend(e.rl.panel); }
      e.body.insertBefore(e.ss.tableHost, more);
      e.views.append(panes.cam, panes.row);
      if (e.views === e.main) e.main.append(panes.side);
      side.insertBefore(e.ss.cardHost, e.rl ? e.rl.panel.nextSibling : side.firstChild);
      [e.body, ...layers, e.ss.bar, e.ss.setupHost, e.ss.tableHost].forEach((x) => ro.observe(x));
    },

    /** Switch between the stage and the usual arrangement. */
    apply() {
      const state = env.ss.stage(), on = state !== '', { main, orbit } = env;
      stage.name(state);
      if (on !== stage.on) {
        stage.on = on;
        env.tab.classList.toggle('stage', on);
        document.documentElement.toggleAttribute('data-player-stage', on);     // the workbench's own inspector makes room
        main.classList.toggle('player-stage', on);
        cam.hidden = !on;
        box.classList.toggle('plain', !on);
        box.open = on ? !!ts.sideOpen : true;
        /** @type {HTMLElement} */ (more.firstChild).hidden = !on;
        more.open = on ? !!ts.moreOpen : true;
        if (!on) main.style.height = ts.mainH ? `${ts.mainH}px` : '';
        if (on && !ts.stageSeen) { ts.stageSeen = true; Object.assign(orbit.cam, { yaw: Math.PI + 0.22, pitch: 0.34, dist: 36 * (main.classList.contains('swapped') ? TALL : 1), target: [18, -1, 0] }); }
        fitBev();      // a selected object far away stays in view (also after a new mount, e.g. a theme switch)
        if (env.bundle()) { env.renderAll(); env.showBelow(); env.loadSide(); }
      }
      if (env.rl) env.rl.sync();
      if (!on && env.bundle()) env.syncFocus();                // a selection from the address waited for the answer
      size();
    },

    /** The analyses below cost seconds on dense clouds: in the stage only while they are open, never while playing. */
    belowOff: () => stage.on && (!more.open || playing()),
    sideOff: () => stage.on && (!box.open || playing()),
    /** Whether a camera is drawn at all: one on the stage, the others only while the section below is open. @param {string} id */
    camShown: (id) => !stage.on || more.open || id === stage.camId || !!ringNow()?.cells.some((c) => c.id === id),

    /** The focus button of a camera: out of the ring to this camera alone, and back. @param {string} id */
    focus(id) { pick(ringNow() || !hasSurround(frameCams()) ? id : 'around'); },

    /** The bird's-eye view and the 3D view changed places: fit both to their new panes, once these have their size. @param {boolean} on */
    swapped(on) {
      size();
      if (stage.on) env.orbit.cam.dist *= on ? TALL : 1 / TALL;
      fitBev();
      env.refreshViews();
    },

    /** Range of the bird's-eye view: tall and narrow, the road ahead and what is right behind. */
    extent() {
      const half = 50, w = (half * env.bev.width) / Math.max(1, env.bev.height);
      return { x: [25 - half, 25 + half], y: [-w, w] };
    },

    /** A selected box outside the bird's-eye view: zoom out until it and our car are in it (the view stays otherwise). */
    showSelected() {
      const b = env.bundle(), g = b && b.fi.gtById.get(ctx.store.getState().selectedGt);
      if (!stage.on || playing() || !g) return;
      const v = env.bev.bounds(), [x, y] = g.center, side2 = Math.max(10, Math.abs(y) + 5), x0 = Math.min(0, x) - 8;
      if (x > v.xmin && x < v.xmax && y > v.ymin && y < v.ymax) return;
      env.bev.fit({ x: [x0, x0 + Math.abs(x) + 20], y: [-side2, side2] });
    },

    /** The chosen camera above the 3D view with a switch for the others; the rest is an even grid in `grid`. @param {any[]} cams @param {HTMLElement} grid */
    placeCams(cams, grid) {
      const list = frameCams(), now = ringNow();
      ring.hidden = !now;
      grid.classList.remove('hero-layout', 'free-layout', 'focused');
      grid.style.gridTemplateColumns = '';
      const aspect = (/** @type {string | null} */ id) => {
        const cv = cams[list.findIndex((/** @type {any} */ c) => c.id === id)], s = cv && cv.cam && cv.cam.image_size;
        return s ? s[0] / s[1] : null;
      };
      const form = now && ringShape(now, aspect), wide = form ? form.aspect : aspect(stage.camId);
      if (form) ring.style.gridTemplateColumns = form.columns.map((x) => `minmax(0, ${x.toFixed(3)}fr)`).join(' ');
      if (wide && shape !== wide) { shape = wide; size(); }
      cams.forEach((cv, k) => {
        const id = list[k] && list[k].id, cell = now && now.cells.find((c) => c.id === id);
        const to = cell ? ring : !now && id === stage.camId ? cam : grid;
        if (cv.root.parentNode !== to) to.append(cv.root);
        cv.root.hidden = false;
        cv.root.classList.remove('cam-hero');
        Object.assign(cv.root.style, { width: '', order: '', gridColumn: cell ? String(cell.col) : '', gridRow: cell ? String(cell.row) : '' });
        cv.root.style.setProperty('--ring-share', cell && form ? `${((form.share.get(id) ?? 1) * 100).toFixed(1)}%` : '100%');
        if (cell) cv.root.dataset.side = cell.role === 'center' ? String(id).replace(/_/g, ' ') : cell.role; else delete cv.root.dataset.side;
      });
      const judged = env.ss.judged(), auto = !now && env.ss.camera() === 'auto';
      const shown = now ? now.cells.find((c) => c.role === 'center')?.id ?? '' : String(stage.camId);
      const views = list.some((/** @type {any} */ c) => c.id === 'fc1') && list.some((/** @type {any} */ c) => isFc1View(c.id));
      const sig = `${list.map((/** @type {any} */ c) => c.id)}|${shown}|${auto}|${!!now}`;
      if (cam.dataset.sig === sig) return;
      cam.dataset.sig = sig;
      cam.querySelector('.stage-cams')?.remove();
      cam.append(h('div', { class: 'stage-cams', role: 'group', 'aria-label': 'Camera' },
        h('button', { type: 'button', class: auto ? 'on' : '', 'aria-pressed': String(auto), title: 'The camera that sees the selected object best', onclick: () => pick('auto') }, 'auto'),
        hasSurround(list) ? h('button', { type: 'button', class: now ? 'on' : '', 'aria-pressed': String(!!now), title: 'All around: front above, left and right at the sides, rear below, fc1 in the middle. The button ⤢ on a picture shows that camera alone', onclick: () => pick('around') }, 'all around') : null,
        list.filter((/** @type {any} */ c) => !now && !(views && isFc1View(c.id))).map((/** @type {any} */ c) => h('button', { type: 'button', class: `${!now && (c.id === shown || (views && c.id === 'fc1' && isFc1View(shown))) ? 'on' : ''}${auto && c.id === stage.camId ? ' auto' : ''}`, 'aria-pressed': String(!now && c.id === shown),
          title: judged.length && !judged.includes(c.id) ? `${c.id}: the stored visibility was judged for ${judged.join(', ')}, not for this camera` : c.id, onclick: () => pick(c.id) }, String(c.id).replace(/_/g, ' '))),
        views && (shown === 'fc1' || isFc1View(shown)) ? h('span', { class: 'stage-fc1', role: 'group', 'aria-label': 'View of the front camera' }, FC1_VIEWS.filter(([id]) => list.some((/** @type {any} */ c) => c.id === id)).map(([id, t, title]) =>
          h('button', { type: 'button', class: id === shown ? 'on' : '', 'aria-pressed': String(id === shown), title, onclick: () => pick(id === 'fc1' ? 'full' : id) }, t))) : null));
      size();
    },

    destroy() {
      ro.disconnect();
      document.documentElement.removeAttribute('data-player-stage');
    },
  };
  return stage;
}
