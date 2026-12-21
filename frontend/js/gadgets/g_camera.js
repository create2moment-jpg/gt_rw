// @ts-check
/**
 * Gadget "Camera (FC1 + boxes)": the camera image of the current frame with the detection / GT boxes the filters let through and the
 * selection highlighted, on any tab. A box click is a linked selection (the same applyPick as the Detections tab); the title opens the
 * Sensor Player at this frame. The camera is the one remembered by the camera dock (ui.camera_dock.camera), with a selector here.
 * Runs with surround (tv_*) cameras also get the shared camera layout switch: surround / strip show every camera here.
 * The frame comes from DataService.bundle (the shared ApiClient cache), so playing and stepping back cost nothing extra.
 */
import { h, clear } from '../core/util.js';
import { settings } from '../core/settings.js';
import { CameraView } from '../components/CameraView.js';
import { frameCameraBoxes, visibleObjects } from '../components/scene.js';
import { chooseCamera, cameraChoices, sameIds } from '../components/cameraDock_logic.js';
import { applyGrid, gridKey, onLayoutChange, updateSwitch } from '../components/cameraLayout.js';
import { applyPick } from '../tabs/_shared.js';

const CAMERA_KEY = 'ui.camera_dock.camera';

/** @type {import('./registry.js').GadgetModule['mount']} */
export function mount(el, ctx, api) {
  /** @type {any} */ let bundle = null;
  /** What the snapshot said about filters and selection (merged over the store state when drawing). @type {Record<string, any>} */ let state = {};
  /** @type {string[]} */ let ids = [];
  let disposed = false;
  const select = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Gadget camera', title: 'Camera shown here (remembered, shared with the camera dock)', disabled: true }));
  const msg = h('div', { class: 'gad-msg' }, 'loading…');
  const host = h('div', { class: 'gad-cam' });
  const layoutHost = h('div', { class: 'cam-layout-bar', hidden: true });
  const grid = h('div', { class: 'cam-grid gad-cam-grid', hidden: true });   // surround / strip: every camera
  /** @type {CameraView[]} */ let gridViews = [];
  let gridBuilt = '';
  el.append(h('div', { class: 'gad-cam-bar' }, select, layoutHost), msg, host, grid);
  const view = new CameraView(host, { onPick: (p) => applyPick(ctx, bundle, p), onClickTitle: () => api.openTab('player') });
  host.hidden = true;

  /** @param {string} text */
  const say = (text) => { msg.textContent = text; msg.hidden = !text; host.hidden = !!text; grid.hidden = true; };
  select.addEventListener('change', () => {
    settings.put({ [CAMERA_KEY]: select.value }).catch((e) => ctx.bus.emit('toast', { kind: 'error', message: `${CAMERA_KEY}: ${e && e.message ? e.message : e}` }));
    paint(select.value);
  });

  function clearGrid() {
    gridViews.forEach((v) => v.destroy());
    gridViews = [];
    gridBuilt = '';
  }

  /** Surround / strip: every camera in its place; false = the normal single camera. @param {any} b @param {any[]} cams @param {any[]} boxes */
  function paintGrid(b, cams, boxes) {
    const { surround, place } = applyGrid(grid, cams);
    grid.hidden = !surround;
    host.hidden = surround;
    select.hidden = surround;
    if (!surround) { clearGrid(); return false; }
    const key = gridKey(cams);
    if (key !== gridBuilt) {
      clearGrid();
      gridBuilt = key;
      gridViews = cams.map((c) => {
        const cv = new CameraView(grid, { onPick: (p) => applyPick(ctx, bundle, p), onClickTitle: () => api.openTab('player') });
        place(cv.root, c.id);
        return cv;
      });
    }
    gridViews.forEach((cv, i) => {
      cv.setCamera(cams[i], ctx.client.artifactUrl(b.run, cams[i].image));
      cv.setBoxes(boxes);
    });
    return true;
  }

  /** @param {string} preferred */
  function paint(preferred) {
    if (!bundle) return;
    const b = bundle;
    const cams = b.frame.cameras || [];
    const choices = cameraChoices(cams);
    const pick = chooseCamera(cams, preferred);
    if (!sameIds(choices.map((c) => c.id), ids)) {
      ids = choices.map((c) => c.id);
      clear(select);
      for (const id of ids) select.append(h('option', { value: id }, id));
    }
    select.disabled = ids.length < 2;
    updateSwitch(layoutHost, cams, 'One camera, chosen in the list');
    if (!pick) { say(cams.length ? 'no camera image for this frame' : 'no camera in this frame'); return; }
    select.value = pick.id;
    const cam = cams.find((/** @type {any} */ c) => c.id === pick.id);
    const s = { ...ctx.store.getState(), ...state };
    const vis = visibleObjects(b, s);
    const boxes = frameCameraBoxes(b, s, vis);
    say('');
    if (paintGrid(b, cams, boxes)) return;
    view.setCamera(cam, ctx.client.artifactUrl(b.run, cam.image), `f${b.index}`);
    view.setBoxes(boxes);
  }
  const offLayout = onLayoutChange(() => paint(String(settings.get(CAMERA_KEY, '') || '')));

  return {
    async update(snap, signal) {
      if (disposed) return;
      if (!snap.run || !snap.seq) {
        bundle = null;   // a later layout or camera choice must not bring the old frame back
        updateSwitch(layoutHost, null);
        say(snap.run ? 'pick a sequence' : 'pick a run');
        return;
      }
      const b = await ctx.data.bundle(snap.run, snap.seq, snap.frame, { signal, tensors: false });
      if (signal.aborted || disposed) return;
      bundle = b;
      state = {};
      if (snap.filters) state.filters = snap.filters;
      if (snap.selection) { state.selectedDet = snap.selection.det; state.selectedGt = snap.selection.gt; }
      paint(String(settings.get(CAMERA_KEY, '') || ''));
    },
    resize() { view.requestDraw(); gridViews.forEach((v) => v.requestDraw()); },
    /** The camera view (tests drive a pick through it). */
    view,
    unmount() {
      disposed = true;
      offLayout();
      clearGrid();
      view.destroy();
      clear(el);
    },
  };
}
