// @ts-check
/**
 * Gadget "Camera (FC1 + boxes)": the camera image of the current frame with the detection / GT boxes the filters let through and the
 * selection highlighted, on any tab. A box click is a linked selection (the same applyPick as the Detections tab); the title opens the
 * Sensor Player at this frame. The camera is the one remembered by the camera dock (ui.camera_dock.camera), with a selector here.
 * The frame comes from DataService.bundle (the shared ApiClient cache), so playing and stepping back cost nothing extra.
 */
import { h, clear } from '../core/util.js';
import { settings } from '../core/settings.js';
import { CameraView } from '../components/CameraView.js';
import { frameCameraBoxes, visibleObjects } from '../components/scene.js';
import { chooseCamera, cameraChoices, sameIds } from '../components/cameraDock_logic.js';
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
  el.append(h('div', { class: 'gad-cam-bar' }, select), msg, host);
  const view = new CameraView(host, { onPick: (p) => applyPick(ctx, bundle, p), onClickTitle: () => api.openTab('player') });
  host.hidden = true;

  /** @param {string} text */
  const say = (text) => { msg.textContent = text; msg.hidden = !text; host.hidden = !!text; };
  select.addEventListener('change', () => {
    settings.put({ [CAMERA_KEY]: select.value }).catch((e) => ctx.bus.emit('toast', { kind: 'error', message: `${CAMERA_KEY}: ${e && e.message ? e.message : e}` }));
    paint(select.value);
  });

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
    if (!pick) { say(cams.length ? 'no camera image for this frame' : 'no camera in this frame'); return; }
    select.value = pick.id;
    const cam = cams.find((/** @type {any} */ c) => c.id === pick.id);
    const s = { ...ctx.store.getState(), ...state };
    const vis = visibleObjects(b, s);
    say('');
    view.setCamera(cam, ctx.client.artifactUrl(b.run, cam.image), `f${b.index}`);
    view.setBoxes(frameCameraBoxes(b, s, vis));
  }

  return {
    async update(snap, signal) {
      if (disposed) return;
      if (!snap.run) { say('pick a run'); return; }
      if (!snap.seq) { say('pick a sequence'); return; }
      const b = await ctx.data.bundle(snap.run, snap.seq, snap.frame, { signal, tensors: false });
      if (signal.aborted || disposed) return;
      bundle = b;
      state = {};
      if (snap.filters) state.filters = snap.filters;
      if (snap.selection) { state.selectedDet = snap.selection.det; state.selectedGt = snap.selection.gt; }
      paint(String(settings.get(CAMERA_KEY, '') || ''));
    },
    resize() { view.requestDraw(); },
    /** The camera view (tests drive a pick through it). */
    view,
    unmount() {
      disposed = true;
      view.destroy();
      clear(el);
    },
  };
}
