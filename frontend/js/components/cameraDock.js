// @ts-check
/**
 * Workbench-wide camera dock: a small panel over a corner of the workspace that shows the FC1 camera image of the
 * current run / sequence / frame on every tab (visual debugging next to BEV, tensors, feature maps, labels, AEB).
 * One instance for the whole app, mounted once by main.js; tabs do not know about it.
 *
 * - Settings (all live): ui.camera_dock.enabled, .size (s|m|l), .collapsed, .corner, .camera (remembered id).
 * - Hidden on tabs that already show the camera images (Detections, Sensor Player) and on tabs without a frame
 *   (Settings, Run Control, ...), while a view is maximised, and without a run. Hidden = no requests at all.
 * - Follows the frame: stale loads are ignored, playback is throttled, the image of the previous frame stays until
 *   the next one is decoded (no flicker). The browser cache serves frames seen before.
 * - Failures stay inside the dock (small message); a tab never notices.
 * - Click on the image: opens the Sensor Player at the same frame.
 */
import { h, clear, isAbortError } from '../core/util.js';
import { settings } from '../core/settings.js';
import { bus } from '../core/events.js';
import {
  chooseCamera, cameraChoices, dockVisibility, loadDelay, frameKey, createLoadGate, dockTitle, dockMessage,
  sizeWidth, nextSize, nextCorner, oneOf, SIZE_ORDER, CORNERS, planSchedule, canApply, sameIds,
} from './cameraDock_logic.js';

/** @typedef {import('../tabs/registry.js').AppContext} AppContext */

const PREFIX = 'ui.camera_dock.';

/**
 * @param {HTMLElement} parent grid container (.app): the dock shares the workspace grid cell
 * @param {AppContext} ctx
 * @returns {{el: HTMLElement, isShown: () => boolean, toggle: () => void, dispose: () => void}}
 */
export function mountCameraDock(parent, ctx) {
  const { store, data, client } = ctx;
  const get = (/** @type {string} */ k, /** @type {any} */ d) => settings.get(PREFIX + k, d);
  const put = (/** @type {string} */ k, /** @type {any} */ v) => settings.put({ [PREFIX + k]: v }).catch((err) =>
    bus.emit('toast', { kind: 'error', message: `${PREFIX}${k}: ${err && err.message ? err.message : err}` }));

  const title = h('span', { class: 'cam-dock-title mono' }, 'camera');
  const select = /** @type {HTMLSelectElement} */ (h('select', { class: 'select cam-dock-select', 'aria-label': 'Dock camera', title: 'Camera shown in the dock (remembered)' }));
  const btnSize = h('button', { class: 'btn btn-icon', title: 'Dock size S / M / L', 'aria-label': 'Dock size' });
  const btnCorner = h('button', { class: 'btn btn-icon', title: 'Move the dock to the next corner', 'aria-label': 'Dock corner' }, '⌖');
  const btnFold = h('button', { class: 'btn btn-icon', title: 'Collapse / expand the dock', 'aria-label': 'Collapse dock' });
  const btnClose = h('button', { class: 'btn btn-icon', title: 'Hide the dock (key c brings it back)', 'aria-label': 'Hide camera dock' }, '✕');
  const img = /** @type {HTMLImageElement} */ (h('img', { class: 'cam-dock-img', alt: 'Camera image of the current frame', hidden: true, draggable: 'false' }));
  const msg = h('div', { class: 'cam-dock-msg' });
  const body = h('div', { class: 'cam-dock-body', role: 'button', tabindex: '0', title: 'Open the Sensor Player at this frame' }, img, msg);
  const el = h('section', { class: 'cam-dock', 'aria-label': 'Camera dock', hidden: true },
    h('header', { class: 'cam-dock-head' }, title, h('span', { class: 'spacer' }), select, btnSize, btnCorner, btnFold, btnClose),
    body);
  parent.append(el);

  // ---- state
  let disposed = false;
  /** @type {AbortController | null} */ let ctl = null;
  const gate = createLoadGate();
  /** @type {any} */ let timer = null;
  let lastLoadAt = -1e9;
  let shownKey = '';
  /** @type {string | null} */ let inFlightKey = null;
  /** @type {{probe: HTMLImageElement, done: () => void} | null} */ let curProbe = null;
  /** @type {string[]} */ let selectIds = [];
  let lastShown = false;
  const curKey = () => { const s = store.getState(); return frameKey(s.run, s.seq, s.frame); };
  /** Drop the image download of a superseded load. */
  function cancelProbe() {
    if (!curProbe) return;
    const { probe, done } = curProbe;
    curProbe = null;
    probe.onload = null; probe.onerror = null; probe.src = '';
    done();
  }
  /** @type {Set<string>} runs where some frame had a camera image */
  const runsWithImages = new Set();
  /** @type {Array<{id: string, image: string}>} */ let choices = [];

  const enabled = () => get('enabled', true) !== false;
  const maximized = () => document.documentElement.classList.contains('has-maximized');
  let covered = false;   // a camera gadget on the tab's rail shows the image (bus 'gadgets-shown'); the dock steps aside, key c still toggles the setting

  function visible() {
    const s = store.getState();
    return dockVisibility({ enabled: enabled(), tab: s.tab, run: s.run, seq: s.seq, maximized: maximized(), covered }).show;
  }

  /** @param {string} text */
  function showMessage(text) {
    img.hidden = true;
    img.removeAttribute('src');
    msg.textContent = text;
    msg.hidden = false;
    body.classList.add('is-empty');
  }

  function applyLayout() {
    const size = oneOf(get('size', 'm'), SIZE_ORDER, 'm');
    const corner = oneOf(get('corner', 'br'), CORNERS, 'br');
    const collapsed = get('collapsed', false) === true;
    el.style.width = `${sizeWidth(size)}px`;
    el.dataset.corner = corner;
    el.classList.toggle('is-collapsed', collapsed);
    btnSize.textContent = size.toUpperCase();
    btnFold.textContent = collapsed ? '▣' : '▁';
    btnFold.setAttribute('aria-label', collapsed ? 'Expand dock' : 'Collapse dock');
    body.hidden = collapsed;
  }

  function applyVisibility() {
    const show = visible();
    el.hidden = !show;
    if (show !== lastShown) { lastShown = show; bus.emit('camera-dock-visible', show); }
    if (!show) {
      stopLoading();
      shownKey = '';
      return;
    }
    schedule();
  }

  function stopLoading() {
    if (timer) { clearTimeout(timer); timer = null; }
    if (ctl) ctl.abort();
    gate.cancel();
    cancelProbe();
    inFlightKey = null;
  }

  function schedule() {
    if (disposed || !visible() || get('collapsed', false) === true) return;
    const s = store.getState();
    const plan = planSchedule({ curKey: curKey(), shownKey, inFlightKey, playing: s.playing });
    if (plan === 'settle') { stopLoading(); return; }
    if (plan === 'defer' || plan === 'keep') return;
    const playing = s.playing;
    // idle: debounce (restart the timer); playing: throttle (keep the pending timer)
    if (timer && playing) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => { timer = null; void load(); }, loadDelay({ now: performance.now(), lastLoadAt, playing }));
  }

  async function load() {
    if (disposed || !visible()) return;
    const s = store.getState();
    const { run, seq, frame } = s;
    if (!run || !seq) return;
    lastLoadAt = performance.now();
    if (ctl) ctl.abort();
    cancelProbe();
    ctl = new AbortController();
    const signal = ctl.signal;
    const token = gate.begin();
    const key = frameKey(run, seq, frame);
    inFlightKey = key;
    try {
      const fr = await data.frame(run, seq, frame, signal);
      if (!gate.isCurrent(token) || disposed) return;
      if (!canApply({ curKey: curKey(), key, playing: store.getState().playing })) return;
      const cams = (fr && fr.cameras) || [];
      choices = cameraChoices(cams);
      const pick = chooseCamera(cams, String(get('camera', '') || ''));
      renderSelect(pick ? pick.id : null);
      if (!pick) {
        shownKey = key;
        title.textContent = dockTitle(seq, frame);
        showMessage(dockMessage('no-images', runsWithImages.has(run)));
        return;
      }
      const url = client.artifactUrl(run, pick.image);
      if (!url) { shownKey = key; showMessage(dockMessage('no-url')); return; }
      runsWithImages.add(run);
      await show(url, token, key, run, seq, frame);
    } catch (err) {
      if (isAbortError(err) || !gate.isCurrent(token) || disposed) return;
      shownKey = key;
      showMessage(dockMessage('frame-error'));
    } finally {
      if (gate.isCurrent(token) && !disposed) {
        inFlightKey = null;
        schedule();   // playback moved on while this one loaded: one more load for the latest frame
      }
    }
  }

  /** Decode off-DOM, swap in only when still the newest request. */
  function show(/** @type {string} */ url, /** @type {number} */ token, /** @type {string} */ key, /** @type {string} */ run, /** @type {string} */ seq, /** @type {number} */ frame) {
    return new Promise((resolve) => {
      const probe = new Image();
      curProbe = { probe, done: () => resolve(undefined) };
      probe.onload = () => {
        curProbe = null;
        if (gate.isCurrent(token) && !disposed && canApply({ curKey: curKey(), key, playing: store.getState().playing })) {
          title.textContent = dockTitle(seq, frame);
          img.src = url;
          img.hidden = false;
          msg.hidden = true;
          body.classList.remove('is-empty');
          shownKey = key;
        }
        resolve(undefined);
      };
      probe.onerror = () => {
        curProbe = null;
        if (gate.isCurrent(token) && !disposed) {
          shownKey = key;
          title.textContent = dockTitle(seq, frame);
          showMessage(`${dockMessage('load-error')} (${run})`);
        }
        resolve(undefined);
      };
      probe.src = url;
    });
  }

  /** @param {string | null} activeId */
  function renderSelect(activeId) {
    select.disabled = choices.length < 2;
    const ids = choices.map((c) => c.id);
    if (!sameIds(ids, selectIds)) {   // rebuilt only when the camera list changes: an open dropdown survives playback
      selectIds = ids;
      clear(select);
      for (const c of choices) select.append(h('option', { value: c.id }, c.id));
    }
    if (activeId && select.value !== activeId) select.value = activeId;
  }

  // ---- events
  select.addEventListener('change', () => { void put('camera', select.value); });
  btnSize.addEventListener('click', () => { void put('size', nextSize(get('size', 'm'))); });
  btnCorner.addEventListener('click', () => { void put('corner', nextCorner(get('corner', 'br'))); });
  btnFold.addEventListener('click', () => { void put('collapsed', !(get('collapsed', false) === true)); });
  btnClose.addEventListener('click', () => { void put('enabled', false); });
  const open = () => { if (store.getState().tab !== 'player') ctx.navigate('player'); };
  body.addEventListener('click', open);
  body.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });

  const unsubStore = store.subscribe(() => { applyVisibility(); }, (s) => [s.run, s.seq, s.frame, s.tab, s.playing]);
  const offSettings = settings.on(PREFIX, (k) => {
    applyLayout();
    if (k === `${PREFIX}camera`) { stopLoading(); shownKey = ''; }   // a load in flight may have picked the old camera
    applyVisibility();
    if (k === `${PREFIX}collapsed`) { shownKey = ''; schedule(); }
  });
  // "Reload data" (main.js): forget what is shown and load the current frame's image again
  const offReload = bus.on('data-reloaded', () => { stopLoading(); shownKey = ''; applyVisibility(); schedule(); });
  const offCovered = bus.on('gadgets-shown', (/** @type {any} */ e) => { covered = !!(e && e.camera); applyVisibility(); });
  const mo = new MutationObserver(() => applyVisibility());
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  applyLayout();
  applyVisibility();

  return {
    el,
    isShown: () => lastShown,
    toggle: () => {
      const on = !enabled();
      void put('enabled', on);
      const s = store.getState();
      const v = dockVisibility({ enabled: on, tab: s.tab, run: s.run, seq: s.seq, maximized: maximized(), covered });
      bus.emit('toast', { kind: 'info', message: !on ? 'camera dock off' : v.show ? 'camera dock on' : 'camera dock on (shown on frame tabs; hidden here)' });
    },
    dispose: () => {
      disposed = true;
      unsubStore();
      offSettings();
      offReload();
      offCovered();
      mo.disconnect();
      stopLoading();
      el.remove();
    },
  };
}
