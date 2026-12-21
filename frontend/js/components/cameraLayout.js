// @ts-check
/**
 * Camera layout choice shared by every view that shows camera images: normal | surround | 360 strip.
 * The rules (which camera goes where) are in tabs/surround_logic.js; this module holds the one preference, the switch
 * and the grid. It never touches what is drawn in a camera: every view keeps its own CameraView / SensorCamera and
 * overlays, only the grid cell changes, so projected boxes and points stay correct.
 *
 * One preference for the workbench (setting `ui.camera_layout`): a choice in one tab applies in all of them and survives
 * a reload. "normal" is each view's own usual arrangement. Only frames with tv_* cameras get the switch or the grid.
 */
import { h } from '../core/util.js';
import { settings } from '../core/settings.js';
import { bus } from '../core/events.js';
import { labelText } from '../core/labels.js';
import { segmented } from './ui.js';
import { LAYOUTS, LAYOUT_OPTIONS, hasSurround, effectiveLayout, surroundLayout, gridStyle, cellStyle, missingText } from '../tabs/surround_logic.js';

export const LAYOUT_KEY = 'ui.camera_layout';

/** @typedef {'list' | 'ring' | 'strip'} LayoutId */
/** @typedef {Array<{id: string}> | null | undefined} Cameras */

/** Choice that is not (yet) the saved value: being saved, not savable, or from a restored session. @type {LayoutId | null} */
let chosen = null;
let saving = 0;
/** @type {Set<() => void>} */
const listeners = new Set();
/** @type {LayoutId | null} */
let announced = null;

/** @param {unknown} v @returns {v is LayoutId} */
const valid = (v) => typeof v === 'string' && LAYOUTS.includes(v);

/** The layout to use now (surroundLayout() turns it into `list` for a frame without tv_* cameras). @returns {LayoutId} */
export function currentLayout() {
  const v = chosen ?? settings.get(LAYOUT_KEY, 'list');
  return valid(v) ? v : 'list';
}

/** Do these cameras go into a surround grid now? @param {Cameras} cameras */
export function isSurround(cameras) { return effectiveLayout(currentLayout(), cameras) !== 'list'; }

function announce() {
  const v = currentLayout();
  if (v === announced) return;
  announced = v;
  for (const fn of Array.from(listeners)) {
    try { fn(); } catch (e) { console.error('camera layout listener', e); }
  }
}

settings.on(LAYOUT_KEY, () => {
  if (!saving) chosen = null;   // the effective value changed (Settings tab, workbench layout): it wins
  announce();
});

/** Use a layout without saving it (a restored session), until the next choice. @param {unknown} v */
export function showLayout(v) {
  if (!valid(v)) return;
  announced = currentLayout();
  chosen = v;
  announce();
}

/** The user's choice: shown at once in every view, then saved. A failed save is reported and the choice stays until reload. @param {LayoutId} v */
export async function chooseLayout(v) {
  showLayout(v);
  saving += 1;
  try {
    await settings.put({ [LAYOUT_KEY]: v });
  } catch (e) {
    const err = /** @type {any} */ (e);
    bus.emit('toast', { kind: 'error', message: `${LAYOUT_KEY}: ${err && err.message ? err.message : err}` });
  } finally {
    saving -= 1;
    if (!saving && settings.get(LAYOUT_KEY, 'list') === chosen) chosen = null;
  }
}

/** Called after every change of currentLayout(). @param {() => void} fn @returns {() => void} unsubscribe */
export function onLayoutChange(fn) {
  if (!listeners.size) announced = currentLayout();
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

/**
 * The switch (as in the Detections toolbar), or null when the frame has no tv_* cameras.
 * @param {Cameras} cameras @param {string} [normalTitle] tooltip of "normal" where it is not a one-column list
 * @returns {HTMLElement | null}
 */
export function layoutSwitch(cameras, normalTitle) {
  if (!hasSurround(cameras)) return null;
  const now = currentLayout();
  const miss = missingText(surroundLayout(cameras, now === 'list' ? 'ring' : now));
  const options = normalTitle ? LAYOUT_OPTIONS.map((o) => (o.value === 'list' ? { ...o, title: normalTitle } : o)) : LAYOUT_OPTIONS;
  return h('span', { class: 'field cam-layout', title: miss || null },
    h('span', { class: 'fb-label' }, labelText('surround', 'cameras')),
    segmented(options, now, (v) => { void chooseLayout(/** @type {LayoutId} */ (v)); }, 'Camera layout'),
    miss ? h('span', { class: 'dim' }, miss) : null);
}

/**
 * Keep the switch in `host`, hidden without tv_* cameras. Rebuilt only when it would differ, so frames arriving during
 * playback never replace a button that is being pressed or has the focus.
 * @param {HTMLElement} host @param {Cameras} cameras @param {string} [normalTitle]
 */
export function updateSwitch(host, cameras, normalTitle) {
  const key = hasSurround(cameras) ? `${currentLayout()}|${(cameras || []).map((c) => c.id).join(',')}` : '';
  if (host.dataset.layoutKey === key) return;
  host.dataset.layoutKey = key;
  const sw = layoutSwitch(cameras, normalTitle);
  host.replaceChildren(...(sw ? [sw] : []));
  host.hidden = !sw;
}

/**
 * Turn `host` into the grid of the current layout, or back into its normal arrangement. Owns the host's inline style.
 * @param {HTMLElement} host @param {Cameras} cameras every camera of the frame, so a camera keeps its place when a view shows only some
 * @returns {{surround: boolean, place: (root: HTMLElement, id: string) => void}}
 */
export function applyGrid(host, cameras) {
  const sl = surroundLayout(cameras, currentLayout());
  const surround = sl.layout !== 'list';
  host.classList.toggle('cam-grid-surround', surround);
  if (surround) host.setAttribute('style', gridStyle(sl)); else host.removeAttribute('style');
  return {
    surround,
    place: (root, id) => {
      const cell = sl.cells.find((c) => c.id === id);
      if (cell) root.setAttribute('style', cellStyle(cell)); else root.removeAttribute('style');
    },
  };
}

/** Identifies a built grid: rebuild when it changes (camera count; in a surround layout also the layout and the ids). @param {Cameras} cameras */
export function gridKey(cameras) {
  const cams = cameras || [];
  const sl = surroundLayout(cams, currentLayout());
  return sl.layout === 'list' ? String(cams.length) : `${sl.layout}|${cams.map((c) => c.id).join(',')}`;
}
