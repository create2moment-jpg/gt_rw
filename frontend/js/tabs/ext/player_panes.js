// @ts-check
/**
 * Sizes of the panes on the player's stage: camera | bird's-eye view, camera / 3D view, views | facts. `paneSizes` is the arithmetic (no DOM),
 * `createPanes` the three dividers. A choice is a share, so it fits every window, and is kept in this browser; a double-click forgets it.
 */
import { h } from '../../core/util.js';
import { clamp, keyAction } from '../../components/SplitPane.js';

const KEY = 'gtwb.player.panes', SWAP_KEY = 'gtwb.player.swapped';
export const GAP = 8;
/** Limits of the shares. @type {Record<PaneName, [number, number]>} */
export const LIMITS = { cam: [0.15, 0.85], row: [0.15, 0.85], side: [0.12, 0.6] };
/** @typedef {'cam' | 'row' | 'side'} PaneName */
/** @typedef {Partial<Record<PaneName, number>>} Shares cam: of the width of the views, row: of their height, side: of the whole width */

/**
 * @param {{width: number, height: number, aspect: number | null, stacked: boolean, sideWidth: number | null, tall?: boolean}} o width: views and facts together,
 *   or the views alone when the facts have their own divider (`sideWidth` null); `stacked`: the 3D view is under the camera; `sideWidth`: the width of the facts nobody has chosen;
 *   `tall`: the picture is several cameras and takes more of the height until somebody moves the divider
 * @param {Shares} s
 * @returns {{side: number | null, cam: number, row: number | null, image: number | null}} pixels; row null: no camera, image: greatest width of the picture
 */
export function paneSizes({ width, height, aspect, stacked, sideWidth, tall = false }, s) {
  const side = sideWidth === null ? null : Math.round(s.side ? Math.max(220, clamp(s.side, ...LIMITS.side) * width) : sideWidth);
  const views = Math.max(1, width - (side === null ? 0 : side + GAP));
  const both = views - GAP;
  const own = aspect ? aspect * height * (tall ? 0.66 : 0.5) : both * 0.6;                                   // the camera takes the width its picture needs
  const cam = Math.round(s.cam ? clamp(s.cam, ...LIMITS.cam) * both : Math.max(320, Math.min(both * 0.68, own)));
  if (!aspect) return { side, cam, row: null, image: null };
  const most = stacked ? clamp(s.row || 0.75, ...LIMITS.row) * height : height;                 // the 3D view keeps a part of the height
  const row = Math.round(Math.min(cam / aspect, most));
  return { side, cam, row, image: Math.round(row * aspect) };
}

/** @returns {Shares} */
function read() {
  try {
    const x = JSON.parse(localStorage.getItem(KEY) || '{}') || {};
    return Object.fromEntries(Object.entries(x).filter(([k, v]) => k in LIMITS && Number.isFinite(v)));
  } catch { return {}; }
}

/**
 * The bird's-eye view and the 3D view change places; the choice is kept in this browser. The class `swapped` on `main` does the rest (styles).
 * @param {{main: HTMLElement, hosts: HTMLElement[], changed: (on: boolean) => void}} o hosts: the two views, each gets a button; changed: fit what is drawn to its new pane
 */
export function createSwap({ main, hosts, changed }) {
  let on = false;
  try { on = localStorage.getItem(SWAP_KEY) === 'on'; } catch { /* private window */ }
  const buttons = hosts.map((host) => {
    const b = h('button', { class: 'view-fs-btn view-swap-btn', type: 'button', title: 'Swap the bird\'s-eye view and the 3D view', 'aria-label': 'Swap the bird\'s-eye view and the 3D view', onclick: () => {
      on = !on;
      try { localStorage.setItem(SWAP_KEY, on ? 'on' : 'off'); } catch { /* kept while the tab is open */ }
      show();
      changed(on);
    } }, '⇄');
    host.append(b);
    return b;
  });
  const show = () => { main.classList.toggle('swapped', on); buttons.forEach((b) => b.setAttribute('aria-pressed', String(on))); };
  show();
}

/** @param {{changed: () => void}} o changed: lay the panes out again */
export function createPanes({ changed }) {
  const shares = read();
  const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(shares)); } catch { /* private window: kept while the tab is open */ } };

  /** @param {PaneName} name @param {string} label @param {(e: PointerEvent, g: HTMLElement) => number} at share under the pointer @param {(g: HTMLElement) => number} now */
  function grip(name, label, at, now) {
    const flat = name === 'row';
    const g = h('div', { class: `pane-grip pane-grip-${name}`, tabindex: '0', role: 'separator', 'aria-orientation': flat ? 'horizontal' : 'vertical', 'aria-label': `${label}: resize`,
      title: `${label}: drag to resize (or arrow keys), double-click for the usual size` });
    const set = (/** @type {number | null} */ v) => {
      if (v === null) delete shares[name]; else shares[name] = clamp(v, ...LIMITS[name]);
      changed();
      g.setAttribute('aria-valuenow', String(Math.round(now(g) * 100)));
    };
    /** @type {number | null} */ let pointer = null;
    g.addEventListener('pointerdown', (e) => {
      if (e.button) return;
      pointer = e.pointerId;
      try { g.setPointerCapture(e.pointerId); } catch { /* synthetic events have no capture */ }
      g.classList.add('dragging');
      e.preventDefault();
    });
    g.addEventListener('pointermove', (e) => { if (pointer === e.pointerId) set(at(e, g)); });
    const end = (/** @type {PointerEvent} */ e) => { if (pointer === e.pointerId) { pointer = null; g.classList.remove('dragging'); keep(); } };
    for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) g.addEventListener(t, /** @type {any} */ (end));
    g.addEventListener('dblclick', () => { set(null); keep(); });
    g.addEventListener('keydown', (e) => {
      const a = keyAction(e.key, e.shiftKey);
      if (a === null) return;
      e.preventDefault();
      e.stopPropagation();                                                                    // the arrows step frames elsewhere
      const dir = name === 'side' ? -1 : 1;                                                   // the facts are right of their divider
      const [lo, hi] = LIMITS[name];
      set(a === 'reset' ? null : a === 'min' ? lo : a === 'max' ? hi : now(g) + a * dir);
      keep();
    });
    return g;
  }
  const rect = (/** @type {HTMLElement} */ g) => /** @type {HTMLElement} */ (g.parentElement).getBoundingClientRect();
  const camOf = (/** @type {HTMLElement} */ g) => /** @type {HTMLElement} */ (/** @type {HTMLElement} */ (g.parentElement).querySelector('.stage-cam')).getBoundingClientRect();
  const viewsWidth = (/** @type {HTMLElement} */ g) => {
    const p = /** @type {HTMLElement} */ (g.parentElement), side = p.querySelector(':scope > .player-side');
    return rect(g).width - parseFloat(getComputedStyle(p).paddingRight || '0') - GAP - (side ? side.getBoundingClientRect().width + GAP : 0);
  };
  return {
    shares,
    cam: grip('cam', 'Left and right views', (e, g) => (e.clientX - rect(g).left - GAP / 2) / viewsWidth(g), (g) => camOf(g).width / viewsWidth(g)),
    row: grip('row', 'Camera and the view below it', (e, g) => (e.clientY - rect(g).top - GAP / 2) / rect(g).height, (g) => camOf(g).height / rect(g).height),
    side: grip('side', 'Views and facts', (e, g) => (rect(g).right - e.clientX - GAP / 2) / rect(g).width,
      (g) => (/** @type {HTMLElement} */ (/** @type {HTMLElement} */ (g.parentElement).querySelector('.player-side')).offsetWidth) / rect(g).width),
  };
}
