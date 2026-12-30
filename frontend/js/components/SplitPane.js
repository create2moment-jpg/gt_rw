// @ts-check
/**
 * SplitPane: two panes with a draggable divider. Mouse / touch drag (pointer events), keyboard (arrows, Shift = bigger step, Home / End =
 * limits), double-click (or Enter) resets to the default fraction. The fraction is the share of the first pane, clamped to [min, max].
 * The component knows nothing about layouts: it reports changes through ``onChange(fraction)`` (called on every change) and
 * ``onCommit(fraction)`` (at the end of a drag, after a key, after a reset), so the owner decides how to persist.
 */

/** @param {number} f @param {number} min @param {number} max */
export function clamp(f, min, max) {
  const lo = Math.min(min, max);
  const hi = Math.max(min, max);
  const v = Number(f);
  if (!Number.isFinite(v)) return Math.min(hi, Math.max(lo, (lo + hi) / 2));
  return Math.min(hi, Math.max(lo, v));
}

/** Fraction for a pointer position along the split. @param {number} pos @param {number} start @param {number} size @param {number} min @param {number} max */
export function fractionFromPointer(pos, start, size, min, max) {
  if (!(size > 0)) return clamp(0.5, min, max);
  return clamp((pos - start) / size, min, max);
}

/**
 * What a key does: a step (fraction delta), 'min', 'max', 'reset' or null.
 * @param {string} key @param {boolean} [shift] @param {boolean} [rtl]
 * @returns {number | 'min' | 'max' | 'reset' | null}
 */
export function keyAction(key, shift = false, rtl = false) {
  const step = shift ? 0.1 : 0.02;
  const sign = rtl ? -1 : 1;
  if (key === 'ArrowLeft' || key === 'ArrowUp') return -step * (key === 'ArrowLeft' ? sign : 1);
  if (key === 'ArrowRight' || key === 'ArrowDown') return step * (key === 'ArrowRight' ? sign : 1);
  if (key === 'Home') return 'min';
  if (key === 'End') return 'max';
  if (key === 'Enter') return 'reset';
  return null;
}

/**
 * @typedef {Object} SplitOptions
 * @property {HTMLElement} first
 * @property {HTMLElement} second
 * @property {'row' | 'column' | 'vertical'} [direction]  row: side by side (vertical divider); column (alias vertical): stacked, the divider moves up and down
 * @property {number} [fraction]  start value (default = defaultFraction)
 * @property {number} [defaultFraction]  value of a double-click / Enter reset (default 0.5)
 * @property {number} [min]
 * @property {number} [max]
 * @property {string} [label]  accessible name of the divider
 * @property {(fraction: number) => void} [onChange]
 * @property {(fraction: number) => void} [onCommit]
 */

/** @param {SplitOptions} o */
export function createSplit(o) {
  const dir = o.direction === 'column' || o.direction === 'vertical' ? 'column' : 'row';   // 'vertical' = stacked, same as 'column'
  const min = o.min ?? 0.15;
  const max = o.max ?? 0.85;
  const dflt = clamp(o.defaultFraction ?? 0.5, min, max);
  let frac = clamp(o.fraction ?? dflt, min, max);
  const handle = document.createElement('div');
  handle.className = 'split-handle';
  handle.tabIndex = 0;
  handle.setAttribute('role', 'separator');
  handle.setAttribute('aria-orientation', dir === 'row' ? 'vertical' : 'horizontal');
  handle.setAttribute('aria-label', o.label || 'Resize panes');
  handle.title = 'Drag or use the arrow keys to resize; double-click resets';
  const el = document.createElement('div');
  el.className = `split-pane split-${dir}`;
  o.first.classList.add('split-a');
  o.second.classList.add('split-b');
  el.append(o.first, handle, o.second);
  // the geometry is inline so the component works without the stylesheet (css/layouts.css only adds the look)
  el.style.cssText = `display:flex;flex-direction:${dir};width:100%;height:100%;min-width:0;min-height:0`;
  handle.style.cssText = 'flex:0 0 8px;touch-action:none';
  o.first.style.cssText += ';min-width:0;min-height:0';
  o.second.style.cssText += ';flex:1 1 0;min-width:0;min-height:0';

  const paint = () => {
    // on the pane itself, not as an inherited variable: the first pane may be a split of its own
    o.first.style.flex = `0 0 calc(${frac} * (100% - 8px))`;
    handle.setAttribute('aria-valuemin', String(Math.round(min * 100)));
    handle.setAttribute('aria-valuemax', String(Math.round(max * 100)));
    handle.setAttribute('aria-valuenow', String(Math.round(frac * 100)));
    handle.setAttribute('aria-valuetext', `${Math.round(frac * 100)} % first pane, ${100 - Math.round(frac * 100)} % second pane`);
  };
  /** @param {number} f @param {boolean} commit */
  const set = (f, commit) => {
    const next = clamp(f, min, max);
    const changed = next !== frac;
    frac = next;
    paint();
    if (changed && o.onChange) o.onChange(frac);
    if (commit && changed && o.onCommit) o.onCommit(frac);
  };
  paint();

  /** @type {number | null} */ let pointer = null;
  let startFrac = frac;
  /** @param {PointerEvent} e */
  const move = (e) => {
    const r = el.getBoundingClientRect();
    const hs = dir === 'row' ? handle.offsetWidth : handle.offsetHeight;
    const size = (dir === 'row' ? r.width : r.height) - hs;
    const start = (dir === 'row' ? r.left : r.top) + hs / 2;
    set(fractionFromPointer(dir === 'row' ? e.clientX : e.clientY, start, size, min, max), false);
  };
  handle.addEventListener('pointerdown', (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    pointer = e.pointerId;
    startFrac = frac;
    try { handle.setPointerCapture(e.pointerId); } catch { /* synthetic events have no capture */ }
    el.classList.add('dragging');
    e.preventDefault();
  });
  handle.addEventListener('pointermove', (e) => { if (pointer === e.pointerId) move(e); });
  const end = (/** @type {PointerEvent} */ e) => {
    if (pointer !== e.pointerId) return;
    pointer = null;
    el.classList.remove('dragging');
    if (o.onCommit && frac !== startFrac) o.onCommit(frac);   // a click without movement changes nothing
  };
  handle.addEventListener('pointerup', end);
  handle.addEventListener('lostpointercapture', end);
  handle.addEventListener('pointercancel', end);
  handle.addEventListener('dblclick', () => set(dflt, true));
  handle.addEventListener('keydown', (e) => {
    const rtl = getComputedStyle(el).direction === 'rtl' && dir === 'row';
    const a = keyAction(e.key, e.shiftKey, rtl);
    if (a === null) return;
    e.preventDefault();
    if (typeof a === 'number') set(frac + a, true);
    else if (a === 'min') set(min, true);
    else if (a === 'max') set(max, true);
    else set(dflt, true);
  });

  return {
    el, handle,
    getFraction: () => frac,
    /** @param {number} f @param {{silent?: boolean}} [opt] */
    setFraction(f, opt = {}) {
      if (opt.silent) { frac = clamp(f, min, max); paint(); } else set(f, false);
    },
    reset: () => set(dflt, true),
    destroy() { el.replaceWith(...[o.first, o.second]); },
  };
}
