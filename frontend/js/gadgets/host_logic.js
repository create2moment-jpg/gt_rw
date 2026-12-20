// @ts-check
/**
 * Gadgets, pure rules (no DOM, no network): the placement strings of a layout ("<id>[:s|m|l]"), add / remove / move / resize with the limit of
 * four, which store keys a set of gadgets listens to, and the throttle plan of one gadget. The throttle itself is the camera dock's
 * (components/cameraDock_logic.js): idle debounce, a minimum gap while playing, one update in flight, newest frame wins.
 */
import { planSchedule, frameKey } from '../components/cameraDock_logic.js';

/** Same pattern and limit as the backend (layouts/model.py GADGET_RE, MAX_GADGETS). */
export const GADGET_RE = /^([a-z][a-z0-9_]{0,31})(?::([sml]))?$/;
export const MAX_GADGETS = 4;
export const SIZES = /** @type {const} */ (['s', 'm', 'l']);
/** Body height in px per size. */
export const SIZE_PX = /** @type {Record<string, number>} */ ({ s: 180, m: 280, l: 420 });
/** Updates that fail this many times in a row stop until Retry. */
export const MAX_FAILS = 3;

/** @typedef {'s' | 'm' | 'l'} Size */
/** @typedef {{id: string, size: Size | null}} Placement  size null = the gadget's default */

/** @param {unknown} v @returns {v is string} */
export function isGadgetId(v) {
  return typeof v === 'string' && /^[a-z][a-z0-9_]{0,31}$/.test(v);
}

/** @param {unknown} v @returns {Placement | null} */
export function parseGadget(v) {
  const m = typeof v === 'string' ? GADGET_RE.exec(v) : null;
  return m ? { id: m[1], size: /** @type {Size | null} */ (m[2] || null) } : null;
}

/** @param {string} id @param {Size | null} [size] */
export function formatGadget(id, size) {
  return size ? `${id}:${size}` : id;
}

/** Valid placements of a layout list: bad entries and repeated ids are dropped, at most MAX_GADGETS. @param {unknown} list @returns {Placement[]} */
export function parseList(list) {
  /** @type {Placement[]} */ const out = [];
  if (!Array.isArray(list)) return out;
  for (const item of list) {
    const p = parseGadget(item);
    if (!p || out.some((x) => x.id === p.id)) continue;
    if (out.length >= MAX_GADGETS) break;
    out.push(p);
  }
  return out;
}

/** @param {Placement[]} ps @returns {string[]} */
export function formatList(ps) {
  return ps.map((p) => formatGadget(p.id, p.size));
}

/** @param {unknown} size @param {Size} dflt @returns {Size} */
export function sizeOrDefault(size, dflt) {
  return size === 's' || size === 'm' || size === 'l' ? size : dflt;
}

/** @param {Size} size */
export function nextSize(size) {
  return SIZES[(SIZES.indexOf(size) + 1) % SIZES.length];
}

/** @param {unknown} list @param {string} id @returns {{ok: boolean, reason: 'ok' | 'invalid' | 'duplicate' | 'limit'}} */
export function canAdd(list, id) {
  if (!isGadgetId(id)) return { ok: false, reason: 'invalid' };
  const ps = parseList(list);
  if (ps.some((p) => p.id === id)) return { ok: false, reason: 'duplicate' };
  if (ps.length >= MAX_GADGETS) return { ok: false, reason: 'limit' };
  return { ok: true, reason: 'ok' };
}

/** New list with ``id`` added at the end; the same array when it cannot be added. @param {string[]} list @param {string} id @param {Size} size */
export function addGadget(list, id, size) {
  if (!canAdd(list, id).ok) return list;
  return [...formatList(parseList(list)), formatGadget(id, size)];
}

/** @param {string[]} list @param {string} id */
export function removeGadget(list, id) {
  const ps = parseList(list);
  return ps.some((p) => p.id === id) ? formatList(ps.filter((p) => p.id !== id)) : list;
}

/** Move one gadget up (-1) or down (+1); the same array at the ends. @param {string[]} list @param {string} id @param {number} delta */
export function moveGadget(list, id, delta) {
  const ps = parseList(list);
  const i = ps.findIndex((p) => p.id === id);
  const j = i + delta;
  if (i < 0 || j < 0 || j >= ps.length) return list;
  [ps[i], ps[j]] = [ps[j], ps[i]];
  return formatList(ps);
}

/** @param {string[]} list @param {string} id @param {Size} size */
export function resizeGadget(list, id, size) {
  const ps = parseList(list);
  const p = ps.find((x) => x.id === id);
  if (!p || p.size === size) return list;
  p.size = size;
  return formatList(ps);
}

// ------------------------------------------------------------------------------------------------ what a gadget listens to

/** @typedef {'run' | 'seq' | 'frame' | 'selection' | 'filters'} Need */

/** Union of the needs of several gadgets, in a fixed order. @param {Array<{needs: Need[]}>} defs @returns {Need[]} */
export function unionNeeds(defs) {
  const all = /** @type {Need[]} */ (['run', 'seq', 'frame', 'selection', 'filters']);
  return all.filter((n) => defs.some((d) => d.needs.includes(n)));
}

/** Store selector for a set of needs. Playback is always part of it: it changes how updates are paced. @param {Need[]} needs */
export function selectorFor(needs) {
  return (/** @type {import('../core/store.js').AppState} */ s) => {
    /** @type {any[]} */ const v = [s.playing];
    if (needs.includes('run')) v.push(s.run);
    if (needs.includes('seq')) v.push(s.seq);
    if (needs.includes('frame')) v.push(s.frame);
    if (needs.includes('selection')) v.push(s.selectedDet, s.selectedGt, s.selectedQuery, s.selectedTrack);
    if (needs.includes('filters')) v.push(s.filters);
    return v;
  };
}

/**
 * What one gadget gets as ``update(snap)``: only the fields it asked for (others are null / 0 / absent).
 * @param {import('../core/store.js').AppState} s @param {Need[]} needs
 */
export function snapshotFor(s, needs) {
  return {
    run: needs.includes('run') ? s.run : null,
    seq: needs.includes('seq') ? s.seq : null,
    frame: needs.includes('frame') ? s.frame : 0,
    selection: needs.includes('selection') ? { det: s.selectedDet, gt: s.selectedGt, query: s.selectedQuery, track: s.selectedTrack } : null,
    filters: needs.includes('filters') ? s.filters : null,
    playing: s.playing,
  };
}

/**
 * Key of what a gadget would show; equal keys need no new update. Starts with the camera dock's frame key (so its stale-load rule applies:
 * during playback a newer frame of the same run / sequence may replace an older one), then the selection and filters.
 * @param {import('../core/store.js').AppState} s @param {Need[]} needs
 */
export function keyFor(s, needs) {
  const base = frameKey(needs.includes('run') ? s.run : null, needs.includes('seq') ? s.seq : null, needs.includes('frame') ? s.frame : 0);
  const sel = needs.includes('selection') ? `|${s.selectedDet}|${s.selectedGt}|${s.selectedQuery}|${s.selectedTrack}` : '';
  const flt = needs.includes('filters') ? `|${JSON.stringify(s.filters)}` : '';
  return base + sel + flt;
}

// ------------------------------------------------------------------------------------------------ pacing and failure

/**
 * Are the gadgets of a tab allowed to update now? Not while the rail is collapsed (or empty), a view is maximised or the tab is gone.
 * @param {{collapsed: boolean, maximized: boolean, released: boolean, count: number}} s
 */
export function isActive(s) {
  return !s.released && !s.collapsed && !s.maximized && s.count > 0;
}

/**
 * What to do for one gadget now (the camera dock's planSchedule, plus the rules of a gadget).
 *  halted: failed too often, waits for Retry
 *  settle: it already shows the current state
 *  defer:  playing and an update runs; its end schedules the trailing one
 *  keep:   the update in flight is for the current state
 *  abort:  idle and an update for an older state runs: abort it, its end schedules the next (never two in flight)
 *  timer:  (re)start the delay timer
 * @param {{curKey: string, shownKey: string, inFlightKey: string | null, playing: boolean, halted: boolean}} s
 * @returns {'halted' | 'settle' | 'defer' | 'keep' | 'abort' | 'timer'}
 */
export function planUpdate(s) {
  if (s.halted) return 'halted';
  const plan = planSchedule(s);
  return plan === 'timer' && s.inFlightKey !== null ? 'abort' : plan;
}

/** Failure bookkeeping. ``first``: report (console + toast) once per streak; ``halted``: stop updating until Retry. @param {number} fails consecutive failures before this one */
export function afterFailure(fails) {
  const n = fails + 1;
  return { fails: n, first: n === 1, halted: n >= MAX_FAILS };
}

/** @param {unknown} e */
export function errorText(e) {
  const m = e && typeof e === 'object' && 'message' in e ? String(/** @type {any} */ (e).message) : String(e);
  return m.slice(0, 200) || 'unknown error';
}
