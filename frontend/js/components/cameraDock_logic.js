// @ts-check
/**
 * Pure rules of the workbench-wide camera dock (components/cameraDock.js): which camera to show, on which tabs the
 * dock is visible, how fast it follows playback, and stale-load handling. No DOM, no network.
 */

/** Tabs that already show the camera images themselves (the dock would show the same image twice). */
export const OWN_CAMERA_TABS = ['detections', 'player'];
/** Tabs that are not about a frame (nothing to look at there). */
export const NO_FRAME_TABS = ['launcher', 'settings', 'resources', 'storage', 'docs', 'diagnostics',
  'sessions', 'mf_bridge', 'training', 'trainprobe', 'head_training', 'cohorts', 'insights',   // inputs / editors the dock would cover
  // refpoints: whole-run plots, the dock would cover the per-sequence overview
  // aeb: review mode (own key bindings, `c` = clear verdict) cannot be told apart from outside; a per-tab flag comes with the Layouts work
  'aeb', 'refpoints'];

/** Dock width in px per size setting. */
export const DOCK_SIZES = /** @type {Record<string, number>} */ ({ s: 200, m: 320, l: 480 });
export const SIZE_ORDER = ['s', 'm', 'l'];
export const CORNERS = ['br', 'bl', 'tr', 'tl'];

/** Minimum gap (ms) between two image loads while playing; browsers cache what was seen. */
export const PLAY_MIN_GAP_MS = 150;
/** Wait (ms) after the last frame change before loading while not playing (slider drags). */
export const IDLE_DEBOUNCE_MS = 25;

/** FC1 family: fc1, fc1_trifocal_cnn_wide, camera_fc1_0 (synthetic runs). @param {string} id */
export function isFc1(id) { return /(^|_)fc1(_|$)/.test(id); }

/** The views of the front camera on the original data: the whole image and the three crops a trifocal model gets. @type {[string, string, string][]} id, name, what it is */
export const FC1_VIEWS = [['fc1', 'full', 'The whole image of the front camera'], ['fc1_wide', 'wide', 'The wide crop a trifocal model gets: near and to the sides'],
  ['fc1_mid', 'mid', 'The middle crop a trifocal model gets'], ['fc1_far', 'far', 'The far crop a trifocal model gets: small part, most detail']];
/** One of the crops, which show a part of `fc1` again. @param {string} id */
export const isFc1View = (id) => id !== 'fc1' && FC1_VIEWS.some(([x]) => x === id);

/**
 * @typedef {Object} FrameCamera
 * @property {string} id
 * @property {string | null | undefined} [image] artifact path of the image, e.g. images/seq/000000/fc1.jpeg
 */

/**
 * @typedef {Object} CameraChoice
 * @property {string} id
 * @property {string} image
 * @property {boolean} preferred  the remembered choice was available and used
 */

/** @param {unknown} v @param {string[]} allowed @param {string} dflt */
export function oneOf(v, allowed, dflt) {
  return typeof v === 'string' && allowed.includes(v) ? v : dflt;
}

/** @param {unknown} size @returns {number} width in px */
export function sizeWidth(size) {
  return DOCK_SIZES[oneOf(size, SIZE_ORDER, 'm')];
}

/** Next size in the S -> M -> L -> S cycle. @param {unknown} size */
export function nextSize(size) {
  const i = SIZE_ORDER.indexOf(oneOf(size, SIZE_ORDER, 'm'));
  return SIZE_ORDER[(i + 1) % SIZE_ORDER.length];
}

/** Next corner in the cycle. @param {unknown} corner */
export function nextCorner(corner) {
  const i = CORNERS.indexOf(oneOf(corner, CORNERS, 'br'));
  return CORNERS[(i + 1) % CORNERS.length];
}

/**
 * Cameras of a frame that have an image file, in manifest order, FC1 family first.
 * @param {FrameCamera[] | null | undefined} cameras
 * @returns {Array<{id: string, image: string}>}
 */
export function cameraChoices(cameras) {
  const list = (cameras || []).filter((c) => c && typeof c.id === 'string' && typeof c.image === 'string' && c.image);
  const rank = (/** @type {string} */ id) => (id === 'fc1' ? 0 : isFc1(id) ? 1 : 2);
  return list
    .map((c, i) => ({ id: c.id, image: /** @type {string} */ (c.image), i }))
    .sort((a, b) => rank(a.id) - rank(b.id) || a.i - b.i)
    .map(({ id, image }) => ({ id, image }));
}

/**
 * The camera to show. Order: the remembered id when this frame has it; plain fc1; the trifocal wide crop
 * (fc1_*_wide); any other fc1 crop; the first camera that has an image. Null when no camera has an image.
 * @param {FrameCamera[] | null | undefined} cameras
 * @param {string | null | undefined} preferred remembered camera id ('' / null = automatic)
 * @returns {CameraChoice | null}
 */
export function chooseCamera(cameras, preferred) {
  const list = cameraChoices(cameras);
  if (!list.length) return null;
  if (preferred) {
    const p = list.find((c) => c.id === preferred);
    if (p) return { ...p, preferred: true };
  }
  const pick = list.find((c) => c.id === 'fc1')
    || list.find((c) => isFc1(c.id) && /(^|_)wide$/.test(c.id))
    || list.find((c) => isFc1(c.id))
    || list[0];
  return { ...pick, preferred: false };
}

/**
 * Whether the dock is on screen.
 * @param {{enabled: boolean, tab: string, run: string | null, seq: string | null, maximized?: boolean, covered?: boolean, noFrames?: boolean}} s  covered: a camera gadget of the tab's rail shows the image; noFrames: the shell shows no frame here (registry TabDef.frames)
 * @returns {{show: boolean, reason: 'off' | 'no-run' | 'own-camera' | 'covered' | 'no-frame' | 'maximized' | 'ok'}}
 */
export function dockVisibility(s) {
  if (!s.enabled) return { show: false, reason: 'off' };
  if (!s.run || !s.seq) return { show: false, reason: 'no-run' };
  if (OWN_CAMERA_TABS.includes(s.tab)) return { show: false, reason: 'own-camera' };
  if (s.covered) return { show: false, reason: 'covered' };
  if (s.noFrames || NO_FRAME_TABS.includes(s.tab)) return { show: false, reason: 'no-frame' };
  if (s.maximized) return { show: false, reason: 'maximized' };
  return { show: true, reason: 'ok' };
}

/**
 * Milliseconds to wait before the next load. Idle: a short debounce. Playing: at most one load per
 * PLAY_MIN_GAP_MS (a throttle, so the image keeps following instead of waiting for playback to stop).
 * @param {{now: number, lastLoadAt: number, playing: boolean}} s
 */
export function loadDelay(s) {
  if (!s.playing) return IDLE_DEBOUNCE_MS;
  return Math.max(0, PLAY_MIN_GAP_MS - (s.now - s.lastLoadAt));
}

/** Key of what the dock shows; equal keys need no new load. @param {string | null} run @param {string | null} seq @param {number} frame */
export function frameKey(run, seq, frame) {
  return `${run ?? ''}\u0000${seq ?? ''}\u0000${frame}`;
}

/**
 * Stale-load guard: only the result of the newest begin() may be applied.
 * @returns {{begin: () => number, isCurrent: (t: number) => boolean, cancel: () => void}}
 */
export function createLoadGate() {
  let latest = 0;
  return {
    begin: () => ++latest,
    isCurrent: (t) => t === latest,
    cancel: () => { latest += 1; },
  };
}

/** Header text (the camera id is in the selector next to it). @param {string | null} seq @param {number} frame */
export function dockTitle(seq, frame) {
  return `${seq ?? '-'} · f${frame}`;
}

/**
 * Message when there is no image. 'no-images' says "in this run" until a frame of the run has shown an image.
 * @param {'no-images' | 'no-url' | 'load-error' | 'frame-error'} kind
 * @param {boolean} [runHadImages] an earlier frame of this run had a camera image
 */
export function dockMessage(kind, runHadImages = false) {
  switch (kind) {
    case 'no-images': return runHadImages ? 'no camera image for this frame' : 'no camera images in this run';
    case 'no-url': return 'no camera images in this run (mock data)';
    case 'load-error': return 'camera image could not be loaded';
    default: return 'frame data not available';
  }
}

/**
 * What schedule() should do now.
 *  settle: the screen already shows the current frame (drop timers and loads in flight)
 *  defer:  playing and a load is running; it reschedules itself when it ends (no pile-up on slow links)
 *  keep:   the load in flight is for the current frame
 *  timer:  (re)start the delay timer
 * @param {{curKey: string, shownKey: string, inFlightKey: string | null, playing: boolean}} s
 * @returns {'settle' | 'defer' | 'keep' | 'timer'}
 */
export function planSchedule(s) {
  if (s.curKey === s.shownKey) return 'settle';
  if (s.playing && s.inFlightKey !== null) return 'defer';
  if (s.inFlightKey === s.curKey) return 'keep';
  return 'timer';
}

/**
 * May a finished load be put on screen? The frame must still be the current one, or playback has moved on
 * (a newer image than the one shown is better than none on a slow link).
 * @param {{curKey: string, key: string, playing: boolean}} s
 */
export function canApply(s) {
  if (s.key === s.curKey) return true;
  // while playing, only a frame of the same run / sequence (never a stale image of another one)
  return s.playing && s.key.slice(0, s.key.lastIndexOf('\u0000') + 1) === s.curKey.slice(0, s.curKey.lastIndexOf('\u0000') + 1);
}

/** @param {string[]} a @param {string[]} b */
export function sameIds(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}
