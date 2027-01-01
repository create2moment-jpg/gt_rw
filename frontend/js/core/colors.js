// @ts-check
/**
 * Canvas colours come from CSS design tokens (css/tokens.css) so both themes stay consistent.
 * The palette is read once per theme and cached; call invalidatePalette() on theme change.
 */

/**
 * @typedef {Object} Palette
 * @property {string} bg @property {string} panel @property {string} grid @property {string} gridStrong
 * @property {string} text @property {string} textDim @property {string} accent @property {string} select
 * @property {string} hover @property {string} tp @property {string} fp @property {string} fn
 * @property {string} below @property {string} ignored @property {string} gt @property {string} learned
 * @property {string} memory @property {string} radar @property {string} otherSlot @property {string} aux
 * @property {string} warn @property {string} err @property {string} ok
 * @property {{body: string, bodyHi: string, glass: string, trim: string, light: string, tail: string}} ego
 * @property {string[]} cls @property {string[]} layers @property {string[]} sensors
 */

/** Okabe-Ito, ordered so that neighbours differ in hue and in lightness; the light theme has darker versions of the pale ones. Models and GT choose from these. */
export const SLOT_COLORS = {
  dark: ['#56B4E9', '#E69F00', '#CC79A7', '#009E73', '#F0E442', '#D55E00', '#4C8FD6', '#B9A6F2'],
  light: ['#1F83BD', '#B87400', '#B0457F', '#00805D', '#8A7F00', '#C04E00', '#0A4F8F', '#6A4FC4'],
};
/** The values of the setting appearance.gt_color: auto = the neutral colour of the theme, then the slots in their order. */
export const GT_COLORS = ['auto', 'sky', 'orange', 'pink', 'green', 'yellow', 'red', 'blue', 'violet'];
let gtChoice = 0;

/** The chosen colour of the labels in this theme, '' = none was chosen. @param {'dark' | 'light'} theme */
export const gtColor = (theme) => (gtChoice > 0 ? SLOT_COLORS[theme][gtChoice - 1] : '');

/** Use this colour for the labels (GT) in every view. @param {string} name one of GT_COLORS */
export function setGtColor(name) {
  gtChoice = Math.max(0, GT_COLORS.indexOf(name));
  invalidatePalette();
}

/** @type {Palette | null} */
let cached = null;

const FALLBACK = {
  bg: '#0e1116', panel: '#151a21', grid: '#1f2630', gridStrong: '#2c3643', text: '#d7dde5', textDim: '#8a96a6',
  accent: '#4ea1ff', select: '#ffd166', hover: '#ffffff', tp: '#3ecf8e', fp: '#ff5c5c', fn: '#ffa94d', below: '#6b7686',
  ignored: '#8f8f8f', gt: '#c3cad4', learned: '#4ea1ff', memory: '#c58cff', radar: '#ff8f5c', otherSlot: '#a3d977', aux: '#5ad1e6', warn: '#ffb020', err: '#ff5c5c', ok: '#3ecf8e',
  ego: { body: '#b09c78', bodyHi: '#e6dcc4', glass: '#141b26', trim: '#0b0e12', light: '#e9f4ff', tail: '#ff3b4a' },
};

/** @returns {Palette} */
export function palette() {
  if (cached) return cached;
  /** @type {CSSStyleDeclaration | null} */
  let cs = null;
  try {
    cs = getComputedStyle(document.documentElement);
  } catch {
    cs = null;
  }
  const v = (/** @type {string} */ name, /** @type {string} */ fb) => {
    const x = cs ? cs.getPropertyValue(name).trim() : '';
    return x || fb;
  };
  cached = {
    bg: v('--canvas-bg', FALLBACK.bg),
    panel: v('--bg-1', FALLBACK.panel),
    grid: v('--canvas-grid', FALLBACK.grid),
    gridStrong: v('--canvas-grid-strong', FALLBACK.gridStrong),
    text: v('--text', FALLBACK.text),
    textDim: v('--text-dim', FALLBACK.textDim),
    accent: v('--accent', FALLBACK.accent),
    select: v('--select', FALLBACK.select),
    hover: v('--hover-ink', FALLBACK.hover),
    tp: v('--tp', FALLBACK.tp),
    fp: v('--fp', FALLBACK.fp),
    fn: v('--fn', FALLBACK.fn),
    below: v('--below', FALLBACK.below),
    ignored: v('--ignored', FALLBACK.ignored),
    gt: v('--gt', FALLBACK.gt),
    learned: v('--learned', FALLBACK.learned),
    memory: v('--memory', FALLBACK.memory),
    radar: v('--radar', FALLBACK.radar),
    otherSlot: v('--slot-other', FALLBACK.otherSlot),
    aux: v('--aux', FALLBACK.aux),
    warn: v('--warn', FALLBACK.warn),
    err: v('--err', FALLBACK.err),
    ok: v('--ok', FALLBACK.ok),
    ego: {
      body: v('--ego-body', FALLBACK.ego.body), bodyHi: v('--ego-body-hi', FALLBACK.ego.bodyHi), glass: v('--ego-glass', FALLBACK.ego.glass),
      trim: v('--ego-trim', FALLBACK.ego.trim), light: v('--ego-light', FALLBACK.ego.light), tail: v('--ego-tail', FALLBACK.ego.tail),
    },
    cls: [0, 1, 2, 3, 4, 5, 6, 7].map((i) => v(`--cls-${i}`, ['#4ea1ff', '#ffa94d', '#3ecf8e', '#ff6b9a', '#c58cff', '#ffd166', '#5ad1e6', '#b0b8c4'][i])),
    layers: [0, 1, 2, 3, 4, 5].map((i) => v(`--layer-${i}`, ['#5ad1e6', '#4ea1ff', '#c58cff', '#ff6b9a', '#ffd166', '#3ecf8e'][i])),
    sensors: [0, 1, 2, 3, 4, 5, 6, 7].map((i) => v(`--sensor-${i}`, ['#4ea1ff', '#5ad1e6', '#3ecf8e', '#a3d977', '#ffd166', '#ff8f5c', '#ff6b9a', '#c58cff'][i])),
  };
  return cached;
}

/** The theme or the colour of the labels changed: the tokens are read again. */
export function invalidatePalette() {
  const root = document.documentElement, own = gtColor(root.dataset.theme === 'light' ? 'light' : 'dark');
  if (own) root.style.setProperty('--gt', own); else root.style.removeProperty('--gt');
  cached = null;
}

/** @param {string} status @param {Palette} pal */
export function statusColor(status, pal) {
  switch (status) {
    case 'TP': return pal.tp;
    case 'FP': return pal.fp;
    case 'FN': return pal.fn;
    case 'BELOW': return pal.below;
    case 'IGNORED': return pal.ignored;
    default: return pal.textDim;
  }
}

/**
 * Colour of a slot kind (learned / memory / radar / other).
 * @param {string | null | undefined} kind @param {Palette} pal
 */
export function slotColor(kind, pal) {
  switch (kind) {
    case 'learned': return pal.learned;
    case 'memory': return pal.memory;
    case 'radar': return pal.radar;
    default: return pal.otherSlot;
  }
}

/** @param {number} cls @param {Palette} pal */
export function classColor(cls, pal) {
  return pal.cls[((cls % pal.cls.length) + pal.cls.length) % pal.cls.length];
}

/** @param {number} layer @param {Palette} pal */
export function layerColor(layer, pal) {
  return pal.layers[layer % pal.layers.length];
}

// Perceptually ordered ramp (viridis-like control points), readable on dark and light.
const RAMP = [
  [68, 1, 84], [65, 68, 135], [42, 120, 142], [34, 168, 132], [122, 209, 81], [253, 231, 37],
];

/**
 * RGB triple for t in [0,1] (same ramp as rampColor).
 * @param {number} t
 * @returns {[number, number, number]}
 */
export function rampRGB(t) {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const f = x - i;
  const a = RAMP[i];
  const b = RAMP[i + 1];
  return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)];
}

/**
 * Colour for t in [0,1].
 * @param {number} t
 * @param {number} [alpha]
 */
export function rampColor(t, alpha = 1) {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const f = x - i;
  const a = RAMP[i];
  const b = RAMP[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return alpha >= 1 ? `rgb(${r},${g},${bl})` : `rgba(${r},${g},${bl},${alpha})`;
}

/**
 * Diverging colour for t in [-1, 1] (blue - neutral - red).
 * @param {number} t
 */
export function divergingColor(t) {
  const x = Math.max(-1, Math.min(1, t));
  if (x >= 0) return `rgb(${Math.round(120 + 135 * x)},${Math.round(120 - 40 * x)},${Math.round(120 - 40 * x)})`;
  return `rgb(${Math.round(120 + 40 * x)},${Math.round(120 + 30 * -x)},${Math.round(120 + 135 * -x)})`;
}

/**
 * Hex/rgb to rgba with alpha.
 * @param {string} color
 * @param {number} alpha
 */
export function withAlpha(color, alpha) {
  const c = color.trim();
  if (c.startsWith('#')) {
    let hex = c.slice(1);
    if (hex.length === 3) hex = hex.split('').map((x) => x + x).join('');
    const n = parseInt(hex.slice(0, 6), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
  }
  const m = /^rgba?\(([^)]+)\)$/.exec(c);
  if (m) {
    const parts = m[1].split(',').map((s) => s.trim());
    return `rgba(${parts[0]},${parts[1]},${parts[2]},${alpha})`;
  }
  return c;
}
