// @ts-check
/**
 * Small, dependency-free helpers shared by every module.
 * Pure functions except `h`, `clear`, `downloadBlob`.
 */

/** @param {number} v @param {number} lo @param {number} hi */
export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Debounce: call `fn` once `ms` after the last call.
 * @template {(...args: any[]) => void} F
 * @param {F} fn
 * @param {number} ms
 * @returns {F & {cancel: () => void, flush: () => void}}
 */
export function debounce(fn, ms) {
  /** @type {any} */ let timer = null;
  /** @type {any[] | null} */ let lastArgs = null;
  const wrapped = /** @type {any} */ ((/** @type {any[]} */ ...args) => {
    lastArgs = args;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      const a = lastArgs;
      lastArgs = null;
      if (a) fn(...a);
    }, ms);
  });
  wrapped.cancel = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    lastArgs = null;
  };
  wrapped.flush = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    const a = lastArgs;
    lastArgs = null;
    if (a) fn(...a);
  };
  return wrapped;
}

/**
 * Coalesce calls into one per animation frame. `.now()` runs `fn` immediately and drops a pending call (used
 * when a new frame must be on screen before the next animation frame, e.g. play mode or a hidden, throttled tab).
 * @param {() => void} fn
 * @param {(cb: () => void) => unknown} [schedule] frame scheduler (default requestAnimationFrame; tests inject one,
 *   because a hidden tab never runs animation frames)
 * @returns {{(): void, now: () => void}}
 */
export function rafCoalesce(fn, schedule) {
  let pending = false;
  let gen = 0;
  const raf = schedule ?? (typeof requestAnimationFrame === 'function'
    ? requestAnimationFrame
    : (/** @type {() => void} */ cb) => setTimeout(cb, 16));
  const req = () => {
    if (pending) return;
    pending = true;
    const g = ++gen;
    raf(() => {
      if (g !== gen) return;
      pending = false;
      fn();
    });
  };
  req.now = () => {
    gen++;
    pending = false;
    fn();
  };
  return req;
}

/**
 * Minimal LRU map.
 * @template K, V
 */
export class LRU {
  /** @param {number} max */
  constructor(max) {
    this.max = Math.max(1, max);
    /** @type {Map<K, V>} */
    this.map = new Map();
  }
  /** @param {K} k */
  has(k) { return this.map.has(k); }
  /** @param {K} k @returns {V | undefined} */
  get(k) {
    if (!this.map.has(k)) return undefined;
    const v = /** @type {V} */ (this.map.get(k));
    this.map.delete(k);
    this.map.set(k, v);
    return v;
  }
  /** @param {K} k @param {V} v */
  set(k, v) {
    if (this.map.has(k)) this.map.delete(k);
    this.map.set(k, v);
    while (this.map.size > this.max) {
      const first = this.map.keys().next().value;
      this.map.delete(/** @type {K} */ (first));
    }
    return this;
  }
  /** @param {K} k */
  delete(k) { return this.map.delete(k); }
  clear() { this.map.clear(); }
  get size() { return this.map.size; }
  keys() { return this.map.keys(); }
}

/**
 * Format a number for display; null/undefined/NaN -> em dash.
 * @param {number | null | undefined} v
 * @param {number} [digits]
 */
export function fmt(v, digits = 2) {
  if (v === null || v === undefined || typeof v !== 'number' || Number.isNaN(v)) return '—';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '-∞';
  return v.toFixed(digits);
}

/** @param {number | null | undefined} v @param {number} [digits] */
export function fmtPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return (v * 100).toFixed(digits) + '%';
}

/** @param {number[] | ArrayLike<number> | null | undefined} p @param {number} [digits] */
export function fmtVec(p, digits = 2) {
  if (!p) return '—';
  return '[' + Array.from(p).map((x) => fmt(x, digits)).join(', ') + ']';
}

/**
 * Hyperscript-style DOM builder.
 * attrs: class, style (string|object), dataset (object), on<event> (function), any other attribute.
 * @param {string} tag
 * @param {Record<string, any> | null} [attrs]
 * @param {...any} children
 * @returns {HTMLElement}
 */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  /** @type {any} */ let deferredValue;
  let hasValue = false;
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === 'value') { deferredValue = v; hasValue = true; continue; }
      if (k === 'class' || k === 'className') el.className = String(v);
      else if (k === 'style') {
        if (typeof v === 'string') el.setAttribute('style', v);
        else Object.assign(el.style, v);
      } else if (k === 'dataset') Object.assign(el.dataset, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
      else if (k === 'checked' && 'checked' in el) /** @type {any} */ (el).checked = !!v;
      else if (k === 'text') el.textContent = String(v);
      else if (v === true) el.setAttribute(k, '');
      else el.setAttribute(k, String(v));
    }
  }
  appendChildren(el, children);
  if (hasValue && 'value' in el) /** @type {any} */ (el).value = String(deferredValue);
  return el;
}

/** @param {Node} el @param {any[]} children */
function appendChildren(el, children) {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) appendChildren(el, c);
    else if (c instanceof Node) el.appendChild(c);
    else el.appendChild(document.createTextNode(String(c)));
  }
}

/** @param {Element} el */
export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

/**
 * Deterministic 32-bit PRNG.
 * @param {number} seed
 * @returns {() => number} uniform in [0, 1)
 */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a string hash. @param {string} s */
export function hashString(s) {
  let h1 = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h1 ^= s.charCodeAt(i);
    h1 = Math.imul(h1, 0x01000193);
  }
  return h1 >>> 0;
}

/**
 * Hash several integers into a uniform float in [0,1). Deterministic noise source.
 * @param {...number} xs
 */
export function hash01(...xs) {
  let h1 = 0x9e3779b9;
  for (const x of xs) {
    h1 ^= (x | 0) + 0x7f4a7c15 + (h1 << 6) + (h1 >>> 2);
    h1 = Math.imul(h1 ^ (h1 >>> 16), 0x85ebca6b);
    h1 = Math.imul(h1 ^ (h1 >>> 13), 0xc2b2ae35);
    h1 ^= h1 >>> 16;
  }
  return (h1 >>> 0) / 4294967296;
}

/** Standard normal from two uniforms. @param {() => number} rnd */
export function gauss(rnd) {
  const u = Math.max(1e-12, rnd());
  const v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Shallow equality for plain objects and arrays.
 * @param {any} a @param {any} b
 */
export function shallowEqual(a, b) {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
    return true;
  }
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  for (const k of ka) if (!Object.prototype.hasOwnProperty.call(b, k) || !Object.is(a[k], b[k])) return false;
  return true;
}

/** @param {any} e */
export function isAbortError(e) {
  return !!e && (e.name === 'AbortError' || e.code === 20);
}

/** @param {number} n */
export function range(n) {
  return Array.from({ length: n }, (_, i) => i);
}

/**
 * Indices sorted by descending value.
 * @param {ArrayLike<number>} arr
 */
export function argsortDesc(arr) {
  const idx = range(arr.length);
  idx.sort((a, b) => arr[b] - arr[a]);
  return idx;
}

/**
 * Trigger a browser download for in-memory data.
 * @param {string} filename
 * @param {string | Blob | ArrayBuffer} data
 * @param {string} [mime]
 */
export function downloadBlob(filename, data, mime = 'application/octet-stream') {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** @param {number} a @param {number} b @param {number} t */
export function lerp(a, b, t) {
  return a + (b - a) * t;
}

/** Mean of numbers (NaN when empty). @param {ArrayLike<number>} xs */
export function mean(xs) {
  if (!xs.length) return NaN;
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return s / xs.length;
}

/** Quantile with linear interpolation. @param {number[]} sorted ascending @param {number} q */
export function quantile(sorted, q) {
  if (!sorted.length) return NaN;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return lerp(sorted[lo], sorted[hi], pos - lo);
}

/** Escape text for Markdown table cells. @param {any} s */
export function mdEscape(s) {
  return String(s ?? '').replace(/\|/g, '\\|').replace(/\n/g, ' ');
}

/** Copy text: the Clipboard API, else (plain http on another machine) a hidden textarea + execCommand. True when copied. */
export async function copyText(/** @type {string} */ text) {
  try { if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; } } catch { /* fall back */ }
  const ta = /** @type {HTMLTextAreaElement} */ (document.createElement('textarea'));
  ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
  document.body.append(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand('copy'); } catch { ok = false; }
  ta.remove();
  return ok;
}
