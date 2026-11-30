// @ts-check
/**
 * Browser-side health monitor (W26): JS errors and unhandled rejections since load, failed requests and request
 * timeouts (api/client.js netEvents), main-thread long tasks (PerformanceObserver 'longtask'), frame-switch timings
 * ('frame-rendered' after a frame change), WebGL2 availability and context loss, JS heap samples. The report is
 * POSTed to /api/diagnostics/client (Diagnostics tab, frontend checks). Pure counters, no timers of its own except
 * the optional report interval; everything is bounded.
 */

const MAX = 50;

export class ClientMonitor {
  /** @param {{PerformanceObserver?: any, now?: () => number, clientId?: string}} [o] */
  constructor(o = {}) {
    this.now = o.now || (() => performance.now());
    this.clientId = o.clientId || `tab-${Math.random().toString(36).slice(2, 8)}`;
    /** @type {Array<{message: string, source: string, t: number}>} */ this.errors = [];
    /** @type {Array<{message: string, t: number}>} */ this.rejections = [];
    /** @type {Array<{path: string, status: number, t: number, code?: string}>} */ this.failed = [];
    this.timeouts = 0;
    this.retries503 = 0;
    this.longtasks = { count: 0, total_ms: 0, max_ms: 0 };
    /** @type {number[]} */ this.longtaskTimes = [];
    /** @type {number[]} */ this.frameSwitch = [];
    /** @type {Array<{t: number, bytes: number}>} */ this.heap = [];
    this.webgl2 = null;
    this.webglRenderer = '';
    this.contextLost = 0;
    this.inflight = 0;
    /** @type {any} */ this.selftest = null;
    /** @type {Array<any>} */ this.adjustments = [];
    this.observer = null;
    this.PO = o.PerformanceObserver !== undefined ? o.PerformanceObserver : (typeof PerformanceObserver !== 'undefined' ? PerformanceObserver : null);
    this.pendingSwitch = /** @type {{key: string, t: number} | null} */ (null);
  }

  /** Long-task observer (no-op when the browser has none). */
  observeLongTasks() {
    if (!this.PO) return false;
    try {
      this.observer = new this.PO((/** @type {any} */ list) => { for (const e of list.getEntries()) this.onLongTask(e.duration); });
      this.observer.observe({ type: 'longtask', buffered: true });
      return true;
    } catch {
      return false;
    }
  }

  /** @param {number} ms */
  onLongTask(ms) {
    this.longtasks.count++;
    this.longtasks.total_ms += ms;
    this.longtasks.max_ms = Math.max(this.longtasks.max_ms, ms);
    this.longtaskTimes.push(this.now());
    if (this.longtaskTimes.length > 500) this.longtaskTimes.splice(0, this.longtaskTimes.length - 500);
  }

  /** Long tasks in the last `windowMs`. @param {number} [windowMs] */
  longtasksRecent(windowMs = 60000) {
    const t = this.now();
    return this.longtaskTimes.filter((x) => t - x <= windowMs).length;
  }

  /** @param {any} message @param {string} [source] */
  onError(message, source = '') {
    this.errors.push({ message: String(message).slice(0, 500), source: String(source).slice(0, 200), t: Date.now() });
    if (this.errors.length > MAX) this.errors.shift();
  }

  /** @param {any} reason */
  onRejection(reason) {
    if (reason && reason.name === 'AbortError') return;      // cancelled requests are not errors
    this.rejections.push({ message: String(reason && reason.message ? reason.message : reason).slice(0, 500), t: Date.now() });
    if (this.rejections.length > MAX) this.rejections.shift();
  }

  /** api/client.js 'done' event. @param {any} e */
  onRequestDone(e) {
    if (e.timeout) this.timeouts++;
    if (!e.ok && e.error !== 'AbortError') {
      this.failed.push({ path: String(e.path).split('?')[0].slice(0, 200), status: e.status, code: e.error, t: Date.now() });
      if (this.failed.length > MAX) this.failed.shift();
    }
  }

  /** A frame change started (main.js store subscription). @param {string} key */
  frameRequested(key) { this.pendingSwitch = { key, t: this.now() }; }

  /** 'frame-rendered' of that frame. @param {string} key */
  frameRendered(key) {
    if (!this.pendingSwitch || this.pendingSwitch.key !== key) return null;
    const ms = this.now() - this.pendingSwitch.t;
    this.pendingSwitch = null;
    this.frameSwitch.push(ms);
    if (this.frameSwitch.length > 200) this.frameSwitch.shift();
    return ms;
  }

  /** @param {number | null | undefined} bytes */
  sampleHeap(bytes) {
    if (!Number.isFinite(bytes)) return;
    this.heap.push({ t: this.now(), bytes: /** @type {number} */ (bytes) });
    if (this.heap.length > 120) this.heap.shift();
  }

  /** Bytes per minute of JS heap growth over the samples (least squares), null with < 4 samples. */
  heapTrend() {
    const s = this.heap;
    if (s.length < 4) return null;
    const n = s.length;
    const mt = s.reduce((a, x) => a + x.t, 0) / n, mb = s.reduce((a, x) => a + x.bytes, 0) / n;
    let num = 0, den = 0;
    for (const x of s) { num += (x.t - mt) * (x.bytes - mb); den += (x.t - mt) ** 2; }
    return den > 0 ? (num / den) * 60000 : 0;
  }

  /** Detect WebGL2 once (a throwaway canvas). */
  detectWebGL() {
    if (this.webgl2 !== null || typeof document === 'undefined') return this.webgl2;
    try {
      const c = document.createElement('canvas');
      const gl = /** @type {WebGL2RenderingContext | null} */ (c.getContext('webgl2'));
      this.webgl2 = !!gl;
      if (gl) {
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        this.webglRenderer = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : 'WebGL2';
        const lose = gl.getExtension('WEBGL_lose_context');
        if (lose) lose.loseContext();
      }
    } catch {
      this.webgl2 = false;
    }
    return this.webgl2;
  }

  report() {
    this.detectWebGL();
    const lt = { ...this.longtasks, last_min: this.longtasksRecent() };
    return {
      client_id: this.clientId, errors: this.errors.slice(-20), rejections: this.rejections.slice(-20),
      failed_requests: this.failed.slice(-20), webgl2: !!this.webgl2, webgl_renderer: this.webglRenderer,
      frame_switch_ms: this.frameSwitch.slice(-100).map((x) => Math.round(x)), longtasks: lt,
      request_timeouts: this.timeouts, adjustments: this.adjustments.slice(-20),
      user_agent: typeof navigator !== 'undefined' ? navigator.userAgent : '', selftest: this.selftest,
    };
  }
}

/** p50 / p95 of a list (null when empty). @param {number[]} xs */
export function p50p95(xs) {
  if (!xs.length) return { p50: null, p95: null };
  const s = xs.slice().sort((a, b) => a - b);
  const q = (/** @type {number} */ p) => { const k = (s.length - 1) * p; const lo = Math.floor(k); const hi = Math.min(lo + 1, s.length - 1); return s[lo] + (s[hi] - s[lo]) * (k - lo); };
  return { p50: q(0.5), p95: q(0.95) };
}

export const monitor = new ClientMonitor();

/** Install global hooks once (main.js). @param {{netEvents: any, bus: any}} deps */
export function installMonitor({ netEvents, bus }) {
  window.addEventListener('error', (e) => monitor.onError(e.message || e.error, `${e.filename || ''}:${e.lineno || ''}`));
  window.addEventListener('unhandledrejection', (e) => monitor.onRejection(e.reason));
  monitor.observeLongTasks();
  netEvents.on('start', () => { monitor.inflight++; });
  netEvents.on('done', (/** @type {any} */ e) => { monitor.inflight = Math.max(0, monitor.inflight - 1); monitor.onRequestDone(e); });
  netEvents.on('retry', () => { monitor.retries503++; });
  bus.on('frame-rendered', (/** @type {any} */ e) => monitor.frameRendered(`${e.run}/${e.seq}/${e.index}`));
  bus.on('webgl-lost', () => { monitor.contextLost++; });
  const mem = /** @type {any} */ (performance).memory;
  if (mem) setInterval(() => { if (!document.hidden) monitor.sampleHeap(mem.usedJSHeapSize); }, 10000);
}
