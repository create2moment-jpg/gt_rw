// @ts-check
/**
 * Loading progress (pure logic, tested): aggregates every data request in flight into one "load" (a frame switch is
 * several requests: frame JSON, clouds, images), with bytes loaded / total, throughput, ETA and where the bytes came
 * from (X-Source-Tier ram | disk | compute, X-Disk-Class nvme | ssd | hdd). The bar shows only after SHOW_AFTER_MS
 * (no flicker on warm frames). Light requests (health, settings, status polling) never count.
 */
import { maxStages, bottleneck } from './stages.js';

export const SHOW_AFTER_MS = 150;
/** Typical throughput per tier (context next to the measured rate). */
export const TIERS = {
  ram: { label: 'RAM cache', short: 'RAM', typical: '~10 GB/s', cls: 'ram' },
  nvme: { label: 'NVMe SSD', short: 'NVMe', typical: '~2 GB/s', cls: 'nvme' },
  ssd: { label: 'SATA SSD', short: 'SSD', typical: '~0.5 GB/s', cls: 'ssd' },
  hdd: { label: 'HDD', short: 'HDD', typical: '~0.15 GB/s', cls: 'hdd' },
  disk: { label: 'disk', short: 'disk', typical: '', cls: 'disk' },
  compute: { label: 'computed', short: 'compute', typical: 'CPU bound', cls: 'compute' },
};

/** Tier id of a finished request. @param {{tier?: string | null, disk?: string | null}} r */
export function tierOf(r) {
  if (r.tier === 'ram') return 'ram';
  if (r.tier === 'compute') return 'compute';
  if (r.tier === 'disk') return r.disk && r.disk !== 'unknown' && r.disk in TIERS ? r.disk : 'disk';
  return null;
}

export class LoadTracker {
  /** @param {{now?: () => number, showAfterMs?: number}} [o] */
  constructor(o = {}) {
    this.now = o.now || (() => performance.now());
    this.showAfterMs = o.showAfterMs ?? SHOW_AFTER_MS;
    /** @type {Map<number, {loaded: number, total: number, done: boolean}>} */
    this.reqs = new Map();
    this.start = 0;
    /** @type {Record<string, number>} bytes per tier in this load */
    this.tierBytes = {};
    this.computeMs = 0;
    this.finished = 0;
    /** @type {any} summary of the last completed load */
    this.last = null;
    /** @type {Record<string, number>} stage durations of this load (core/stages.js) */
    this.stages = {};
    /** @type {Array<{path: string, ms: number, bytes: number, tier: string | null, stages: any[]}>} requests of this load (hover detail) */
    this.detail = [];
    this.lastDoneAt = 0;
  }

  /** @param {{id: number, cls?: string}} e */
  onStart(e) {
    if (e.cls === 'light') return;
    if (!this.active()) {
      this.reqs.clear();
      this.start = this.now();
      this.tierBytes = {};
      this.computeMs = 0;
      this.finished = 0;
      this.stages = {};
      this.detail = [];
    }
    this.reqs.set(e.id, { loaded: 0, total: 0, done: false });
  }

  /** @param {{id: number, loaded: number, total: number}} e */
  onProgress(e) {
    const r = this.reqs.get(e.id);
    if (!r) return;
    r.loaded = e.loaded;
    if (e.total) r.total = e.total;
  }

  /** @param {{id: number, bytes?: number, tier?: string | null, disk?: string | null, computeMs?: number | null}} e */
  onDone(e) {
    const r = this.reqs.get(e.id);
    if (!r) return;
    r.done = true;
    if (e.bytes) { r.loaded = e.bytes; r.total = Math.max(r.total, e.bytes); }
    const t = tierOf(e);
    if (t) this.tierBytes[t] = (this.tierBytes[t] || 0) + (e.bytes || 0);
    if (e.computeMs) this.computeMs += e.computeMs;
    const st = /** @type {any} */ (e).stages;
    if (Array.isArray(st)) maxStages(st, this.stages);   // requests run concurrently: wall time per stage ~ the longest
    if (this.detail.length < 40) this.detail.push({ path: String(/** @type {any} */ (e).path || '').split('?')[0], ms: /** @type {any} */ (e).ms || 0, bytes: e.bytes || 0, tier: t, stages: st || [] });
    this.lastDoneAt = this.now();
    this.finished++;
    if (!this.active()) this.last = this.state();
  }

  /** A client stage (decode, upload, render) of the current / last load. @param {string} name @param {number} dur */
  addStage(name, dur) {
    if (!(dur >= 0)) return;
    // main-thread work adds up (render, upload); off-thread decodes overlap (longest)
    this.stages[name] = name === 'render' || name === 'upload' ? (this.stages[name] || 0) + dur : Math.max(this.stages[name] || 0, dur);
    if (this.last && !this.active()) { this.last.stages = { ...this.stages }; this.last.bottleneck = bottleneck(this.stages); }
  }

  active() {
    for (const r of this.reqs.values()) if (!r.done) return true;
    return false;
  }

  /** Snapshot for the bar. */
  state() {
    let loaded = 0, total = 0, unknown = 0, open = 0;
    for (const r of this.reqs.values()) {
      loaded += r.loaded;
      if (r.total) total += r.total;
      else if (!r.done) unknown++;
      if (!r.done) open++;
    }
    const elapsed = Math.max(0, this.now() - this.start);
    const rate = elapsed > 0 ? loaded / (elapsed / 1000) : 0;           // bytes / s
    const determinate = unknown === 0 && total > 0;
    const frac = determinate ? Math.min(1, loaded / total) : null;
    const eta = determinate && rate > 0 && open ? Math.max(0, (total - loaded) / rate) : null;
    const tiers = Object.entries(this.tierBytes).sort((a, b) => b[1] - a[1]).map(([id, bytes]) => ({ id, bytes, ...TIERS[/** @type {keyof typeof TIERS} */ (id)] }));
    return {
      active: open > 0, visible: open > 0 && elapsed >= this.showAfterMs, requests: this.reqs.size, open,
      loaded, total: determinate ? total : null, frac, rate, eta, elapsedMs: elapsed, tiers, computeMs: this.computeMs,
      stages: { ...this.stages }, bottleneck: bottleneck(this.stages), detail: this.detail.slice(),
    };
  }
}

/** @param {number | null | undefined} b */
export function fmtBytes(b) {
  if (b === null || b === undefined || !Number.isFinite(b)) return '—';
  if (b < 1024) return `${b} B`;
  if (b < 1024 ** 2) return `${(b / 1024).toFixed(0)} KB`;
  if (b < 1024 ** 3) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  return `${(b / 1024 ** 3).toFixed(2)} GB`;
}

/** One line for the bar: "12.3 / 40.1 MB · 85 MB/s · ETA 0.3 s". @param {ReturnType<LoadTracker['state']>} s */
export function progressText(s) {
  const parts = [s.total ? `${fmtBytes(s.loaded)} / ${fmtBytes(s.total)}` : fmtBytes(s.loaded)];
  if (s.rate > 0 && s.elapsedMs > 50) parts.push(`${(s.rate / 1024 ** 2).toFixed(s.rate > 100 * 1024 ** 2 ? 0 : 1)} MB/s`);
  if (s.eta !== null && s.eta !== undefined) parts.push(`ETA ${s.eta < 10 ? s.eta.toFixed(1) : Math.round(s.eta)} s`);
  if (s.open > 1) parts.push(`${s.open} requests`);
  return parts.join(' · ');
}
