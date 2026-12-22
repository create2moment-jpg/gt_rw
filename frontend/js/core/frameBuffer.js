// @ts-check
/**
 * Client frame buffer (W24 layer L3): decoded sensor point clouds of the frames around the one on screen.
 *
 * - Byte-bounded LRU (default 256 MB) of clouds keyed run/seq/index/sensor; a cloud holds only the columns asked
 *   for so far (x, y, z + the colour / size / filter fields); missing columns are fetched with `fields=` and merged.
 * - One request per (cloud, column set) in flight; callers that give up (AbortSignal) do not cancel the shared load,
 *   so rapid switching causes no aborted-request storm and the result is reused when the user comes back.
 * - Read-ahead of +-N frames (default ahead 1, behind 1) at low priority: queued, at most 2 concurrent, the queue is
 *   replaced (never aborted) when the user moves on, and never starts while a foreground load is running.
 *
 * Public API (the Resources tab reads it): `frameBuffer.stats()`, `.clear()`, `.setBudget(mb)`,
 * `.setWindow(ahead, behind)`, plus `get(...)` / `prefetch(...)` used by the Sensor Player.
 */
import { parseCloud } from '../tabs/ext/player_logic.js';

/** @typedef {import('../tabs/ext/player_logic.js').Cloud} Cloud */
/**
 * @typedef {(run: string, seq: string, index: number, sensor: string, fields: string[] | null) => Promise<ArrayBuffer>} Fetcher
 * fields null = everything the backend offers by default
 */
/**
 * @typedef {Object} Entry
 * @property {Cloud | null} cloud null = the frame has no points for this sensor (404)
 * @property {number} bytes
 * @property {number} used
 * @property {boolean} prefetched filled by read-ahead (counts a prefetch hit on first use)
 * @property {Map<string, Promise<Cloud | null>>} pending column-set key -> load
 * @property {boolean} ready first load finished
 * @property {Promise<Cloud | null> | null} first the first load
 */

const MB = 2 ** 20;

export class FrameBuffer {
  /** @param {{budgetMB?: number, ahead?: number, behind?: number}} [o] */
  constructor(o = {}) {
    this.budget = (o.budgetMB ?? 256) * MB;
    this.ahead = o.ahead ?? 1;
    this.behind = o.behind ?? 1;
    /** @type {Map<string, Entry>} */
    this.map = new Map();
    this.bytes = 0;
    this.tick = 0;
    this.counters = { hits: 0, misses: 0, evictions: 0, evicted_bytes: 0, column_fetches: 0, prefetch_requests: 0,
      prefetch_hits: 0, prefetch_dropped: 0, errors: 0 };
    /** @type {Array<{run: string, seq: string, index: number, sensor: string, fields: string[], fetch: Fetcher}>} */
    this.queue = [];
    this.active = 0;          // read-ahead loads running
    this.foreground = 0;      // foreground loads running
    this.maxPrefetch = 2;
  }

  /** @param {string} run @param {string} seq @param {number} index @param {string} sensor */
  key(run, seq, index, sensor) { return `${run}\u0000${seq}\u0000${index}\u0000${sensor}`; }

  /**
   * The cloud with at least `fields` (null = every column the backend offers), loading what is missing.
   * Fields the sensor does not have are ignored.
   * @param {Fetcher} fetch @param {string} run @param {string} seq @param {number} index @param {string} sensor
   * @param {string[] | null} fields @param {{signal?: AbortSignal, prefetch?: boolean}} [o]
   * @returns {Promise<Cloud | null>}
   */
  get(fetch, run, seq, index, sensor, fields, o = {}) {
    const key = this.key(run, seq, index, sensor);
    const e = this.map.get(key);
    if (e && !e.ready) {
      // first load still running (often a read-ahead): wait for it, then top up columns
      if (!o.prefetch && e.prefetched) { this.counters.prefetch_hits++; e.prefetched = false; }
      e.used = ++this.tick;
      return withSignal(/** @type {Promise<any>} */ (e.first).then(() => this.get(fetch, run, seq, index, sensor, fields, { prefetch: true })), o.signal);
    }
    if (e) {
      e.used = ++this.tick;
      const need = e.cloud ? missingColumns(e.cloud, fields) : [];
      if (!need.length) {
        if (!o.prefetch) {
          this.counters.hits++;
          if (e.prefetched) { this.counters.prefetch_hits++; e.prefetched = false; }
        }
        return withSignal(Promise.resolve(e.cloud), o.signal);
      }
      if (!o.prefetch) this.counters.misses++;
      return withSignal(this._load(fetch, key, e, run, seq, index, sensor, need, !!o.prefetch), o.signal);
    }
    if (!o.prefetch) this.counters.misses++;
    /** @type {Entry} */
    const ne = { cloud: null, bytes: 0, used: ++this.tick, prefetched: !!o.prefetch, pending: new Map(), ready: false, first: null };
    this.map.set(key, ne);
    ne.first = this._load(fetch, key, ne, run, seq, index, sensor, fields, !!o.prefetch);
    return withSignal(ne.first, o.signal);
  }

  /**
   * @param {Fetcher} fetch @param {string} key @param {Entry} e @param {string} run @param {string} seq
   * @param {number} index @param {string} sensor @param {string[] | null} want @param {boolean} prefetch
   * @returns {Promise<Cloud | null>}
   */
  _load(fetch, key, e, run, seq, index, sensor, want, prefetch) {
    const pk = want ? want.slice().sort().join(',') : '*';
    let p = e.pending.get(pk);
    if (p) return p;
    if (!prefetch) this.foreground++;
    this.counters.column_fetches++;
    p = fetch(run, seq, index, sensor, want).then((buf) => {
      const part = parseCloud(buf);
      if (e.cloud) mergeColumns(e.cloud, part);
      else e.cloud = part;
      e.ready = true;
      this._account(key, e);
      return e.cloud;
    }, (err) => {
      if (err && err.status === 404) {   // this frame has no points for the sensor
        e.ready = true;
        return null;
      }
      this.counters.errors++;
      if (!e.ready && this.map.get(key) === e) this.map.delete(key);
      throw err;
    }).finally(() => {
      e.pending.delete(pk);
      if (!prefetch) this.foreground--;
      this._pump();
    });
    e.pending.set(pk, p);
    return p;
  }

  /** @param {string} key @param {Entry} e */
  _account(key, e) {
    const b = e.cloud ? cloudBytes(e.cloud) : 0;
    this.bytes += b - e.bytes;
    e.bytes = b;
    this._evict(key);
  }

  /** @param {string} [keep] */
  _evict(keep) {
    if (this.bytes <= this.budget) return;
    const order = Array.from(this.map.entries()).sort((a, b) => a[1].used - b[1].used);
    for (const [k, e] of order) {
      if (this.bytes <= this.budget) break;
      if (k === keep || e.pending.size) continue;
      this.map.delete(k);
      this.bytes -= e.bytes;
      this.counters.evictions++;
      this.counters.evicted_bytes += e.bytes;
    }
  }

  /**
   * Queue read-ahead of the frames around `index` (+ahead / -behind, nearest first). Replaces the queue.
   * @param {Fetcher} fetch @param {string} run @param {string} seq @param {number[]} frames ordered frame indices
   * @param {number} index @param {Array<{sensor: string, fields: string[]}>} wants
   */
  prefetch(fetch, run, seq, frames, index, wants) {
    const pos = frames.indexOf(index);
    if (pos < 0) return;
    const around = [];
    for (let d = 1; d <= Math.max(this.ahead, this.behind); d++) {
      if (d <= this.ahead && frames[pos + d] !== undefined) around.push(frames[pos + d]);
      if (d <= this.behind && frames[pos - d] !== undefined) around.push(frames[pos - d]);
    }
    this.counters.prefetch_dropped += this.queue.length;
    this.queue = [];
    for (const f of around) {
      for (const w of wants) {
        const e = this.map.get(this.key(run, seq, f, w.sensor));
        if (e && (!e.ready || !e.cloud || !missingColumns(e.cloud, w.fields).length)) continue;
        this.queue.push({ run, seq, index: f, sensor: w.sensor, fields: w.fields, fetch });
      }
    }
    this._pump();
  }

  _pump() {
    while (this.queue.length && this.active < this.maxPrefetch && this.foreground === 0) {
      const j = /** @type {any} */ (this.queue.shift());
      this.active++;
      this.counters.prefetch_requests++;
      this.get(j.fetch, j.run, j.seq, j.index, j.sensor, j.fields, { prefetch: true })
        .catch(() => {})
        .finally(() => { this.active--; this._pump(); });
    }
  }

  /** Has the cloud with these fields (no load). @param {string} run @param {string} seq @param {number} index @param {string} sensor @param {string[]} [fields] */
  has(run, seq, index, sensor, fields = []) {
    const e = this.map.get(this.key(run, seq, index, sensor));
    if (!e || !e.ready) return false;
    return e.cloud === null || !missingColumns(e.cloud, fields).length;
  }

  stats() {
    let inflight = 0;
    for (const e of this.map.values()) inflight += e.pending.size;
    return { budget_bytes: this.budget, used_bytes: this.bytes, items: this.map.size, inflight,
      queued: this.queue.length, ahead: this.ahead, behind: this.behind, ...this.counters };
  }

  /** Drop everything that is not loading; returns freed bytes. */
  clear() {
    let freed = 0;
    for (const [k, e] of Array.from(this.map.entries())) {
      if (e.pending.size) continue;
      freed += e.bytes;
      this.map.delete(k);
    }
    this.bytes -= freed;
    this.queue = [];
    return freed;
  }

  /** @param {number} mb */
  setBudget(mb) {
    if (!(mb > 0)) throw new Error('budget must be > 0 MB');
    this.budget = mb * MB;
    this._evict();
  }

  /** @param {number} ahead @param {number} behind @param {number} [parallel] read-ahead loads at a time */
  setWindow(ahead, behind, parallel = 2) {
    this.maxPrefetch = parallel;
    this.ahead = Math.max(0, Math.min(10, Math.round(ahead)));
    this.behind = Math.max(0, Math.min(10, Math.round(behind)));
  }
}

/**
 * Columns of `fields` (null = all available) the cloud does not have yet and the backend offers.
 * @param {Cloud} c @param {string[] | null} fields
 */
export function missingColumns(c, fields) {
  const avail = c.header.available || c.header.columns;
  return (fields === null ? avail : fields).filter((f) => !(f in c.cols) && avail.includes(f));
}

/** @param {Cloud} c */
function cloudBytes(c) {
  let b = 512;
  /** @type {Set<ArrayBufferLike>} */
  const seen = new Set();
  for (const col of Object.values(c.cols)) {
    if (!seen.has(col.buffer)) { seen.add(col.buffer); b += col.buffer.byteLength; }
  }
  return b;
}

/** Add the columns of `part` (same frame, same count) to `cloud`. @param {Cloud} cloud @param {Cloud} part */
export function mergeColumns(cloud, part) {
  if (part.n !== cloud.n) throw new Error(`column merge: ${part.n} points, expected ${cloud.n}`);
  part.header.columns.forEach((name, j) => {
    if (name in cloud.cols) return;
    cloud.cols[name] = part.cols[name];
    cloud.header.columns.push(name);
    (cloud.header.column_kinds || (cloud.header.column_kinds = [])).push((part.header.column_kinds || [])[j] || 'raw');
    (cloud.header.units || (cloud.header.units = [])).push((part.header.units || [])[j] || '');
  });
}

/**
 * Follow `p`, but reject with AbortError when `signal` aborts (the load itself continues for other users).
 * @template T @param {Promise<T>} p @param {AbortSignal} [signal] @returns {Promise<T>}
 */
export function withSignal(p, signal) {
  if (!signal) return p;
  if (signal.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
  return new Promise((res, rej) => {
    const onAbort = () => rej(new DOMException('Aborted', 'AbortError'));
    signal.addEventListener('abort', onAbort, { once: true });
    p.then((v) => { signal.removeEventListener('abort', onAbort); res(v); },
      (e) => { signal.removeEventListener('abort', onAbort); rej(e); });
  });
}

/** The process-wide buffer (one per page). */
export const frameBuffer = new FrameBuffer();
if (typeof window !== 'undefined') /** @type {any} */ (window).gtwbFrameBuffer = frameBuffer;
