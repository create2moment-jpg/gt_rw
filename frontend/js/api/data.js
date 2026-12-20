// @ts-check
/**
 * Data service: higher-level loading on top of ApiClient.
 *  - frame JSON (+analysis) with the current analysis thresholds
 *  - TensorBundle per frame (idx JSON + blob fetched once, LRU-cached; missing -> null)
 *  - "current" bundle for the store's run/seq/frame
 *  - prefetch of neighbouring frames for smooth scrubbing/playback
 */
import { LRU, isAbortError } from '../core/util.js';
import { TensorBundle } from '../core/tensors.js';
import { indexFrame, modelInfo, frameList } from '../core/frameIndex.js';
import { perPoint, reducePoints } from '../core/profile.js';

/** @typedef {import('./client.js').ApiClient} ApiClient */
/** @typedef {import('../core/store.js').Store} Store */

/**
 * @typedef {Object} FrameBundle
 * @property {string} run
 * @property {string} seq
 * @property {number} index
 * @property {any} manifest
 * @property {ReturnType<typeof modelInfo>} model
 * @property {any} frame
 * @property {import('../core/frameIndex.js').FrameIndex} fi
 * @property {TensorBundle | null} tensors
 * @property {string | null} tensorError
 */

export class DataService {
  /**
   * @param {ApiClient} client
   * @param {Store} store
   */
  constructor(client, store) {
    this.client = client;
    this.store = store;
    /** @type {LRU<string, Promise<TensorBundle | null>>} */
    this.tensorCache = new LRU(10);
    /** @type {Map<string, string>} */
    this.tensorErrors = new Map();
    /** @type {Map<string, Promise<any | null>>} */
    this.profileCache = new Map();
    /** The last manifest of each run that was loaded, readable without waiting (state normalisation, see core/frameIndex.js normalizeNav). @type {Map<string, any>} */
    this.manifests = new Map();
  }

  /** The manifest of a run when it has been loaded already, else null. @param {string | null} run */
  peekManifest(run) {
    return (run && this.manifests.get(run)) || null;
  }

  /** Forget everything cached here (manifests, tensor bundles, profiles): the next request asks the backend. */
  clearCaches() {
    this.manifests.clear();
    this.tensorCache.clear();
    this.tensorErrors.clear();
    this.profileCache.clear();
  }

  thresholds() {
    const f = this.store.getState().filters;
    return { score_thr: f.scoreThr, dist_thr: f.distThr };
  }

  /** @param {string} run @param {AbortSignal} [signal] */
  manifest(run, signal) {
    return Promise.resolve(this.client.manifest(run, { signal })).then((m) => {
      if (m && typeof m === 'object') this.manifests.set(run, m);
      return m;
    });
  }

  /**
   * Optional server-resolved profile (GET /api/runs/{run}/profile). Resolves to null when the
   * route is missing or fails: the profile is always resolvable client-side from the manifest.
   * @param {string} run
   * @returns {Promise<any | null>}
   */
  serverProfile(run) {
    let p = this.profileCache.get(run);
    if (!p) {
      p = this.client.profile(run).then(
        (v) => (v && typeof v === 'object' ? v : null),
        () => null,
      );
      this.profileCache.set(run, p);
    }
    return p;
  }

  /**
   * Resolved model facts + profile of a run (manifest first, /profile only fills gaps).
   * @param {string} run @param {AbortSignal} [signal]
   */
  async model(run, signal) {
    const [manifest, server] = await Promise.all([this.manifest(run, signal), withSignal(this.serverProfile(run), signal)]);
    return modelInfo(manifest, { server });
  }

  /** @param {string} run @param {string} seq @param {number} index @param {AbortSignal} [signal] */
  frame(run, seq, index, signal) {
    return this.client.frame(run, seq, index, this.thresholds(), { signal });
  }

  /**
   * Tensor bundle for a frame or null when the capture has no tensors (404) or loading failed.
   * The idx and blob are requested in parallel; the bundle is cached (shared across tabs).
   * @param {string} run @param {string} seq @param {number} index @param {AbortSignal} [signal]
   * @returns {Promise<TensorBundle | null>}
   */
  tensors(run, seq, index, signal) {
    const key = `${run}/${seq}/${index}`;
    const hit = this.tensorCache.get(key);
    if (hit) return withSignal(hit, signal);
    // The shared load is not tied to one caller's signal; callers can still abandon it.
    const p = Promise.all([
      this.client.tensorIndex(run, seq, index),
      this.client.tensorBlob(run, seq, index),
    ]).then(
      ([idx, buf]) => {
        const b = new TensorBundle(idx, buf);
        this.tensorErrors.delete(key);
        return b;
      },
      (err) => {
        this.tensorCache.delete(key);
        if (isAbortError(err)) throw err;
        this.tensorErrors.set(key, err && err.status === 404 ? 'no tensors captured for this frame' : String(err && err.message ? err.message : err));
        return null;
      },
    );
    this.tensorCache.set(key, p);
    return withSignal(p, signal);
  }

  /**
   * Everything needed to render the store's current frame.
   * @param {{signal?: AbortSignal, tensors?: boolean, run?: string | null}} [opts]
   * @returns {Promise<FrameBundle | null>} null when no run/seq is selected
   */
  async current(opts = {}) {
    const s = this.store.getState();
    const run = opts.run === undefined ? s.run : opts.run;
    if (!run || !s.seq) return null;
    return this.bundle(run, s.seq, s.frame, opts);
  }

  /**
   * @param {string} run @param {string} seq @param {number} index
   * @param {{signal?: AbortSignal, tensors?: boolean}} [opts]
   * @returns {Promise<FrameBundle>}
   */
  async bundle(run, seq, index, opts = {}) {
    const [manifest, frame, tensors, server] = await Promise.all([
      this.manifest(run, opts.signal),
      this.frame(run, seq, index, opts.signal),
      opts.tensors === false ? Promise.resolve(null) : this.tensors(run, seq, index, opts.signal),
      withSignal(this.serverProfile(run), opts.signal),
    ]);
    const slotShape = tensors ? tensors.shape('q.slot_type') : null;
    const model = modelInfo(manifest, {
      server,
      hasAttention: tensors ? tensors.has('q.layer.attn_topk_idx') : null,
      numSlots: slotShape ? slotShape[0] : null,
    });
    return {
      run, seq, index, manifest, model, frame, fi: indexFrame(frame), tensors,
      tensorError: opts.tensors === false ? null : this.tensorErrors.get(`${run}/${seq}/${index}`) ?? null,
    };
  }

  /** @param {string} run @param {string} seq @param {number} index @param {number} slot @param {AbortSignal} [signal] */
  query(run, seq, index, slot, signal) {
    return this.client.query(run, seq, index, slot, { signal });
  }

  /** @param {string} run @param {string} seq @param {AbortSignal} [signal] */
  tracks(run, seq, signal) {
    return this.client.tracks(run, seq, this.thresholds(), { signal });
  }

  /** @param {string} run @param {AbortSignal} [signal] */
  summary(run, signal) {
    return this.client.summary(run, this.thresholds(), { signal });
  }

  /** @param {string} a @param {string} b @param {string} seq @param {number} index @param {AbortSignal} [signal] */
  compare(a, b, seq, index, signal) {
    return this.client.compare(a, b, seq, index, this.thresholds(), { signal });
  }

  /**
   * Warm caches for neighbouring frames (frame JSON always, tensors when asked).
   * @param {boolean} [withTensors]
   */
  async prefetchAround(withTensors = false) {
    const s = this.store.getState();
    if (!s.run || !s.seq) return;
    try {
      const manifest = await this.manifest(s.run);
      const frames = frameList(manifest, s.seq);
      const pos = frames.indexOf(s.frame);
      if (pos < 0) return;
      for (const d of [1, -1, 2]) {
        const idx = frames[pos + d];
        if (idx === undefined) continue;
        this.frame(s.run, s.seq, idx).catch(() => {});
        if (withTensors && Math.abs(d) === 1) this.tensors(s.run, s.seq, idx).catch(() => {});
      }
    } catch {
      /* prefetch is best effort */
    }
  }
}

/**
 * Make a shared promise abandonable by one caller.
 * @template T
 * @param {Promise<T>} p
 * @param {AbortSignal} [signal]
 * @returns {Promise<T>}
 */
export function withSignal(p, signal) {
  if (!signal) return p;
  if (signal.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(new DOMException('Aborted', 'AbortError'));
    signal.addEventListener('abort', onAbort, { once: true });
    p.then(
      (v) => { signal.removeEventListener('abort', onAbort); resolve(v); },
      (e) => { signal.removeEventListener('abort', onAbort); reject(e); },
    );
  });
}

/**
 * Per-query view built from tensors (no extra request). Missing tensors yield nulls.
 * @param {TensorBundle | null} T
 * @param {number} slot
 * @param {number} numLayers
 */
export function queryFromTensors(T, slot, numLayers) {
  if (!T) return null;
  const vShape = T.shape('q.layer.cam_valid');
  const C = vShape ? vShape[vShape.length - 1] : 0;
  const K = T.shape('q.layer.attn_topk_idx')?.[2] ?? 0;
  /** @param {any} v */
  const arr = (v) => (v ? Array.from(v) : null);
  /** @param {ArrayLike<number>[] | null} blocks */
  const arrs = (blocks) => (blocks ? blocks.map((b) => Array.from(b)) : null);
  const layers = [];
  for (let l = 0; l < numLayers; l++) {
    // Rank rules (schema 1.1): P > 1 adds a point axis; *_pp fields hold one entry per point and
    // the classic fields hold the per-query summary (first point / any-valid / mean norm / summed weight).
    const sp = perPoint(T, 'q.layer.sample_point', l, slot);
    const uvp = perPoint(T, 'q.layer.cam_uv', l, slot);
    const vp = perPoint(T, 'q.layer.cam_valid', l, slot);
    const np = perPoint(T, 'q.layer.sensor_norm', l, slot);
    const xp = perPoint(T, 'q.layer.xattn_w', l, slot);
    const uv = uvp ? uvp[0] : null;
    const idx = T.sub('q.layer.attn_topk_idx', l, slot);
    const w = T.sub('q.layer.attn_topk_w', l, slot);
    const emb = T.sub('q.layer.embedding', l, slot);
    let embNorm = null;
    if (emb) {
      let s = 0;
      for (let i = 0; i < emb.length; i++) s += emb[i] * emb[i];
      embNorm = Math.sqrt(s);
    }
    layers.push({
      score: T.at('q.layer.score', l, slot),
      cls: T.at('q.layer.cls', l, slot),
      center: arr(T.sub('q.layer.center', l, slot)),
      size: arr(T.sub('q.layer.size', l, slot)),
      yaw: T.at('q.layer.yaw', l, slot),
      sample_point: sp ? Array.from(sp[0]) : null,
      sample_points: arrs(sp),
      cam_uv: uv ? Array.from({ length: C }, (_, c) => [uv[c * 2], uv[c * 2 + 1]]) : null,
      cam_valid: reducePoints(vp, 'any'),
      cam_valid_pp: arrs(vp),
      sensor_norm: reducePoints(np, 'mean'),
      sensor_norm_pp: arrs(np),
      xattn_w: reducePoints(xp, 'sum'),
      xattn_w_pp: arrs(xp),
      attn_topk: idx && w ? Array.from({ length: K }, (_, k) => [idx[k], w[k]]) : null,
      embedding_norm: embNorm,
    });
  }
  return {
    slot,
    slot_type: T.at('q.slot_type', slot),
    track_id: T.at('q.track_id', slot),
    num_misses: T.at('q.num_misses', slot),
    ref_point: arr(T.sub('q.ref_point', slot)),
    layers,
  };
}
