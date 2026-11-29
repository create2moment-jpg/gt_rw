// @ts-check
/**
 * Mock backend: synthesises contract-conformant responses (schemas/README.md) so the UI can be
 * developed without the Python backend. Enabled with `?mock=1` or automatically when
 * /api/health is unreachable.
 *
 * The data is a deterministic, temporally consistent simulation that mimics the real model:
 *   - 896 learned slots with fixed reference points (per run) + 256 memory slots carried from
 *     the previous frame's top-256 (memory_selected_slots), constant-velocity propagation;
 *   - an object can only be found by a learned slot whose reference point is within 10 m
 *     (the +-10 m residual), so sparse reference-point regions produce coverage misses;
 *   - track birth (learned slot score >= 0.5), explicit death (misses > 4) and eviction
 *     (active track not in the top-256, F-32) with resulting ID switches;
 *   - per-layer score/centre/sample point, cylindrical camera projection, per-sensor norms
 *     where out-of-view cameras contribute a constant (F-10), head-averaged self-attention top-K.
 * Nothing here is real model output; the UI shows a MOCK badge.
 */
import { hash01, mulberry32, gauss, LRU } from '../core/util.js';
import { iouBev, pointInBox, projectCylindrical, cameraRotationFromYaw, egoDistance } from '../core/geometry.js';
import { packTensors } from '../core/tensors.js';
import { encodeF16 } from '../core/f16.js';

const NL = 896;
const NM = 256;
const N = NL + NM;
const L = 4;
const TOPK = 256;
const ATT_K = 8;
const EMB = 32;
const DT = 0.1;
const EGO_SPEED = 8;
const BEV = { x: [-96, 192], y: [-48, 48], z: [-5, 5] };

const CLASSES = ['car', 'truck', 'bus', 'pedestrian', 'cyclist', 'motorcycle'];
const CLASS_W = [0.5, 0.1, 0.04, 0.18, 0.1, 0.08];
const CLASS_SIZE = [[4.5, 1.9, 1.6], [9.0, 2.5, 3.2], [12.0, 2.6, 3.2], [0.7, 0.7, 1.75], [1.8, 0.7, 1.7], [2.1, 0.8, 1.5]];
const CLASS_SPEED = [10, 8, 7, 1.3, 4, 9];
const CONFUSE = [1, 0, 1, 4, 5, 4];

/** Constant per-camera vector norm leaked by out-of-view samples (F-10). */
const CAM_LEAK = [1.71, 1.64, 1.82, 1.66, 1.93];

export const MOCK_RUNS = [
  { run_id: 'mock_baseline', created: '2026-11-20T10:00:00Z', seed: 11, quality: 0, notes: 'Synthetic baseline (prioritise_tracks=False behaviour)' },
  { run_id: 'mock_variant_prio', created: '2026-11-24T16:30:00Z', seed: 23, quality: 1, notes: 'Synthetic variant: tracked objects keep memory (fewer evictions), slightly better recall' },
];
export const MOCK_SEQS = [
  { id: 'seq_0001', name: 'highway_mixed', frames: 120, objects: 70, seed: 101 },
  { id: 'seq_0002', name: 'urban_dense', frames: 60, objects: 120, seed: 202 },
];

export class MockHttpError extends Error {
  /** @param {number} status @param {string} message */
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function makeCameras() {
  /** @param {string} id @param {number} yaw @param {number[]} t */
  const tv = (id, yaw, t) => ({
    id, model: 'cylindrical', image: null, image_size: [640, 320],
    intrinsics: { fu: 183, fv: 183, u0: 320, v0: 150 }, R: cameraRotationFromYaw(yaw, 0.12), t,
  });
  return [
    tv('tv_front', 0, [2.2, 0, 1.6]),
    tv('tv_left', Math.PI / 2, [1.2, 0.95, 1.1]),
    tv('tv_rear', Math.PI, [-1.0, 0, 1.3]),
    tv('tv_right', -Math.PI / 2, [1.2, -0.95, 1.1]),
    { id: 'fc1_front', model: 'cylindrical', image: null, image_size: [800, 400], intrinsics: { fu: 760, fv: 760, u0: 400, v0: 190 }, R: cameraRotationFromYaw(0, 0.02), t: [1.9, 0, 1.45] },
  ];
}
const CAMERAS = makeCameras();
const FEATURE_MAPS = [
  { id: 'tv_front_s16', sensor: 'tv_front', kind: 'camera' },
  { id: 'tv_left_s16', sensor: 'tv_left', kind: 'camera' },
  { id: 'tv_rear_s16', sensor: 'tv_rear', kind: 'camera' },
  { id: 'tv_right_s16', sensor: 'tv_right', kind: 'camera' },
  { id: 'fc1_front_s8', sensor: 'fc1_front', kind: 'camera' },
  { id: 'lidar_s4', sensor: 'lidar', kind: 'bev', stride: 4 },
  { id: 'lidar_s32', sensor: 'lidar', kind: 'bev', stride: 32, fm_shape: [72, 24], fm_cell_m: 4.0 },
];
const C = CAMERAS.length;
const M = FEATURE_MAPS.length;

/** @param {number} x */
const r3 = (x) => Math.round(x * 1000) / 1000;

/** @param {number} u */
function pickClass(u) {
  let acc = 0;
  for (let i = 0; i < CLASS_W.length; i++) {
    acc += CLASS_W[i];
    if (u < acc) return i;
  }
  return 0;
}

/**
 * @typedef {Object} SceneObj
 * @property {number} cls @property {number[]} size @property {number} x0 @property {number} y0 @property {number} z
 * @property {number} yaw @property {number} vx @property {number} vy @property {number} birth @property {number} death
 * @property {boolean} ignore @property {boolean} manual
 */

/** @param {typeof MOCK_SEQS[number]} sd */
function makeScene(sd) {
  const r = mulberry32(sd.seed * 9973 + 1);
  /** @type {SceneObj[]} */
  const objs = [];
  for (let o = 0; o < sd.objects; o++) {
    const cls = pickClass(r());
    const size = CLASS_SIZE[cls].map((v) => v * (0.9 + 0.2 * r()));
    const vru = cls >= 3;
    const side = r() < 0.5 ? -1 : 1;
    const parked = !vru && r() < 0.22;
    const y0 = vru ? side * (6 + r() * 22) : parked ? side * (11 + r() * 20) : side * (1.8 + 3.6 * Math.floor(r() * 4));
    const x0 = -90 + r() * 320;
    const dir = vru ? r() * Math.PI * 2 - Math.PI : side > 0 ? Math.PI : 0;
    const yaw = dir + gauss(r) * 0.03;
    const speed = parked ? 0 : CLASS_SPEED[cls] * (0.6 + 0.8 * r());
    const birth = r() < 0.8 ? 0 : Math.floor(r() * sd.frames * 0.7);
    const death = r() < 0.85 ? sd.frames : birth + 10 + Math.floor(r() * sd.frames);
    objs.push({
      cls, size, x0, y0, z: size[2] / 2, yaw, vx: Math.cos(yaw) * speed, vy: Math.sin(yaw) * speed,
      birth, death, ignore: r() < 0.03, manual: r() < 0.05,
    });
  }
  return objs;
}

/** @param {number} seed */
function makeLearnedRefs(seed) {
  const r = mulberry32(seed * 7919 + 13);
  const out = new Float32Array(NL * 3);
  for (let i = 0; i < NL; i++) {
    let x, y;
    if (r() < 0.6) {
      x = -40 + 130 * r();
      y = -30 + 60 * r();
    } else {
      x = BEV.x[0] + (BEV.x[1] - BEV.x[0]) * r();
      y = BEV.y[0] + (BEV.y[1] - BEV.y[0]) * r();
    }
    out[i * 3] = x;
    out[i * 3 + 1] = y;
    out[i * 3 + 2] = -0.5 + r();
  }
  return out;
}

/**
 * @typedef {Object} GtRec
 * @property {number} id @property {number} obj @property {number} track_id @property {number} cls
 * @property {number[]} center @property {number[]} size @property {number} yaw @property {number[]} velocity
 * @property {boolean} ignore @property {boolean} manual
 */
/**
 * @typedef {Object} SimFrame
 * @property {number} t @property {number} seedBase @property {GtRec[]} gt
 * @property {Float32Array} score @property {Uint8Array} cls @property {Float32Array} center @property {Float32Array} size
 * @property {Float32Array} yaw @property {Float32Array} ref @property {Float32Array} vel @property {Int32Array} obj
 * @property {Uint8Array} kind 0 junk, 1 object, 2 duplicate, 3 background FP, 4 ghost (memory of a vanished object)
 * @property {Int32Array} track @property {Int32Array} misses @property {Uint8Array} late @property {Int32Array} selected
 */
/**
 * @typedef {Object} TrackRec
 * @property {number} track_id @property {number[]} frames @property {number[]} slots @property {number[]} scores
 * @property {number} birth @property {number} end @property {string | null} end_reason
 * @property {Map<number, number>} votes @property {number[]} id_switch_frames
 */

class SeqSim {
  /**
   * @param {typeof MOCK_RUNS[number]} run
   * @param {typeof MOCK_SEQS[number]} sd
   */
  constructor(run, sd) {
    this.run = run;
    this.sd = sd;
    this.scene = makeScene(sd);
    this.refs = makeLearnedRefs(run.seed);
    /** @type {SimFrame[]} */
    this.frames = [];
    /** @type {Map<number, TrackRec>} */
    this.tracks = new Map();
    this.simulate();
  }

  /** @param {number} t */
  egoX(t) {
    return EGO_SPEED * t * DT;
  }

  /** @param {number} t @returns {GtRec[]} */
  gtAt(t) {
    /** @type {GtRec[]} */
    const out = [];
    const ex = this.egoX(t);
    this.scene.forEach((o, i) => {
      if (t < o.birth || t >= o.death) return;
      const x = o.x0 + o.vx * t * DT - ex;
      const y = o.y0 + o.vy * t * DT;
      if (x < BEV.x[0] || x > BEV.x[1] || y < BEV.y[0] || y > BEV.y[1]) return;
      out.push({
        id: out.length, obj: i, track_id: 1000 + i, cls: o.cls, center: [x, y, o.z], size: o.size.slice(),
        yaw: o.yaw, velocity: [o.vx, o.vy], ignore: o.ignore, manual: o.manual,
      });
    });
    return out;
  }

  simulate() {
    const rs = this.run.seed;
    const ss = this.sd.seed;
    const q = this.run.quality;
    let nextTrack = 1;
    /** @type {Map<number, number>} */
    const lastTrackOfObj = new Map();
    let mem = null;
    for (let t = 0; t < this.sd.frames; t++) {
      /** @type {SimFrame} */
      const f = {
        t, seedBase: (rs * 131 + ss) * 1009 + t, gt: this.gtAt(t),
        score: new Float32Array(N).fill(-1), cls: new Uint8Array(N), center: new Float32Array(N * 3), size: new Float32Array(N * 3),
        yaw: new Float32Array(N), ref: new Float32Array(N * 3), vel: new Float32Array(N * 2), obj: new Int32Array(N).fill(-1),
        kind: new Uint8Array(N), track: new Int32Array(N).fill(-1), misses: new Int32Array(N), late: new Uint8Array(N),
        selected: new Int32Array(TOPK),
      };
      f.ref.set(this.refs, 0);
      /** @type {Map<number, number>} */
      const memSlotOfObj = new Map();
      if (mem) {
        for (let j = 0; j < NM; j++) {
          const s = NL + j;
          f.ref[s * 3] = mem.ref[j * 3];
          f.ref[s * 3 + 1] = mem.ref[j * 3 + 1];
          f.ref[s * 3 + 2] = mem.ref[j * 3 + 2];
          f.obj[s] = mem.obj[j];
          f.track[s] = mem.track[j];
          f.misses[s] = mem.misses[j];
          f.cls[s] = mem.cls[j];
          if (mem.obj[j] >= 0 && !memSlotOfObj.has(mem.obj[j])) memSlotOfObj.set(mem.obj[j], s);
        }
      } else {
        // First frame: empty memory tokens near the ego.
        for (let j = 0; j < NM; j++) {
          const s = NL + j;
          f.ref[s * 3] = (hash01(rs, j, 1) - 0.3) * 100;
          f.ref[s * 3 + 1] = (hash01(rs, j, 2) - 0.5) * 80;
        }
      }
      const visible = new Map(f.gt.map((g) => [g.obj, g]));
      /** @type {Set<number>} */
      const taken = new Set();
      const setSlot = (/** @type {number} */ s, /** @type {number[]} */ c, /** @type {number[]} */ sz, /** @type {number} */ yaw, /** @type {number} */ cls, /** @type {number} */ score, /** @type {number} */ kind, /** @type {number} */ obj, /** @type {number[]} */ vel) => {
        f.center[s * 3] = c[0]; f.center[s * 3 + 1] = c[1]; f.center[s * 3 + 2] = c[2];
        f.size[s * 3] = sz[0]; f.size[s * 3 + 1] = sz[1]; f.size[s * 3 + 2] = sz[2];
        f.yaw[s] = yaw; f.cls[s] = cls; f.score[s] = score; f.kind[s] = kind; f.obj[s] = obj;
        f.vel[s * 2] = vel[0]; f.vel[s * 2 + 1] = vel[1];
        taken.add(s);
      };
      const nearestFreeLearned = (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ maxD) => {
        let best = -1;
        let bd = maxD;
        for (let s = 0; s < NL; s++) {
          if (taken.has(s)) continue;
          const d = Math.hypot(this.refs[s * 3] - x, this.refs[s * 3 + 1] - y);
          if (d < bd) { bd = d; best = s; }
        }
        return best;
      };
      // Objects.
      for (const g of f.gt) {
        const o = g.obj;
        if (g.ignore && hash01(rs, ss, o, t, 9) < 0.7) continue;
        let slot = memSlotOfObj.get(o) ?? -1;
        const tracked = slot >= 0;
        if (slot < 0) slot = nearestFreeLearned(g.center[0], g.center[1], 10);
        if (slot < 0) continue; // coverage miss: no learned reference point within the +-10 m residual
        const rnd = mulberry32(Math.floor(hash01(rs, ss, o, t, 0) * 4294967296));
        const dist = egoDistance(g.center);
        const u = hash01(rs, ss, o, t, 1);
        const block = hash01(rs, ss, o, Math.floor(t / 4), 2);
        const pDet = 0.96 - 0.0022 * dist - (g.cls === 3 ? 0.08 : 0) + q * 0.02;
        let score;
        if (block < 0.05 || u > pDet + 0.05) {
          score = tracked && q > 0 ? 0.09 + 0.1 * rnd() : 0.002 + 0.006 * rnd();
        } else if (u > pDet) {
          score = 0.08 + 0.17 * rnd();
        } else {
          score = Math.min(0.99, 0.55 + 0.43 * (1 - dist / 300) * (0.7 + 0.3 * rnd()));
        }
        const sig = 0.15 + 0.004 * dist;
        const c = [g.center[0] + gauss(rnd) * sig, g.center[1] + gauss(rnd) * sig, g.center[2] + gauss(rnd) * 0.1];
        if (hash01(rs, ss, o, t, 3) < 0.035) {
          const a = rnd() * Math.PI * 2;
          const d = 2.6 + rnd();
          c[0] += Math.cos(a) * d;
          c[1] += Math.sin(a) * d;
        }
        const cls = hash01(rs, ss, o, t, 4) < 0.02 ? CONFUSE[g.cls] : g.cls;
        const sz = g.size.map((v) => v * (1 + gauss(rnd) * 0.05));
        const yaw = g.yaw + gauss(rnd) * (g.cls === 3 ? 0.3 : 0.05);
        setSlot(slot, c, sz, yaw, cls, score, 1, o, [g.velocity[0] + gauss(rnd) * 0.3, g.velocity[1] + gauss(rnd) * 0.3]);
        if (score > 0.6 && hash01(rs, ss, o, t, 5) < 0.05) {
          const s2 = nearestFreeLearned(c[0], c[1], 10);
          if (s2 >= 0) {
            setSlot(s2, [c[0] + 0.5 * gauss(rnd), c[1] + 0.4 * gauss(rnd), c[2]], sz, yaw, cls, score * 0.75, 2, -1, [g.velocity[0], g.velocity[1]]);
          }
        }
      }
      // Ghosts: memory slots whose object is gone keep predicting with decaying score.
      if (mem) {
        for (let j = 0; j < NM; j++) {
          const s = NL + j;
          if (taken.has(s)) continue;
          const o = mem.obj[j];
          if (o >= 0 && (!visible.has(o) || memSlotOfObj.get(o) !== s)) {
            const c = [f.ref[s * 3], f.ref[s * 3 + 1], f.ref[s * 3 + 2]];
            const cls = mem.cls[j];
            setSlot(s, c, mem.size.slice(j * 3, j * 3 + 3), mem.yaw[j], cls, mem.score[j] * 0.55, 4, o, [0, 0]);
          }
        }
      }
      // Background FPs.
      const nBg = Math.floor(3 + 7 * hash01(rs, ss, t, 6));
      for (let k = 0; k < nBg; k++) {
        const s = Math.floor(hash01(rs, ss, t, 7, k) * NL);
        if (taken.has(s)) continue;
        const rnd = mulberry32(Math.floor(hash01(rs, ss, t, 8, k) * 4294967296));
        const cls = pickClass(rnd());
        const c = [f.ref[s * 3] + gauss(rnd) * 2, f.ref[s * 3 + 1] + gauss(rnd) * 2, CLASS_SIZE[cls][2] / 2];
        setSlot(s, c, CLASS_SIZE[cls].slice(), rnd() * 6 - 3, cls, 0.3 + 0.4 * rnd() * rnd(), 3, -1, [0, 0]);
      }
      // Junk for all remaining slots.
      for (let s = 0; s < N; s++) {
        if (taken.has(s)) continue;
        const u1 = hash01(f.seedBase, s, 10);
        const u2 = hash01(f.seedBase, s, 11);
        const u3 = hash01(f.seedBase, s, 12);
        const cls = pickClass(hash01(f.seedBase, s, 13));
        const score = s < NL ? 0.01 + 0.2 * u1 * u1 * u1 : 0.01 + 0.12 * u1 * u1;
        const c = [f.ref[s * 3] + (u2 - 0.5) * 3, f.ref[s * 3 + 1] + (u3 - 0.5) * 3, CLASS_SIZE[cls][2] / 2];
        f.center[s * 3] = c[0]; f.center[s * 3 + 1] = c[1]; f.center[s * 3 + 2] = c[2];
        const base = CLASS_SIZE[cls];
        f.size[s * 3] = base[0] * 0.8; f.size[s * 3 + 1] = base[1] * 0.8; f.size[s * 3 + 2] = base[2] * 0.8;
        f.yaw[s] = (u2 - 0.5) * 6;
        f.cls[s] = cls;
        f.score[s] = score;
        f.kind[s] = 0;
        if (s < NL) f.obj[s] = -1;
      }
      for (let s = 0; s < N; s++) if (f.score[s] >= 0.3) f.late[s] = hash01(f.seedBase, s, 14) < 0.08 ? 1 : 0;
      // Top-256 = decoded detections = next memory (same set, like the model).
      const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => f.score[b] - f.score[a]);
      for (let k = 0; k < TOPK; k++) f.selected[k] = order[k];
      // Tracking update.
      for (let s = 0; s < N; s++) {
        if (s >= NL && f.track[s] >= 0) {
          if (f.score[s] >= 0.3) f.misses[s] = 0;
          else f.misses[s] += 1;
          if (f.misses[s] > 4) {
            this.endTrack(f.track[s], 'explicit');
            f.track[s] = -1;
          }
        } else if (s < NL) {
          f.misses[s] = 0;
          if (f.score[s] >= 0.5) {
            const id = nextTrack++;
            f.track[s] = id;
            this.tracks.set(id, { track_id: id, frames: [], slots: [], scores: [], birth: t, end: t, end_reason: null, votes: new Map(), id_switch_frames: [] });
          }
        } else if (s >= NL) {
          f.misses[s] = 0;
        }
      }
      const selSet = new Set(Array.from(f.selected));
      for (let s = 0; s < N; s++) {
        const tid = f.track[s];
        if (tid < 0) continue;
        const tr = this.tracks.get(tid);
        if (!tr || tr.end_reason) continue;
        if (!selSet.has(s)) {
          this.endTrack(tid, 'evicted');
          continue;
        }
        tr.frames.push(t);
        tr.slots.push(s);
        tr.scores.push(r3(f.score[s]));
        tr.end = t;
        if (f.kind[s] === 1 && f.score[s] >= 0.3) {
          const o = f.obj[s];
          tr.votes.set(o, (tr.votes.get(o) || 0) + 1);
          const prev = lastTrackOfObj.get(o);
          if (prev !== undefined && prev !== tid) tr.id_switch_frames.push(t);
          lastTrackOfObj.set(o, tid);
        }
      }
      // Next memory from the selected slots (constant velocity + ego-motion compensation).
      const nm = {
        ref: new Float32Array(NM * 3), obj: new Int32Array(NM), track: new Int32Array(NM), misses: new Int32Array(NM),
        cls: new Uint8Array(NM), score: new Float32Array(NM), size: new Float32Array(NM * 3), yaw: new Float32Array(NM),
      };
      for (let j = 0; j < NM; j++) {
        const s = f.selected[j];
        const k = f.kind[s];
        nm.obj[j] = k === 1 || k === 4 ? f.obj[s] : -1;
        nm.track[j] = f.track[s];
        nm.misses[j] = f.misses[s];
        nm.cls[j] = f.cls[s];
        nm.score[j] = f.score[s];
        nm.yaw[j] = f.yaw[s];
        for (let a = 0; a < 3; a++) nm.size[j * 3 + a] = f.size[s * 3 + a];
        nm.ref[j * 3] = f.center[s * 3] + f.vel[s * 2] * DT - EGO_SPEED * DT;
        nm.ref[j * 3 + 1] = f.center[s * 3 + 1] + f.vel[s * 2 + 1] * DT;
        nm.ref[j * 3 + 2] = f.center[s * 3 + 2];
      }
      mem = nm;
      this.frames.push(f);
    }
    for (const tr of this.tracks.values()) if (!tr.end_reason) tr.end_reason = 'sequence_end';
  }

  /** @param {number} tid @param {string} reason */
  endTrack(tid, reason) {
    const tr = this.tracks.get(tid);
    if (tr && !tr.end_reason) tr.end_reason = reason;
  }
}

// ---------- per-layer quantities (deterministic functions of the sim frame) ----------

/** @param {SimFrame} f @param {number} s @param {number} l */
function layerScore(f, s, l) {
  const fin = f.score[s];
  if (l >= L - 1) return fin;
  const fac = f.late[s] ? [0.12, 0.3, 0.62, 1][l] : [0.6, 0.82, 0.94, 1][l];
  const j = (hash01(f.seedBase, s, l, 20) - 0.5) * 0.08 * (L - 1 - l);
  return Math.max(0, Math.min(1, fin * (fac + j)));
}

/** @param {SimFrame} f @param {number} s @param {number} l @param {Float32Array | number[]} out @param {number} o */
function layerCenter(f, s, l, out, o) {
  const w = [0.55, 0.85, 0.96, 1][Math.min(l, 3)];
  const k = (L - 1 - l) * 0.15;
  for (let a = 0; a < 3; a++) {
    const ref = f.ref[s * 3 + a];
    const fin = f.center[s * 3 + a];
    out[o + a] = ref + (fin - ref) * w + (a < 2 ? (hash01(f.seedBase, s, l, 21 + a) - 0.5) * 2 * k : 0);
  }
}

/** @param {SimFrame} f @param {number} s @param {number} l @param {Float32Array | number[]} out @param {number} o */
function samplePoint(f, s, l, out, o) {
  const tmp = [0, 0, 0];
  if (l > 0) layerCenter(f, s, l - 1, tmp, 0);
  for (let a = 0; a < 3; a++) {
    const ref = f.ref[s * 3 + a];
    const base = l > 0 ? ref + (tmp[a] - ref) * 0.7 : ref;
    let v = base + (hash01(f.seedBase, s, l, 30 + a) - 0.5) * 0.4;
    v = Math.max(ref - 10, Math.min(ref + 10, v));
    out[o + a] = v;
  }
}

/** @param {SimFrame} f @param {number} s */
function lastLayerValidCams(f, s) {
  const p = [0, 0, 0];
  samplePoint(f, s, L - 1, p, 0);
  let n = 0;
  for (const cam of CAMERAS) if (projectCylindrical(p, cam).valid) n++;
  return n;
}

// ---------- analysis ----------

/**
 * Greedy centre-distance matching (score-descending), mirroring the design doc.
 * @param {SeqSim} sim @param {number} t @param {number} scoreThr @param {number} distThr
 */
function analyze(sim, t, scoreThr, distThr) {
  const f = sim.frames[t];
  const gts = f.gt;
  const dets = detectionsOf(f);
  const matchedGt = new Map();
  /** @type {any[]} */
  const detAna = [];
  const above = dets.filter((d) => d.score >= scoreThr);
  const statusById = new Map();
  for (const d of above) {
    let best = -1;
    let bd = distThr;
    for (const g of gts) {
      if (g.ignore || g.cls !== d.cls || matchedGt.has(g.id)) continue;
      const dd = Math.hypot(g.center[0] - d.center[0], g.center[1] - d.center[1]);
      if (dd <= bd) { bd = dd; best = g.id; }
    }
    if (best >= 0) {
      matchedGt.set(best, d.id);
      statusById.set(d.id, { status: 'TP', gt: best });
    } else statusById.set(d.id, { status: 'FP', gt: -1 });
  }
  for (const d of dets) {
    const st = statusById.get(d.id) || { status: 'BELOW', gt: -1 };
    let gtId = st.gt;
    let nd = Infinity;
    let ndAny = Infinity;
    let nAnyId = -1;
    let nSameId = -1;
    for (const g of gts) {
      if (g.ignore) continue;
      const dd = Math.hypot(g.center[0] - d.center[0], g.center[1] - d.center[1]);
      if (dd < ndAny) { ndAny = dd; nAnyId = g.id; }
      if (g.cls === d.cls && dd < nd) { nd = dd; nSameId = g.id; }
    }
    if (gtId < 0) gtId = nSameId >= 0 && nd <= 4 ? nSameId : nAnyId;
    const g = gtId >= 0 ? gts[gtId] : null;
    const dist = g ? Math.hypot(g.center[0] - d.center[0], g.center[1] - d.center[1]) : null;
    const iou = g ? iouBev(d, g) : null;
    /** @type {any[]} */
    const hyps = [];
    if (st.status === 'FP') {
      const s = d.query;
      for (const o of above) {
        if (o.id === d.id || o.cls !== d.cls) continue;
        const dd = Math.hypot(o.center[0] - d.center[0], o.center[1] - d.center[1]);
        if (dd <= 1.0 && statusById.get(o.id)?.status === 'TP') {
          hyps.push({ code: 'duplicate', label: 'Duplicate of a TP', evidence: `det ${o.id} (TP, score ${o.score.toFixed(2)}) at ${dd.toFixed(2)} m, same class` });
          break;
        }
      }
      if (nd > distThr && nd <= 4) hyps.push({ code: 'localization', label: 'Localisation error', evidence: `nearest same-class GT ${nSameId} at ${nd.toFixed(2)} m (dist_thr ${distThr})` });
      if (nAnyId >= 0 && ndAny <= distThr && gts[nAnyId].cls !== d.cls) hyps.push({ code: 'class_confusion', label: 'Class confusion', evidence: `GT ${nAnyId} of class ${CLASSES[gts[nAnyId].cls]} at ${ndAny.toFixed(2)} m` });
      if (ndAny > 4) hyps.push({ code: 'background', label: 'Background', evidence: `no GT of any class within 4 m (nearest ${Number.isFinite(ndAny) ? ndAny.toFixed(1) : '∞'} m)` });
      if (s >= NL && (f.kind[s] === 4 || f.obj[s] < 0) && f.track[s] >= 0) hyps.push({ code: 'temporal_carryover', label: 'Temporal carry-over', evidence: `memory slot ${s}, track ${f.track[s]}, no matching GT for its track in the previous frame` });
      const nv = lastLayerValidCams(f, s);
      if (nv <= 1) hyps.push({ code: 'fov_border', label: 'FOV border / out of view', evidence: `last-layer sample point valid in ${nv} camera(s)` });
      const s0 = layerScore(f, s, 0);
      if (s0 < scoreThr && d.score >= scoreThr) hyps.push({ code: 'late_layer_rise', label: 'Late-layer rise', evidence: `score L0 ${s0.toFixed(2)} < ${scoreThr} <= L${L - 1} ${d.score.toFixed(2)}` });
      for (const ig of f.gt) {
        if (ig.ignore && pointInBox(d.center[0], d.center[1], ig.center, ig.size, ig.yaw)) {
          hyps.push({ code: 'ignore_region', label: 'Inside ignore region', evidence: `centre inside ignore GT ${ig.id}` });
          break;
        }
      }
    }
    detAna.push({ id: d.id, status: st.status, gt_id: gtId >= 0 ? gtId : null, dist: dist === null ? null : r3(dist), iou_bev: iou === null ? null : r3(iou), hypotheses: hyps });
  }
  const gtAna = gts.map((g) => {
    let nd = Infinity;
    for (const d of above) {
      if (d.cls !== g.cls) continue;
      nd = Math.min(nd, Math.hypot(g.center[0] - d.center[0], g.center[1] - d.center[1]));
    }
    const status = g.ignore ? 'IGNORED' : matchedGt.has(g.id) ? 'TP' : 'FN';
    return { id: g.id, status, det_id: matchedGt.has(g.id) ? matchedGt.get(g.id) : null, nearest_det_dist: Number.isFinite(nd) ? r3(nd) : null };
  });
  /** @type {Array<[number, number, number]>} */
  const duplicates = [];
  for (let i = 0; i < above.length; i++) {
    for (let j = i + 1; j < above.length; j++) {
      const a = above[i];
      const b = above[j];
      if (a.cls !== b.cls) continue;
      const dd = Math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]);
      if (dd < 1.0) duplicates.push([a.id, b.id, r3(dd)]);
    }
  }
  return { det: detAna, gt: gtAna, duplicates };
}

/** @type {WeakMap<SimFrame, any[]>} */
const detMemo = new WeakMap();
/** @param {SimFrame} f */
function detectionsOf(f) {
  const hit = detMemo.get(f);
  if (hit) return hit;
  const out = Array.from(f.selected).map((s, k) => ({
    id: k,
    query: s,
    cls: f.cls[s],
    score: r3(f.score[s]),
    center: [r3(f.center[s * 3]), r3(f.center[s * 3 + 1]), r3(f.center[s * 3 + 2])],
    size: [r3(f.size[s * 3]), r3(f.size[s * 3 + 1]), r3(f.size[s * 3 + 2])],
    yaw: r3(f.yaw[s]),
    velocity: [r3(f.vel[s * 2]), r3(f.vel[s * 2 + 1])],
    track_id: f.track[s],
  }));
  detMemo.set(f, out);
  return out;
}

// ---------- tensors ----------

/** @param {SeqSim} sim @param {number} t */
function buildTensors(sim, t) {
  const f = sim.frames[t];
  const slotType = new Uint8Array(N);
  for (let s = NL; s < N; s++) slotType[s] = 1;
  const score = new Float32Array(L * N);
  const cls = new Uint8Array(L * N);
  const center = new Float32Array(L * N * 3);
  const size = new Float32Array(L * N * 3);
  const yaw = new Float32Array(L * N);
  const sp = new Float32Array(L * N * 3);
  const uv = new Float32Array(L * N * C * 2);
  const valid = new Uint8Array(L * N * C);
  const norm = new Float32Array(L * N * M);
  const attIdx = new Int32Array(L * N * ATT_K);
  const attW = new Float32Array(L * N * ATT_K);
  const emb = new Float32Array(L * N * EMB);
  const p = [0, 0, 0];
  for (let l = 0; l < L; l++) {
    for (let s = 0; s < N; s++) {
      const ln = l * N + s;
      const sc = layerScore(f, s, l);
      score[ln] = sc;
      cls[ln] = l === 0 && hash01(f.seedBase, s, 40) < 0.1 ? (f.cls[s] + 1) % CLASSES.length : f.cls[s];
      layerCenter(f, s, l, center, ln * 3);
      const k = (L - 1 - l);
      for (let a = 0; a < 3; a++) size[ln * 3 + a] = f.size[s * 3 + a] * (1 + (hash01(f.seedBase, s, l, 41 + a) - 0.5) * 0.1 * k);
      yaw[ln] = f.yaw[s] + (hash01(f.seedBase, s, l, 44) - 0.5) * 0.2 * k;
      samplePoint(f, s, l, sp, ln * 3);
      p[0] = sp[ln * 3]; p[1] = sp[ln * 3 + 1]; p[2] = sp[ln * 3 + 2];
      const isObj = f.kind[s] === 1 || f.kind[s] === 2;
      const ev = isObj ? sc : 0.1 * hash01(f.seedBase, s, l, 45);
      const dist = Math.hypot(p[0], p[1]);
      for (let c = 0; c < C; c++) {
        const r = projectCylindrical(p, CAMERAS[c]);
        uv[(ln * C + c) * 2] = r.u;
        uv[(ln * C + c) * 2 + 1] = r.v;
        valid[ln * C + c] = r.valid ? 1 : 0;
        norm[ln * M + c] = r.valid
          ? 2.2 + 5 * ev * (c === 4 ? 1.2 : 1) * Math.exp(-dist / 120) + 0.3 * hash01(f.seedBase, s, l, c, 46)
          : CAM_LEAK[c] + 0.01 * (hash01(f.seedBase, s, l, c, 47) - 0.5);
      }
      norm[ln * M + 5] = 1.0 + 7 * ev * Math.exp(-dist / 70) + 0.2 * hash01(f.seedBase, s, l, 48);
      norm[ln * M + 6] = 1.5 + 2.5 * ev + 0.2 * hash01(f.seedBase, s, l, 49);
      const seedObj = f.obj[s] >= 0 ? f.obj[s] + 7 : s + 100000;
      for (let e = 0; e < EMB; e++) {
        emb[ln * EMB + e] = (hash01(seedObj, e, 50) - 0.5) * 2 * (0.5 + sc) + (hash01(f.seedBase, s, l, e, 51) - 0.5) * 0.3;
      }
    }
    // Self-attention top-K by proximity of layer centres (grid bucketing).
    const cell = 8;
    /** @type {Map<string, number[]>} */
    const grid = new Map();
    for (let s = 0; s < N; s++) {
      const ln = l * N + s;
      const key = Math.floor(center[ln * 3] / cell) + ',' + Math.floor(center[ln * 3 + 1] / cell);
      const arr = grid.get(key);
      if (arr) arr.push(s);
      else grid.set(key, [s]);
    }
    for (let s = 0; s < N; s++) {
      const ln = l * N + s;
      const cx = center[ln * 3];
      const cy = center[ln * 3 + 1];
      const gx = Math.floor(cx / cell);
      const gy = Math.floor(cy / cell);
      /** @type {Array<[number, number]>} */
      const cand = [];
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const arr = grid.get(gx + dx + ',' + (gy + dy));
          if (!arr) continue;
          for (const o of arr) {
            const lo = l * N + o;
            const d = Math.hypot(center[lo * 3] - cx, center[lo * 3 + 1] - cy);
            cand.push([o, -d / 3 + 2.5 * score[lo] + (o === s ? 1 : 0)]);
          }
        }
      }
      let fill = 0;
      while (cand.length < ATT_K) {
        const o = Math.floor(hash01(f.seedBase, s, l, 60, fill++) * N);
        cand.push([o, -6]);
      }
      cand.sort((a, b) => b[1] - a[1]);
      let z = 0;
      for (let k = 0; k < ATT_K; k++) z += Math.exp(cand[k][1]);
      const total = z + 20; // remainder of the softmax mass outside the top-K
      for (let k = 0; k < ATT_K; k++) {
        attIdx[ln * ATT_K + k] = cand[k][0];
        attW[ln * ATT_K + k] = Math.exp(cand[k][1]) / total;
      }
    }
  }
  // Lidar s32 channel-norm map [72, 24]: row i <-> x, column j <-> y (backend fm_layout), 4 m cells.
  const FH = 72, FW = 24;
  const fm = new Float32Array(FH * FW);
  for (let i = 0; i < FH * FW; i++) fm[i] = 0.15 * hash01(f.seedBase, i, 70);
  for (const g of f.gt) {
    const ci = (g.center[0] - BEV.x[0]) / 4;
    const cj = (g.center[1] - BEV.y[0]) / 4;
    const amp = 1 - Math.min(0.8, egoDistance(g.center) / 250);
    for (let i = Math.max(0, Math.floor(ci - 3)); i < Math.min(FH, ci + 3); i++) {
      for (let j = Math.max(0, Math.floor(cj - 3)); j < Math.min(FW, cj + 3); j++) {
        fm[i * FW + j] += amp * Math.exp(-((i - ci) ** 2 + (j - cj) ** 2) / 1.2);
      }
    }
  }
  let mn = Infinity, mx = -Infinity;
  for (const v of fm) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
  const fmU8 = new Uint8Array(FH * FW);
  for (let i = 0; i < fm.length; i++) fmU8[i] = Math.round(((fm[i] - mn) / (mx - mn || 1)) * 255);

  return packTensors([
    { name: 'q.slot_type', dtype: 'u8', shape: [N], data: slotType },
    { name: 'q.track_id', dtype: 'i32', shape: [N], data: f.track },
    { name: 'q.num_misses', dtype: 'i32', shape: [N], data: f.misses },
    { name: 'q.ref_point', dtype: 'f32', shape: [N, 3], data: f.ref },
    { name: 'q.layer.score', dtype: 'f32', shape: [L, N], data: score },
    { name: 'q.layer.cls', dtype: 'u8', shape: [L, N], data: cls },
    { name: 'q.layer.center', dtype: 'f32', shape: [L, N, 3], data: center },
    { name: 'q.layer.size', dtype: 'f32', shape: [L, N, 3], data: size },
    { name: 'q.layer.yaw', dtype: 'f32', shape: [L, N], data: yaw },
    { name: 'q.layer.sample_point', dtype: 'f32', shape: [L, N, 3], data: sp },
    { name: 'q.layer.cam_uv', dtype: 'f32', shape: [L, N, C, 2], data: uv },
    { name: 'q.layer.cam_valid', dtype: 'u8', shape: [L, N, C], data: valid },
    { name: 'q.layer.sensor_norm', dtype: 'f32', shape: [L, N, M], data: norm },
    { name: 'q.layer.attn_topk_idx', dtype: 'i32', shape: [L, N, ATT_K], data: attIdx },
    { name: 'q.layer.attn_topk_w', dtype: 'f32', shape: [L, N, ATT_K], data: attW },
    { name: 'q.layer.embedding', dtype: 'f16', shape: [L, N, EMB], data: encodeF16(emb) },
    { name: 'fm.lidar_s32', dtype: 'u8', shape: [FH, FW], data: fmU8 },
  ]);
}

// ---------- the mock backend ----------

export class MockBackend {
  constructor() {
    /** @type {Map<string, SeqSim>} */
    this.sims = new Map();
    /** @type {LRU<string, {idx: any, buffer: ArrayBuffer}>} */
    this.tensorCache = new LRU(6);
    /** @type {Map<string, any>} */
    this.summaryCache = new Map();
    /** @type {Record<string, any>} */
    this.sessions = loadSessions();
    this.latencyMs = 25;
  }

  /** @param {string} runId */
  runDef(runId) {
    const r = MOCK_RUNS.find((x) => x.run_id === runId);
    if (!r) throw new MockHttpError(404, `unknown run ${runId}`);
    return r;
  }

  /** @param {string} seqId */
  seqDef(seqId) {
    const s = MOCK_SEQS.find((x) => x.id === seqId);
    if (!s) throw new MockHttpError(404, `unknown sequence ${seqId}`);
    return s;
  }

  /** @param {string} runId @param {string} seqId */
  sim(runId, seqId) {
    const key = runId + '/' + seqId;
    let s = this.sims.get(key);
    if (!s) {
      s = new SeqSim(this.runDef(runId), this.seqDef(seqId));
      this.sims.set(key, s);
    }
    return s;
  }

  /** @param {SeqSim} sim @param {string} idx */
  frameIndex(sim, idx) {
    const t = Number(idx);
    if (!Number.isInteger(t) || t < 0 || t >= sim.frames.length) throw new MockHttpError(404, `frame ${idx} not found`);
    return t;
  }

  /** @param {string} runId */
  manifest(runId) {
    const r = this.runDef(runId);
    return {
      schema: 'gtdebug.artifact',
      schema_version: '1.0.0',
      run_id: r.run_id,
      created: r.created,
      source: {
        kind: 'synthetic', config_name: 'sparse_detection_temporal_ground_truth_loomy', checkpoint: null, checkpoint_sha256: null,
        reference_baseline_manifest_sha256: null, capture_level: 'detailed', capture_code_version: 'frontend-mock-1', notes: r.notes,
      },
      model: {
        num_learned_queries: NL, num_memory_tokens: NM, num_layers: L, embed_dim: EMB, classes: CLASSES.slice(), bev_range: BEV,
        cameras: CAMERAS.map((c) => ({ id: c.id, model: c.model, image_size: c.image_size.slice() })),
        feature_maps: FEATURE_MAPS.map((x) => ({ ...x })),
      },
      sequences: MOCK_SEQS.map((s) => ({ id: s.id, name: s.name, frames: Array.from({ length: s.frames }, (_, i) => ({ index: i, timestamp_ns: i * 100_000_000 })) })),
    };
  }

  /** @param {string} runId @param {string} seqId @param {number} t @param {number} scoreThr @param {number} distThr */
  frameJson(runId, seqId, t, scoreThr, distThr) {
    const sim = this.sim(runId, seqId);
    const f = sim.frames[t];
    const ex = sim.egoX(t);
    return {
      seq_id: seqId,
      index: t,
      timestamp_ns: t * 100_000_000,
      ego_pose: [[1, 0, 0, ex], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
      cameras: CAMERAS.map((c) => ({ id: c.id, image: null, image_size: c.image_size.slice(), intrinsics: { ...c.intrinsics }, R: c.R.map((row) => row.slice()), t: c.t.slice() })),
      gt: f.gt.map((g) => ({
        id: g.id, track_id: g.track_id, cls: g.cls, center: g.center.map(r3), size: g.size.map(r3), yaw: r3(g.yaw),
        velocity: g.velocity.map(r3), ignore: g.ignore, manual: g.manual,
      })),
      detections: detectionsOf(f).map((d) => ({ ...d, center: d.center.slice(), size: d.size.slice(), velocity: d.velocity.slice() })),
      memory_selected_slots: Array.from(f.selected),
      tensors: `tensors/${seqId}/${String(t).padStart(6, '0')}.bin`,
      dn: null,
      analysis: analyze(sim, t, scoreThr, distThr),
    };
  }

  /** @param {string} runId @param {string} seqId @param {number} t */
  tensors(runId, seqId, t) {
    const key = `${runId}/${seqId}/${t}`;
    let v = this.tensorCache.get(key);
    if (!v) {
      v = buildTensors(this.sim(runId, seqId), t);
      this.tensorCache.set(key, v);
    }
    return v;
  }

  /** @param {string} runId @param {number} scoreThr @param {number} distThr */
  summary(runId, scoreThr, distThr) {
    const key = `${runId}|${scoreThr}|${distThr}`;
    const hit = this.summaryCache.get(key);
    if (hit) return hit;
    const per = CLASSES.map((_, cls) => ({ cls, tp: 0, fp: 0, fn: 0 }));
    const bins = Array.from({ length: 10 }, (_, i) => ({ bin_lo: i / 10, bin_hi: (i + 1) / 10, count: 0, correct: 0 }));
    /** @type {Record<string, number>} */
    const hyp = {};
    /** @type {any[]} */
    const worst = [];
    let frames = 0;
    for (const sd of MOCK_SEQS) {
      const sim = this.sim(runId, sd.id);
      for (let t = 0; t < sim.frames.length; t++) {
        frames++;
        const a = analyze(sim, t, scoreThr, distThr);
        const dets = detectionsOf(sim.frames[t]);
        const gts = sim.frames[t].gt;
        let fp = 0, fn = 0;
        for (const da of a.det) {
          const d = dets[da.id];
          if (da.status === 'TP') per[d.cls].tp++;
          else if (da.status === 'FP') {
            per[d.cls].fp++;
            fp++;
            for (const h of da.hypotheses) hyp[h.code] = (hyp[h.code] || 0) + 1;
          }
          const b = bins[Math.min(9, Math.floor(d.score * 10))];
          b.count++;
          // calibration: correct when a same-class, non-ignored GT is within dist_thr (non-exclusive)
          if (gts.some((g) => !g.ignore && g.cls === d.cls && Math.hypot(g.center[0] - d.center[0], g.center[1] - d.center[1]) <= distThr)) b.correct++;
        }
        for (const ga of a.gt) {
          if (ga.status === 'FN') {
            per[gts[ga.id].cls].fn++;
            fn++;
          }
        }
        worst.push({ seq_id: sd.id, index: t, fp, fn });
      }
    }
    const per_class = per.map((p) => ({ ...p, precision: p.tp + p.fp ? p.tp / (p.tp + p.fp) : null, recall: p.tp + p.fn ? p.tp / (p.tp + p.fn) : null }));
    const tot = per.reduce((acc, p) => ({ tp: acc.tp + p.tp, fp: acc.fp + p.fp, fn: acc.fn + p.fn }), { tp: 0, fp: 0, fn: 0 });
    worst.sort((a, b) => b.fp + b.fn - (a.fp + a.fn));
    const out = {
      per_class,
      totals: { ...tot, precision: tot.tp + tot.fp ? tot.tp / (tot.tp + tot.fp) : null, recall: tot.tp + tot.fn ? tot.tp / (tot.tp + tot.fn) : null, frames, score_thr: scoreThr, dist_thr: distThr },
      calibration: bins.map((b) => ({ bin_lo: b.bin_lo, bin_hi: b.bin_hi, count: b.count, precision: b.count ? b.correct / b.count : null })),
      fp_hypotheses: hyp,
      worst_frames: worst.slice(0, 25),
    };
    this.summaryCache.set(key, out);
    return out;
  }

  /** @param {string} runId @param {string} seqId @param {number} t @param {number} slot */
  query(runId, seqId, t, slot) {
    if (!Number.isInteger(slot) || slot < 0 || slot >= N) throw new MockHttpError(404, `slot ${slot} out of range`);
    const sim = this.sim(runId, seqId);
    const { idx, buffer } = this.tensors(runId, seqId, t);
    const T = idx.tensors;
    const view = (/** @type {string} */ name) => {
      const e = T[name];
      if (e.dtype === 'f32') return new Float32Array(buffer, e.offset, e.nbytes / 4);
      if (e.dtype === 'i32') return new Int32Array(buffer, e.offset, e.nbytes / 4);
      return new Uint8Array(buffer, e.offset, e.nbytes);
    };
    const score = view('q.layer.score'), cls = view('q.layer.cls'), center = view('q.layer.center'), size = view('q.layer.size');
    const yaw = view('q.layer.yaw'), sp = view('q.layer.sample_point'), uv = view('q.layer.cam_uv'), valid = view('q.layer.cam_valid');
    const norm = view('q.layer.sensor_norm'), ai = view('q.layer.attn_topk_idx'), aw = view('q.layer.attn_topk_w');
    const f = sim.frames[t];
    const layers = [];
    for (let l = 0; l < L; l++) {
      const ln = l * N + slot;
      layers.push({
        score: r3(score[ln]), cls: cls[ln],
        center: Array.from(center.subarray(ln * 3, ln * 3 + 3), r3), size: Array.from(size.subarray(ln * 3, ln * 3 + 3), r3), yaw: r3(yaw[ln]),
        sample_point: Array.from(sp.subarray(ln * 3, ln * 3 + 3), r3),
        cam_uv: Array.from({ length: C }, (_, c) => [r3(uv[(ln * C + c) * 2]), r3(uv[(ln * C + c) * 2 + 1])]),
        cam_valid: Array.from(valid.subarray(ln * C, ln * C + C)),
        sensor_norm: Array.from(norm.subarray(ln * M, ln * M + M), r3),
        attn_topk: Array.from({ length: ATT_K }, (_, k) => [ai[ln * ATT_K + k], Math.round(aw[ln * ATT_K + k] * 1e4) / 1e4]),
      });
    }
    const detIdx = Array.from(f.selected).indexOf(slot);
    // Lineage via memory_selected_slots.
    const back = [];
    let s = slot;
    for (let tt = t; tt > 0 && s >= NL && back.length < 500; tt--) {
      s = sim.frames[tt - 1].selected[s - NL];
      back.push({ seq_id: seqId, index: tt - 1, slot: s });
    }
    const forward = [];
    s = slot;
    for (let tt = t; tt + 1 < sim.frames.length && forward.length < 500; tt++) {
      const j = Array.from(sim.frames[tt].selected).indexOf(s);
      if (j < 0) break;
      s = NL + j;
      forward.push({ seq_id: seqId, index: tt + 1, slot: s });
    }
    return {
      slot, slot_type: slot < NL ? 0 : 1, track_id: f.track[slot], ref_point: Array.from(f.ref.subarray(slot * 3, slot * 3 + 3), r3),
      layers, detection_id: detIdx >= 0 ? detIdx : null, lineage: { back, forward },
    };
  }

  /** @param {string} runId @param {string} seqId */
  tracksList(runId, seqId) {
    const sim = this.sim(runId, seqId);
    return Array.from(sim.tracks.values())
      .filter((tr) => tr.frames.length > 0)
      .map((tr) => {
        let best = -1, bc = 0;
        for (const [o, c] of tr.votes) if (c > bc) { bc = c; best = o; }
        return {
          track_id: tr.track_id, frames: tr.frames.slice(), slots: tr.slots.slice(), scores: tr.scores.slice(),
          birth: tr.frames[0], end: tr.frames[tr.frames.length - 1], end_reason: tr.end_reason,
          gt_track_id: best >= 0 ? 1000 + best : null, id_switch_frames: tr.id_switch_frames.slice(),
          num_matched: Array.from(tr.votes.values()).reduce((x, y) => x + y, 0),
          birth_slot_type: tr.slots[0] < NL ? 'learned' : 'memory', end_reason_source: 'mock',
        };
      });
  }

  /** @param {string} a @param {string} b @param {string} seqId @param {number} t @param {number} scoreThr @param {number} distThr */
  compare(a, b, seqId, t, scoreThr, distThr) {
    const fa = this.frameJson(a, seqId, t, scoreThr, distThr);
    const fb = this.frameJson(b, seqId, t, scoreThr, distThr);
    const sa = new Map(fa.analysis.det.map((x) => [x.id, x.status]));
    const sb = new Map(fb.analysis.det.map((x) => [x.id, x.status]));
    const da = fa.detections.filter((d) => d.score >= scoreThr);
    const db = fb.detections.filter((d) => d.score >= scoreThr);
    const usedB = new Set();
    const pairs = [];
    const onlyA = [];
    for (const d of da) {
      let best = null, bd = 1.0;
      for (const e of db) {
        if (usedB.has(e.id) || e.cls !== d.cls) continue;
        const dd = Math.hypot(e.center[0] - d.center[0], e.center[1] - d.center[1]);
        if (dd <= bd) { bd = dd; best = e; }
      }
      if (!best) { onlyA.push(d.id); continue; }
      usedB.add(best.id);
      const x = sa.get(d.id), y = sb.get(best.id);
      let change = 'same_fp';
      if (x === 'FP' && y === 'TP') change = 'improved';
      else if (x === 'TP' && y === 'FP') change = 'regressed';
      else if (bd > 0.5) change = 'moved';
      else if (x === 'TP') change = 'same_tp';
      pairs.push({ a: d.id, b: best.id, change, dist: r3(bd) });
    }
    const onlyB = db.filter((e) => !usedB.has(e.id)).map((e) => e.id);
    const gtChanges = [];
    for (let i = 0; i < fa.analysis.gt.length; i++) {
      const x = fa.analysis.gt[i].status, y = fb.analysis.gt[i]?.status;
      if (x !== y) gtChanges.push({ gt_id: fa.analysis.gt[i].id, a_status: x, b_status: y });
    }
    return { pairs, only_a: onlyA, only_b: onlyB, gt_changes: gtChanges };
  }

  /**
   * Route a request. Resolves to JSON-like data or an ArrayBuffer (blob).
   * @param {string} method
   * @param {string} path e.g. /api/runs/x/manifest
   * @param {URLSearchParams} params
   * @param {any} [body]
   * @param {AbortSignal} [signal]
   * @returns {Promise<any>}
   */
  async handle(method, path, params, body, signal) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(resolve, this.latencyMs);
      if (signal) {
        if (signal.aborted) { clearTimeout(timer); reject(new DOMException('Aborted', 'AbortError')); return; }
        signal.addEventListener('abort', () => { clearTimeout(timer); reject(new DOMException('Aborted', 'AbortError')); }, { once: true });
      }
    });
    const seg = path.replace(/^\/+|\/+$/g, '').split('/').map(decodeURIComponent);
    if (seg[0] !== 'api') throw new MockHttpError(404, `not an API path: ${path}`);
    const st = Number(params.get('score_thr') ?? 0.3);
    const dt = Number(params.get('dist_thr') ?? 2.0);
    const [, a, b, c, d, e, f, g] = seg;
    if (a === 'health') return { ok: true, version: 'mock-1', mock: true };
    if (a === 'runs' && !b) {
      return MOCK_RUNS.map((r) => ({ run_id: r.run_id, created: r.created, source_kind: 'synthetic', num_sequences: MOCK_SEQS.length, num_frames: MOCK_SEQS.reduce((x, s) => x + s.frames, 0) }));
    }
    if (a === 'runs' && b) {
      this.runDef(b);
      if (c === 'manifest') return this.manifest(b);
      if (c === 'summary') return this.summary(b, st, dt);
      if (c === 'frames' && d && e !== undefined) {
        const sim = this.sim(b, d);
        const t = this.frameIndex(sim, e);
        if (!f) return this.frameJson(b, d, t, st, dt);
        if (f === 'tensors') return this.tensors(b, d, t).idx;
        if (f === 'blob') return this.tensors(b, d, t).buffer.slice(0);
      }
      if (c === 'queries' && d && e !== undefined && f !== undefined) {
        const sim = this.sim(b, d);
        return this.query(b, d, this.frameIndex(sim, e), Number(f));
      }
      if (c === 'tracks' && d) return this.tracksList(b, d);
    }
    if (a === 'compare' && b && c && d === 'frames' && e && f !== undefined) {
      this.runDef(b);
      this.runDef(c);
      const sim = this.sim(b, e);
      return this.compare(b, c, e, this.frameIndex(sim, f), st, dt);
    }
    if (a === 'sessions') {
      if (!b) {
        if (method !== 'GET') throw new MockHttpError(405, 'method not allowed');
        return Object.values(this.sessions).map((s) => ({ id: s.id, title: s.title, updated: s.updated, runs: s.runs }));
      }
      if (method === 'GET') {
        const s = this.sessions[b];
        if (!s) throw new MockHttpError(404, `session ${b} not found`);
        return JSON.parse(JSON.stringify(s));
      }
      if (method === 'PUT') {
        this.sessions[b] = { ...body, id: b };
        saveSessions(this.sessions);
        return { ok: true, id: b };
      }
      if (method === 'DELETE') {
        delete this.sessions[b];
        saveSessions(this.sessions);
        return { ok: true };
      }
    }
    void g;
    throw new MockHttpError(404, `mock: no route for ${method} ${path}`);
  }
}

const SESSION_KEY = 'gtwb.mock.sessions.v1';
function loadSessions() {
  try {
    const raw = localStorage.getItem(SESSION_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}
/** @param {Record<string, any>} s */
function saveSessions(s) {
  try {
    localStorage.setItem(SESSION_KEY, JSON.stringify(s));
  } catch {
    /* storage unavailable: sessions stay in memory */
  }
}
