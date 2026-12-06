// @ts-check
/**
 * Ego vehicle model: a stylised premium coupe-SUV (large, Q8-like proportions) built from code only (no model files, no
 * logos). Pure geometry (`egoGeometry`) plus two Canvas 2D drawers: `drawEgoBev` (top view, used by BevCanvas) and
 * `drawEgoOrbit` (flat-shaded, depth-sorted faces projected by the orbit camera of the Sensor Player).
 *
 * Frame: ego origin = rear axle on the ground, x forward, y left, z up, metres (origin 'center' shifts x so the box
 * centre is the origin). Without model-file dependencies this module imports nothing; the app feeds it the user
 * settings through setEgoOptions().
 */

/** Default dimensions in metres (a ~5 m long, 2 m wide coupe-SUV). */
export const EGO_DEFAULTS = Object.freeze({
  length: 4.99, width: 2.0, height: 1.71, wheelbase: 3.0, rearOverhang: 1.02, wheelR: 0.385, track: 1.7, origin: 'rear_axle',
});

// Canonical model size the profiles below are drawn in; other sizes scale them.
const CL = 4.99, CW = 2.0, CH = 1.71, CWB = 3.0, CRO = 1.02;

/**
 * @typedef {Object} EgoDims
 * @property {number} length @property {number} width @property {number} height @property {number} wheelbase
 * @property {number} rearOverhang @property {number} wheelR @property {number} track
 * @property {'rear_axle' | 'center'} origin
 */
/**
 * @typedef {Object} EgoFace
 * @property {string} part body | glass | wheel | rim | grille | light | tail | mirror | cladding
 * @property {string} solid id of the convex solid it belongs to ('' for flat decals)
 * @property {number} layer paint order class (low first): -1 wheel well, 0 tyre, 1 rim, 2 body/glass, 3 decal, 4 decal on decal
 * @property {number} side -1 / 1 for mirrors (which flank), else 0
 * @property {number[][]} v vertices [x, y, z], outward winding (counter-clockwise seen from outside)
 * @property {Int32Array} idx indices into EgoGeometry.verts (3 floats each)
 * @property {number[]} n unit outward normal
 * @property {number} shade 0..1 Lambert term against a fixed light
 * @property {number} sq shade quantised to 0..15
 * @property {number} pi part index (PARTS)
 */
/**
 * @typedef {Object} EgoGeometry
 * @property {EgoDims} dims @property {'full' | 'simple'} lod
 * @property {number[][]} footprint plan-view outline, counter-clockwise [x, y]
 * @property {{glass: number[][][], roof: number[][], lights: number[][][], tail: number[][], intake: number[][], mirrors: number[][][], wheels: number[][][], creases: number[][][]}} top
 * @property {EgoFace[]} faces
 * @property {Float32Array} verts unique vertices, 3 floats each
 * @property {Float32Array} occ depth-occluder triangles (closed solids only, 9 floats per triangle)
 * @property {number} nVerts
 * @property {number} wheelR @property {number[]} wheelX
 * @property {{xmin: number, xmax: number, length: number, width: number, height: number, cx: number}} bounds
 */

const PARTS = ['body', 'glass', 'wheel', 'rim', 'grille', 'light', 'tail', 'mirror', 'cladding', 'well'];
const FULL_ONLY = new Set(['mirror']);

/**
 * Resolve user settings (ego_dims list: length, width, height, wheelbase + origin); invalid values fall back to the defaults.
 * @param {ArrayLike<number> | null | undefined} dims @param {string} [origin] @returns {EgoDims}
 */
export function resolveDims(dims, origin = 'rear_axle') {
  const d = /** @type {EgoDims} */ ({ ...EGO_DEFAULTS });
  const arr = dims ? Array.from(dims) : [];
  const ok = (/** @type {any} */ v, /** @type {number} */ lo, /** @type {number} */ hi) => typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi;
  if (ok(arr[0], 2, 12)) d.length = arr[0];
  if (ok(arr[1], 1, 4)) d.width = arr[1];
  if (ok(arr[2], 1, 4)) d.height = arr[2];
  d.rearOverhang = Math.min(CRO * d.length / CL, d.length * 0.3);
  if (ok(arr[3], 1, 10)) d.wheelbase = arr[3];
  else d.wheelbase = CWB * d.length / CL;
  fitWheelbase(d);
  d.origin = origin === 'center' ? 'center' : 'rear_axle';
  return d;
}

/** @param {Partial<EgoDims> | null | undefined} dims @returns {EgoDims} */
function normDims(dims) {
  const d = /** @type {EgoDims} */ ({ ...EGO_DEFAULTS, ...(dims || {}) });
  for (const k of /** @type {const} */ (['length', 'width', 'height', 'wheelbase', 'rearOverhang', 'wheelR', 'track'])) {
    if (!(d[k] > 0) || !Number.isFinite(d[k])) d[k] = EGO_DEFAULTS[k];
  }
  if (dims && dims.length !== undefined && dims.rearOverhang === undefined) d.rearOverhang = CRO * d.length / CL;
  fitWheelbase(d);
  d.origin = d.origin === 'center' ? 'center' : 'rear_axle';
  return d;
}

/** @type {Map<string, EgoGeometry>} */
const geoCache = new Map();

/**
 * Car geometry in the ego frame. Pure and memoised per (dims, lod).
 * @param {Partial<EgoDims>} [dims] @param {'full' | 'simple'} [lod]
 * @returns {EgoGeometry}
 */
export function egoGeometry(dims, lod = 'full') {
  const d = normDims(dims);
  const key = JSON.stringify(d) + lod;
  let g = geoCache.get(key);
  if (!g) {
    g = build(d, lod);
    if (geoCache.size > 16) geoCache.clear();
    geoCache.set(key, g);
  }
  return g;
}

const LIGHT_DIR = (() => { const l = Math.hypot(0.28, 0.2, 0.95); return [0.28 / l, 0.2 / l, 0.95 / l]; })();

/**
 * Clip a polygon [x, z] to the half-plane above (or below) z = zc (Sutherland-Hodgman).
 * @param {number[][]} poly @param {number} zc @param {boolean} above
 */
function clipZ(poly, zc, above) {
  const inside = (/** @type {number[]} */ p) => (above ? p[1] >= zc : p[1] <= zc);
  /** @type {number[][]} */
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    if (inside(a)) out.push(a);
    if (inside(a) !== inside(b)) {
      const t = (zc - a[1]) / (b[1] - a[1]);
      out.push([a[0] + t * (b[0] - a[0]), zc]);
    }
  }
  return out;
}

/**
 * Wheel radius in metres for these dims: scales with the height, and always leaves room for the arch inside the body.
 * @param {{height: number, wheelR: number, rearOverhang: number}} d
 */
function wheelRadiusOf(d) {
  return Math.max(0.1, Math.min(d.wheelR * (d.height / CH), d.rearOverhang - 0.15));
}

/**
 * Allowed wheelbase range for a car of these dims: both wheel arches (radius r + 0.05) fit inside the body.
 * @param {EgoDims} d @returns {[number, number]}
 */
function wheelbaseRange(d) {
  const ra = wheelRadiusOf(d) + 0.05;
  const lo = Math.max(2 * (ra + 0.1) + 0.3, 0.45 * d.length);
  const hi = d.length - d.rearOverhang - (ra + 0.15);
  return hi >= lo ? [lo, hi] : [hi, hi];
}

/** @param {EgoDims} d */
function fitWheelbase(d) {
  const [lo, hi] = wheelbaseRange(d);
  d.wheelbase = Math.max(lo, Math.min(hi, d.wheelbase));
}

/** @param {EgoDims} d @param {'full' | 'simple'} lod @returns {EgoGeometry} */
function build(d, lod) {
  const L = d.length, W = d.width, H = d.height, ro = d.rearOverhang, wb = d.wheelbase;
  const sy = W / CW, sz = H / CH;
  const cxs = [-CRO, 0, CWB, CL - CRO], txs = [-ro, 0, wb, L - ro];
  /** canonical x -> this size's x (piecewise linear through the axles) @param {number} x */
  const mx = (x) => {
    for (let i = 0; i < 3; i++) {
      if (x <= cxs[i + 1] || i === 2) return txs[i] + ((x - cxs[i]) / (cxs[i + 1] - cxs[i])) * (txs[i + 1] - txs[i]);
    }
    return x;
  };
  const shift = d.origin === 'center' ? -(L / 2 - ro) : 0;
  const xf = L - ro; // front bumper
  // half-width of the body in plan (canonical x -> half width), chamfered corners
  const HW = [[-CRO, 0.9], [-0.85, 1.0], [3.4, 1.0], [3.85, 0.96], [CL - CRO, 0.8]].map(([x, h]) => [mx(x), h * sy]);
  /** @param {number} x */
  const hwAt = (x) => {
    if (x <= HW[0][0]) return HW[0][1];
    for (let i = 0; i < HW.length - 1; i++) {
      if (x <= HW[i + 1][0]) return HW[i][1] + ((x - HW[i][0]) / (HW[i + 1][0] - HW[i][0])) * (HW[i + 1][1] - HW[i][1]);
    }
    return HW[HW.length - 1][1];
  };

  /** @type {EgoFace[]} */
  const faces = [];
  /** @type {number[]} */
  const vlist = [];
  /** @type {Map<string, number>} */
  const vmap = new Map();
  /** @param {number[]} p */
  const vid = (p) => {
    const k = `${p[0].toFixed(4)},${p[1].toFixed(4)},${p[2].toFixed(4)}`;
    let i = vmap.get(k);
    if (i === undefined) { i = vlist.length / 3; vmap.set(k, i); vlist.push(p[0], p[1], p[2]); }
    return i;
  };
  let bias = 0; // shade offset of the faces added next (metallic banding)
  /**
   * @param {string} part @param {string} solid @param {number} layer @param {number[][]} pts
   * @param {number[]} ref a point inside the solid, or an explicit outward normal when `isNormal`
   * @param {boolean} [isNormal]
   * @param {boolean} [occl] also emit the face into the depth occluder (closed solids only)
   */
  const add = (part, solid, layer, pts, ref, isNormal = false, occl = false) => {
    const { vs, n } = orient(pts, ref, isNormal);
    const fl = Math.max(0, n[0] * LIGHT_DIR[0] + n[1] * LIGHT_DIR[1] + n[2] * LIGHT_DIR[2]);
    const shade = Math.max(0, Math.min(1, 0.1 + 0.7 * fl + bias));
    const side = part === 'mirror' ? (solid.endsWith('-1') ? -1 : 1) : 0;
    faces.push({ part, solid, layer, side, v: vs, idx: Int32Array.from(vs.map(vid)), n, shade, sq: Math.min(15, Math.floor(shade * 16)), pi: PARTS.indexOf(part) });
    if (occl) emitOcc(vs);
  };
  /**
   * Shifted vertices of a face with outward winding (counter-clockwise seen from outside) and its unit normal.
   * @param {number[][]} pts @param {number[]} ref a point inside the solid, or an outward normal when isNormal @param {boolean} isNormal
   */
  const orient = (pts, ref, isNormal) => {
    let vs = pts.map((p) => [p[0] + shift, p[1], p[2]]);
    let nx = 0, ny = 0, nz = 0; // Newell normal
    for (let i = 0; i < vs.length; i++) {
      const a = vs[i], b = vs[(i + 1) % vs.length];
      nx += (a[1] - b[1]) * (a[2] + b[2]);
      ny += (a[2] - b[2]) * (a[0] + b[0]);
      nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    const fl = Math.hypot(nx, ny, nz) || 1;
    let n = [nx / fl, ny / fl, nz / fl];
    let out;
    if (isNormal) out = n[0] * ref[0] + n[1] * ref[1] + n[2] * ref[2];
    else {
      const m = vs.reduce((t, p) => [t[0] + p[0], t[1] + p[1], t[2] + p[2]], [0, 0, 0]).map((t) => t / vs.length);
      out = n[0] * (m[0] - (ref[0] + shift)) + n[1] * (m[1] - ref[1]) + n[2] * (m[2] - ref[2]);
    }
    if (out < 0) { vs = vs.reverse(); n = [-n[0], -n[1], -n[2]]; }
    return { vs, n };
  };

  // Occluder triangles (ego frame, outward winding, so the splat path can cull back faces): the closed solids only
  // (hull, cabin, wheels, mirrors). It is a simplified hull: the wheel arches and the sill are ignored (the arch-free
  // side profile is used), so it is slightly larger than the drawn car there; the wheels fill the openings anyway.
  /** @type {number[]} */
  const occ = [];
  /** @param {number[][]} vs shifted, outward-ordered, convex or star-shaped about its centroid */
  const emitOcc = (vs) => {
    const tri = (/** @type {number[]} */ a, /** @type {number[]} */ b, /** @type {number[]} */ c) => occ.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    if (vs.length === 3) { tri(vs[0], vs[1], vs[2]); return; }
    if (vs.length === 4) { tri(vs[0], vs[1], vs[2]); tri(vs[0], vs[2], vs[3]); return; }
    const c = [0, 1, 2].map((k) => vs.reduce((t, p) => t + p[k], 0) / vs.length);
    for (let i = 0; i < vs.length; i++) tri(c, vs[i], vs[(i + 1) % vs.length]);
  };
  /** An occluder-only face (not drawn) @param {number[][]} pts @param {number[]} ref */
  const occOnly = (pts, ref) => emitOcc(orient(pts, ref, false).vs);

  const r = wheelRadiusOf(d);
  const zb = 0.24 * sz; // sill (underbody) height
  const ra = r + 0.05; // wheel arch radius
  const flare = 0.05; // flare ring thickness

  // ---- lower body: side profile extruded to the plan half width ----
  const A = [[-0.97, 0.4], [-CRO, 0.6], [-CRO, 1.0], [-0.98, 1.24], [-0.86, 1.215], [2.2, 1.12], [2.45, 1.05], [3.55, 0.99], [3.88, 0.93], [CL - CRO, 0.86], [CL - CRO, 0.32]].map(([x, z]) => [mx(x), z * sz]);
  const NA = A.length;
  /** @type {number[][]} */
  const side = [[A[0][0], A[0][1]]];
  for (const xw of [0, wb]) {
    const dx = Math.sqrt(Math.max(0, ra * ra - (zb - r) * (zb - r)));
    const dl = -Math.atan2(zb - r, dx); // contact points sit dl below the wheel centre height
    side.push([xw - dx, zb]);
    const N = 7;
    for (let k = 1; k < N; k++) {
      const a = Math.PI + dl - ((Math.PI + 2 * dl) * k) / N; // over the top, rear to front
      side.push([xw + ra * Math.cos(a), r + ra * Math.sin(a)]);
    }
    side.push([xw + dx, zb]);
  }
  for (let i = NA - 1; i >= 1; i--) side.push(A[i]);
  const hullRef = [mx(1.5), 0, 0.62 * sz];
  // side panels: dark sill cladding (0.24 - 0.38 m) below lighter body
  const zc = Math.max(zb + 0.04, 0.38 * sz);
  // sill cladding as three simple pieces (rear, between the arches, front) so the wheel openings stay open
  const dxAt = (/** @type {number} */ zz) => Math.sqrt(Math.max(0, ra * ra - (zz - r) * (zz - r)));
  const dl0 = dxAt(zb), dh0 = dxAt(zc);
  const tr = Math.max(0, Math.min(1, (A[0][1] - zc) / Math.max(1e-9, A[0][1] - zb)));
  const sill = [
    [[A[0][0] + tr * (-dl0 - A[0][0]), zc], [-dh0, zc], [-dl0, zb]],
    [[dl0, zb], [wb - dl0, zb], [wb - dh0, zc], [dh0, zc]],
    [[wb + dl0, zb], [A[NA - 1][0], A[NA - 1][1]], [A[NA - 1][0], zc], [wb + dh0, zc]],
  ];
  for (const s2 of [1, -1]) {
    bias = 0;
    for (const piece of sill) add('cladding', 'hull', 2, piece.map(([x, z]) => [x, s2 * hwAt(x), z]), hullRef);
    bias = 0.1;
    add('body', 'hull', 2, clipZ(side, zc, true).map(([x, z]) => [x, s2 * hwAt(x), z]), hullRef);
    occOnly(A.map(([x, z]) => [x, s2 * hwAt(x), z]), hullRef);
  }
  bias = 0;
  // shoulder crease along the flanks, above the wheel arches
  for (const s2 of [1, -1]) {
    const xa = mx(-0.7), xb = mx(2.4), za = 1.0 * sz, zb3 = 1.03 * sz;
    add('rim', '', 3, [[xa, s2 * (hwAt(xa) + 0.004), za], [xb, s2 * (hwAt(xb) + 0.004), za], [xb, s2 * (hwAt(xb) + 0.004), zb3], [xa, s2 * (hwAt(xa) + 0.004), zb3]], [0, s2, 0], true);
  }
  // wheel wells (dark disc behind the tyre) and arch flares (dark rings around the openings)
  for (const xw of [0, wb]) {
    for (const s2 of [1, -1]) {
      /** @param {number} rad @param {number} from @param {number} to */
      const arc = (rad, from, to) => Array.from({ length: 9 }, (_, k) => {
        const a = from + ((to - from) * k) / 8;
        return [xw + rad * Math.cos(a), r + rad * Math.sin(a)];
      });
      const lim = (/** @type {number} */ rad) => -Math.atan2(zb - r, Math.sqrt(Math.max(0, rad * rad - (zb - r) * (zb - r))));
      const ro2 = ra + flare;
      const outer = arc(ro2, Math.PI + lim(ro2), -lim(ro2));
      const inner = arc(ra, Math.PI + lim(ra), -lim(ra)).reverse();
      const ring = outer.concat(inner).map(([x, z]) => [x, s2 * (hwAt(x) + 0.005), z]);
      add('cladding', '', 3, ring, [0, s2, 0], true);
      const disc = clipZ(Array.from({ length: 16 }, (_, k) => [xw + ra * Math.cos((2 * Math.PI * k) / 16), r + ra * Math.sin((2 * Math.PI * k) / 16)]), zb, true);
      add('well', '', -1, disc.map(([x, z]) => [x, s2 * (hwAt(x) - 0.01), z]), [0, s2, 0], true);
    }
  }
  for (let i = 0; i < NA - 1; i++) {
    const p = A[i], q = A[i + 1];
    const quad = [[p[0], -hwAt(p[0]), p[1]], [q[0], -hwAt(q[0]), q[1]], [q[0], hwAt(q[0]), q[1]], [p[0], hwAt(p[0]), p[1]]];
    add('body', 'hull', 2, quad, hullRef, false, true);
  }

  // ---- glasshouse (coupe roofline: long, raked rear; narrow roof, windscreen curving into it) ----
  const G = [[-0.86, 1.215], [-0.1, 1.6], [0.4, 1.69], [1.25, 1.71], [1.85, 1.5], [2.2, 1.12]].map(([x, z]) => [mx(x), z * sz]);
  const NG = G.length;
  const z0 = 1.12 * sz, z1 = 1.71 * sz;
  /** @param {number} z */
  const gh = (z) => (0.86 - ((z - z0) / (z1 - z0)) * 0.2) * sy;
  const cabRef = [mx(0.7), 0, 1.35 * sz];
  /** roofline height at x (along G, front part of the chain) @param {number} x */
  const topAt = (x) => {
    for (let i = 0; i < NG - 1; i++) {
      if (x <= G[i + 1][0] || i === NG - 2) return G[i][1] + ((x - G[i][0]) / (G[i + 1][0] - G[i][0])) * (G[i + 1][1] - G[i][1]);
    }
    return 0;
  };
  /** beltline (glasshouse base) height at x @param {number} x */
  const baseAt = (x) => G[0][1] + ((x - G[0][0]) / (G[NG - 1][0] - G[0][0])) * (G[NG - 1][1] - G[0][1]);
  /** side-window polygon between canonical x range, inset from the roofline and beltline @param {number} xa @param {number} xb */
  const windowXZ = (xa, xb) => {
    const lo = mx(xa), hi = mx(xb);
    const xs = [lo, ...G.filter((g) => g[0] > lo + 1e-6 && g[0] < hi - 1e-6).map((g) => g[0]), hi];
    const pts = xs.map((x) => [x, baseAt(x) + 0.05 * sz, topAt(x) - 0.04 * sz]).filter((q) => q[2] - q[1] >= 0.01);
    if (pts.length < 2) return [];
    return pts.map((q) => [q[0], q[2]]).concat(pts.slice().reverse().map((q) => [q[0], q[1]]));
  };
  const wins = [windowXZ(1.15, 2.1), windowXZ(-0.3, 1.05)].filter((w) => w.length >= 4);
  for (const s2 of [1, -1]) {
    const sp = G.map(([x, z]) => [x, s2 * gh(z), z]);
    add('body', 'cabin', 2, sp, cabRef, false, true);
    // side windows: front and rear door glass between body-coloured B- and D-pillars
    for (const w of wins) add('glass', '', 3, w.map(([x, z]) => [x, s2 * (gh(z) + 0.006), z]), [0, s2, 0], true);
  }
  for (let i = 0; i < NG - 1; i++) {
    const p = G[i], q = G[i + 1];
    const part = i === 0 || i >= 3 ? 'glass' : 'body';
    const quad = [[p[0], -gh(p[1]), p[1]], [q[0], -gh(q[1]), q[1]], [q[0], gh(q[1]), q[1]], [p[0], gh(p[1]), p[1]]];
    add(part, 'cabin', 2, quad, cabRef, false, true);
  }

  // ---- wheels ----
  const wx = [0, wb];
  const nSeg = lod === 'full' ? 12 : 8;
  const half = (d.track / 2) * sy, ww = 0.3 * sy;
  for (const xw of wx) {
    for (const s of [1, -1]) {
      const solid = `wheel${xw}_${s}`;
      const cy = s * half;
      const ctr = [xw, cy, r];
      /** @param {number} y @param {number} rad */
      const ring = (y, rad) => Array.from({ length: nSeg }, (_, k) => {
        const a = (2 * Math.PI * k) / nSeg;
        return [xw + rad * Math.cos(a), y, r + rad * Math.sin(a)];
      });
      const inR = ring(cy - (s * ww) / 2, r), outR = ring(cy + (s * ww) / 2, r);
      for (let k = 0; k < nSeg; k++) {
        const k2 = (k + 1) % nSeg;
        add('wheel', solid, 0, [inR[k], inR[k2], outR[k2], outR[k]], ctr, false, true);
      }
      add('wheel', solid, 0, outR, [0, s, 0], true, true);
      if (lod === 'full') add('rim', '', 1, ring(cy + (s * (ww / 2 + 0.004)), r * 0.75), [0, s, 0], true);
    }
  }

  // ---- front: octagonal grille (shape only), headlight slits on the nose; rear: light bar ----
  const fx = xf + 0.004;
  if (lod === 'full') {
    /** @param {number} k */
    const octa = (k) => {
      const yt = 0.48 * sy, yb = 0.56 * sy, zt = 0.82 * sz, zbt = 0.36 * sz, c = 0.1, cz = (zt + zbt) / 2;
      const raw = [[-yt + c, zt], [yt - c, zt], [yt, zt - c], [yb, zbt + c], [yb - c, zbt], [-(yb - c), zbt], [-yb, zbt + c], [-yt, zt - c]];
      return raw.map(([y, z]) => [fx, y * k, cz + (z - cz) * k]);
    };
    add('rim', '', 3, octa(1), [1, 0, 0], true);
    add('grille', '', 4, octa(0.82), [1, 0, 0], true);
  }
  // headlight slits: quads on the nose plane A8 -> A9 (z 0.86 - 0.93)
  {
    const p = A[8], q = A[9];
    const at = (/** @type {number} */ t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
    for (const s of [1, -1]) {
      const a = at(0.02), b = at(0.98);
      const yo = (/** @type {number[]} */ pt) => Math.min(0.93 * sy, hwAt(pt[0]) - 0.02);
      const pts = [[a[0], 0.58 * sy, a[1] + 0.004], [b[0], 0.58 * sy, b[1] + 0.004], [b[0], yo(b), b[1] + 0.004], [a[0], yo(a), a[1] + 0.004]];
      add('light', '', 3, pts.map(([x, y, z]) => [x, s * y, z]), [0.5, 0, 1], true);
    }
  }
  // tail light bar across the tail (z 0.98 - 1.05, y +-0.90)
  {
    const lo = A[2], hi = A[3]; // x = -1.02 up to z 1.0, then the tail slopes up to the spoiler lip
    const za = 0.98 * sz, zb2 = 1.05 * sz, ty = 0.9 * sy;
    const xa = lo[0] - 0.004;
    const xb = lo[0] + ((zb2 - lo[1]) / (hi[1] - lo[1])) * (hi[0] - lo[0]) - 0.004;
    add('tail', '', 3, [[xa, -ty, za], [xa, ty, za], [xb, ty, zb2], [xb, -ty, zb2]], [-1, 0, 0], true);
    // dark lower diffuser band (z 0.40 - 0.55 on the A0 -> A1 slope) and a thin tailgate crease (z 0.80)
    const b0 = A[0], b1 = A[1];
    const xr = (/** @type {number} */ z) => b0[0] + ((z - b0[1]) / (b1[1] - b0[1])) * (b1[0] - b0[0]) - 0.004;
    const dz0 = Math.max(b0[1], 0.4 * sz), dz1 = 0.55 * sz, dy = 0.88 * sy;
    add('cladding', '', 3, [[xr(dz0), -dy, dz0], [xr(dz0), dy, dz0], [xr(dz1), dy, dz1], [xr(dz1), -dy, dz1]], [-1, 0, 0], true);
    const cz = 0.8 * sz, xc = lo[0] - 0.004;
    add('grille', '', 3, [[xc, -0.86 * sy, cz - 0.006], [xc, 0.86 * sy, cz - 0.006], [xc, 0.86 * sy, cz + 0.006], [xc, -0.86 * sy, cz + 0.006]], [-1, 0, 0], true);
  }

  // ---- mirrors (excluded from the width) ----
  const tops = /** @type {EgoGeometry['top']} */ ({ glass: [], roof: [], lights: [], tail: [], intake: [], mirrors: [], wheels: [], creases: [] });
  if (lod === 'full') {
    // mounted at the base of the A-pillar; the outer face is tapered
    for (const s of [1, -1]) {
      const x0 = mx(1.95), x1 = mx(2.2), xo0 = mx(2.0), xo1 = mx(2.15), y0 = 0.9 * sy, y1 = 1.08 * sy, za = 1.12 * sz, zc2 = 1.26 * sz;
      const c = [(x0 + x1) / 2, s * (y0 + y1) / 2, (za + zc2) / 2];
      const I = (/** @type {number} */ x, /** @type {number} */ z) => [x, s * y0, z];
      const O = (/** @type {number} */ x, /** @type {number} */ z) => [x, s * y1, z];
      const quads = [[I(x0, za), I(x1, za), O(xo1, za), O(xo0, za)], [I(x0, zc2), I(x1, zc2), O(xo1, zc2), O(xo0, zc2)],
        [I(x0, za), O(xo0, za), O(xo0, zc2), I(x0, zc2)], [I(x1, za), O(xo1, za), O(xo1, zc2), I(x1, zc2)],
        [I(x0, za), I(x1, za), I(x1, zc2), I(x0, zc2)], [O(xo0, za), O(xo1, za), O(xo1, zc2), O(xo0, zc2)]];
      for (const q of quads) add('mirror', `mirror${s}`, 2, q, c, false, true);
      tops.mirrors.push([[x0 + shift, s * y0], [x1 + shift, s * y0], [xo1 + shift, s * y1], [xo0 + shift, s * y1]]);
    }
  }

  // ---- plan view ----
  const fp = [];
  for (const [x, h] of [[-CRO, 0.9], [-0.85, 1.0], [3.4, 1.0], [3.85, 0.96], [CL - CRO, 0.8]]) fp.push([mx(x) + shift, -h * sy]);
  for (const [x, h] of [[CL - CRO, 0.8], [3.85, 0.96], [3.4, 1.0], [-0.85, 1.0], [-CRO, 0.9]]) fp.push([mx(x) + shift, h * sy]);
  const topPoly = (/** @type {number[]} */ p, /** @type {number[]} */ q) => [[p[0] + shift, -gh(p[1])], [q[0] + shift, -gh(q[1])], [q[0] + shift, gh(q[1])], [p[0] + shift, gh(p[1])]];
  tops.glass.push(topPoly(G[NG - 1], G[NG - 2]), topPoly(G[NG - 2], G[3]), topPoly(G[0], G[1]));
  tops.roof = [[G[1][0] + shift, -gh(G[1][1])], [G[2][0] + shift, -gh(G[2][1])], [G[3][0] + shift, -gh(G[3][1])],
    [G[3][0] + shift, gh(G[3][1])], [G[2][0] + shift, gh(G[2][1])], [G[1][0] + shift, gh(G[1][1])]];
  for (const f of faces) {
    if (f.part === 'light') tops.lights.push(f.v.map((p) => [p[0], p[1]]));
  }
  tops.tail = [[-ro + shift, -0.88 * sy], [-ro + 0.07 + shift, -0.88 * sy], [-ro + 0.07 + shift, 0.88 * sy], [-ro + shift, 0.88 * sy]];
  tops.intake = [[xf - 0.14 + shift, -0.5 * sy], [xf + shift, -0.5 * sy], [xf + shift, 0.5 * sy], [xf - 0.14 + shift, 0.5 * sy]];
  for (const s of [1, -1]) {
    // hood creases (power-dome lines)
    tops.creases.push([[mx(2.6) + shift, s * 0.34 * sy], [mx(3.6) + shift, s * 0.4 * sy]]);
  }
  for (const xw of wx) {
    for (const s of [1, -1]) {
      // tyre tops at the body edge (symmetric, flush with the body width)
      tops.wheels.push([[xw - r + shift, s * (half + ww / 2 - 0.1 * sy)], [xw + r + shift, s * (half + ww / 2 - 0.1 * sy)], [xw + r + shift, s * (half + ww / 2)], [xw - r + shift, s * (half + ww / 2)]]);
    }
  }

  const keep = lod === 'full' ? faces : faces.filter((f) => !FULL_ONLY.has(f.part));
  return {
    dims: d, lod, footprint: fp, top: tops, faces: keep, verts: Float32Array.from(vlist), nVerts: vlist.length / 3,
    occ: Float32Array.from(occ),
    wheelR: r, wheelX: wx.map((x) => x + shift),
    bounds: { xmin: -ro + shift, xmax: xf + shift, length: L, width: W, height: H, cx: (xf - ro) / 2 + shift },
  };
}

/**
 * Detail level from the on-screen scale: car length in px < 12 marker, 12..40 simple, above full.
 * @param {number} pxPerMetre @returns {'marker' | 'simple' | 'full'}
 */
export function egoLod(pxPerMetre) {
  const len = 5 * pxPerMetre;
  if (!(len >= 12)) return 'marker';
  return len > 40 ? 'full' : 'simple';
}

// ---------------------------------------------------------------- options (fed from user settings)

/** @typedef {{style: 'car' | 'marker', dims: EgoDims, origin: 'rear_axle' | 'center'}} EgoOptions */
/** @type {EgoOptions} */
let options = { style: 'car', dims: resolveDims([], 'rear_axle'), origin: 'rear_axle' };
/** @type {Set<() => void>} */
const listeners = new Set();

/** @returns {EgoOptions} */
export function egoOptions() {
  return options;
}

/**
 * Apply the user settings (ego_style, ego_dims, ego_origin) and notify the views.
 * @param {{style?: string, dims?: ArrayLike<number> | null, origin?: string}} o
 */
export function setEgoOptions(o) {
  const origin = o.origin === 'center' ? 'center' : 'rear_axle';
  options = { style: o.style === 'marker' ? 'marker' : 'car', dims: resolveDims(o.dims, origin), origin };
  for (const fn of Array.from(listeners)) {
    try { fn(); } catch { /* a view must not break the others */ }
  }
}

/** @param {() => void} fn @returns {() => void} unsubscribe */
export function onEgoOptions(fn) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

// ---------------------------------------------------------------- colours

/** @typedef {{body: string, bodyHi: string, glass: string, trim: string, light: string, tail: string}} EgoColors */
/** @type {EgoColors} */
const FALLBACK_COLORS = { body: '#b09c78', bodyHi: '#e6dcc4', glass: '#141b26', trim: '#0b0e12', light: '#e9f4ff', tail: '#ff3b4a' };

/** @param {any} pal @returns {EgoColors} */
function colorsOf(pal) {
  return (pal && pal.ego) || FALLBACK_COLORS;
}

/** @param {string} c @returns {number[]} */
function rgb(c) {
  const s = String(c).trim();
  if (s.startsWith('#')) {
    let h = s.slice(1);
    if (h.length === 3) h = h.split('').map((x) => x + x).join('');
    const n = parseInt(h.slice(0, 6), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const m = /^rgba?\(([^)]+)\)$/.exec(s);
  if (m) { const p = m[1].split(',').map((x) => parseFloat(x)); return [p[0] || 0, p[1] || 0, p[2] || 0]; }
  return [200, 170, 100];
}

/** @param {number[]} a @param {number[]} b @param {number} t */
function mix(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** @param {number[]} c */
function css(c) {
  return `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`;
}

/** @param {string} c @param {number} a */
function rgba(c, a) {
  const v = rgb(c);
  return `rgba(${v[0]},${v[1]},${v[2]},${a})`;
}

/** @type {WeakMap<object, Map<number, string>>} */
const shadeCache = new WeakMap();

/**
 * Fill colour of a face part at a quantised shade (0..15), cached per palette object.
 * @param {any} pal @param {number} pi part index @param {number} sq
 */
function shadedColour(pal, pi, sq) {
  let m = shadeCache.get(pal);
  if (!m) { m = new Map(); shadeCache.set(pal, m); }
  const key = pi * 16 + sq;
  let c = m.get(key);
  if (c) return c;
  const e = colorsOf(pal);
  const t = sq / 15;
  const body = rgb(e.body), hi = rgb(e.bodyHi), glass = rgb(e.glass), trim = rgb(e.trim);
  switch (PARTS[pi]) {
    case 'body': case 'mirror': c = css(t < 0.5 ? mix(mix(body, trim, 0.78), body, t * 2) : mix(body, hi, (t - 0.5) * 2)); break;
    case 'glass': c = css(mix(mix(glass, trim, 0.3), mix(glass, [190, 215, 255], 0.35), t)); break;
    case 'wheel': c = css(mix(trim, hi, 0.1 + 0.12 * t)); break;
    case 'rim': c = css(mix(mix(body, trim, 0.35), hi, t)); break;
    case 'well': c = e.trim; break;
    case 'cladding': c = css(mix(mix(trim, body, 0.16), body, 0.22 * t)); break;
    case 'grille': c = css(mix(trim, body, 0.15 * t)); break;
    case 'light': c = e.light; break;
    case 'tail': c = e.tail; break;
    default: c = e.body;
  }
  m.set(key, c);
  return c;
}

// ---------------------------------------------------------------- BEV (top view) drawer

/** @type {WeakMap<object, {full?: EgoGeometry, simple?: EgoGeometry}>} */
const optGeo = new WeakMap();

/** @param {EgoOptions} o @param {'full' | 'simple'} lod */
function geoFor(o, lod) {
  let e = optGeo.get(o);
  if (!e) { e = {}; optGeo.set(o, e); }
  return e[lod] || (e[lod] = egoGeometry(o.dims, lod));
}

/** @param {CanvasRenderingContext2D} ctx @param {number[][]} poly @param {(x: number, y: number) => [number, number]} w2s */
function polyPath(ctx, poly, w2s) {
  ctx.beginPath();
  for (let i = 0; i < poly.length; i++) {
    const [sx, sy] = w2s(poly[i][0], poly[i][1]);
    if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
  }
  ctx.closePath();
}

/**
 * Draw the ego in a bird's-eye canvas whose world-to-screen map is w2s (x up the screen, y to the left).
 * @param {CanvasRenderingContext2D} ctx
 * @param {(x: number, y: number) => [number, number]} w2s
 * @param {number} scale pixels per metre
 * @param {any} pal colour palette (core/colors.js)
 * @param {EgoOptions} [opts]
 */
export function drawEgoBev(ctx, w2s, scale, pal, opts) {
  const o = opts || options;
  const e = colorsOf(pal);
  const lod = egoLod(scale);
  if (o.style === 'marker') {
    const [ex, ey] = w2s(0, 0);
    drawTriangle(ctx, ex, ey, Math.max(5, 2.2 * scale), pal.accent);
    return;
  }
  if (lod === 'marker') {
    const [ex, ey] = w2s(centreX(o.dims), 0);
    drawTriangle(ctx, ex, ey, 6, e.body, e.trim);
    return;
  }
  const g = geoFor(o, lod === 'full' ? 'full' : 'simple');
  ctx.save();
  ctx.lineJoin = 'round';
  // body: metallic gradient across the car
  const [lx, ly] = w2s(g.bounds.cx, g.bounds.width / 2);
  const [rx, ry] = w2s(g.bounds.cx, -g.bounds.width / 2);
  const grad = ctx.createLinearGradient(lx, ly, rx, ry);
  const body = rgb(e.body), hi = rgb(e.bodyHi), trim = rgb(e.trim);
  grad.addColorStop(0, css(mix(body, trim, 0.45)));
  grad.addColorStop(0.3, css(hi));
  grad.addColorStop(0.6, css(body));
  grad.addColorStop(1, css(mix(body, trim, 0.55)));
  polyPath(ctx, g.footprint, w2s);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.strokeStyle = rgba(e.trim, 0.9);
  ctx.lineWidth = lod === 'full' ? 1.2 : 1;
  ctx.stroke();
  if (lod === 'full') {
    ctx.fillStyle = rgba(e.trim, 0.85);
    for (const w of g.top.wheels) { polyPath(ctx, w, w2s); ctx.fill(); }
  }
  // glass and roof
  ctx.fillStyle = e.glass;
  for (const p of g.top.glass) { polyPath(ctx, p, w2s); ctx.fill(); }
  polyPath(ctx, g.top.roof, w2s);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.strokeStyle = rgba(e.trim, 0.55);
  ctx.lineWidth = 0.8;
  for (const p of g.top.glass) { polyPath(ctx, p, w2s); ctx.stroke(); }
  polyPath(ctx, g.top.roof, w2s);
  ctx.stroke();
  ctx.strokeStyle = rgba(e.trim, 0.4);
  ctx.lineWidth = 0.8;
  for (const c of g.top.creases) { polyPath(ctx, c, w2s); ctx.stroke(); }
  if (lod === 'full') {
    ctx.fillStyle = e.body;
    for (const m of g.top.mirrors) { polyPath(ctx, m, w2s); ctx.fill(); ctx.stroke(); }
    ctx.fillStyle = e.trim;
    polyPath(ctx, g.top.intake, w2s);
    ctx.fill();
  }
  // lights
  ctx.fillStyle = e.light;
  ctx.strokeStyle = rgba(e.trim, 0.7);
  ctx.lineWidth = 0.8;
  for (const p of g.top.lights) { polyPath(ctx, p, w2s); ctx.fill(); if (lod === 'full') ctx.stroke(); }
  ctx.fillStyle = e.tail;
  polyPath(ctx, g.top.tail, w2s);
  ctx.fill();
  if (lod === 'simple') {
    // heading tick past the nose
    const [a, b] = [w2s(g.bounds.xmax, 0), w2s(g.bounds.xmax + 0.9, 0)];
    ctx.strokeStyle = e.light;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
  ctx.restore();
}

/** Car centre along x in the ego frame. @param {EgoDims} d */
function centreX(d) {
  return d.origin === 'center' ? 0 : d.length / 2 - d.rearOverhang;
}

/**
 * True when a point (the orbit camera eye, ego frame) is inside the car's box grown by 0.2 m.
 * @param {ArrayLike<number>} eye @param {EgoGeometry} g
 */
export function eyeInsideEgo(eye, g) {
  const m = 0.2, b = g.bounds;
  return eye[0] >= b.xmin - m && eye[0] <= b.xmax + m && Math.abs(eye[1]) <= b.width / 2 + m && eye[2] >= -m && eye[2] <= b.height + m;
}

/**
 * Depth-occluder triangles of the car (closed solids only: body, cabin, wheels, mirrors; 9 floats per triangle, ego
 * frame). Cached per geometry; the orbit view writes them into the point depth buffer so points behind the car are hidden.
 * @param {EgoOptions} [opts] @param {'full' | 'simple'} [lod] @returns {Float32Array}
 */
export function egoOccluder(opts, lod = 'full') {
  return geoFor(opts || options, lod).occ;
}

/** @param {CanvasRenderingContext2D} ctx @param {number} x @param {number} y @param {number} s @param {string} fill @param {string} [stroke] */
function drawTriangle(ctx, x, y, s, fill, stroke) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.moveTo(x, y - s);
  ctx.lineTo(x - s * 0.6, y + s * 0.6);
  ctx.lineTo(x + s * 0.6, y + s * 0.6);
  ctx.closePath();
  ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
}

// ---------------------------------------------------------------- orbit (3D) drawer

let sxA = new Float32Array(256), syA = new Float32Array(256), sdA = new Float32Array(256), okA = new Uint8Array(256);
/** @type {number[]} */
const order = [];
let keyA = new Float64Array(512);

/**
 * Draw the ego in the orbit view: back faces culled, front faces painted far to near.
 * @param {CanvasRenderingContext2D} ctx
 * @param {{project: (x: number, y: number, z: number) => [number, number, number] | null, focal: number, eye?: number[]}} P orbitProjector
 * @param {any} pal @param {EgoOptions} [opts]
 * @returns {EgoGeometry | null} the geometry drawn (its `occ` feeds the point depth pre-pass), null at the marker level
 */
export function drawEgoOrbit(ctx, P, pal, opts) {
  const o = opts || options;
  const e = colorsOf(pal);
  const gFull = geoFor(o, 'full');
  const cc = P.project(gFull.bounds.cx, 0, 0.8);
  // a camera inside the hull (orbit limits plus panning allow it) would see the car's occluder from within: skip the car
  const inside = !!P.eye && eyeInsideEgo(P.eye, gFull);
  const lod = o.style === 'marker' || !cc || inside ? 'marker' : egoLod(P.focal / cc[2]);
  if (lod === 'marker') {
    const e0 = P.project(o.style === 'marker' ? 0 : centreX(o.dims), 0, 0);
    if (e0) {
      ctx.fillStyle = o.style === 'marker' ? pal.accent : e.body;
      ctx.beginPath();
      ctx.arc(e0[0], e0[1], 4, 0, Math.PI * 2);
      ctx.fill();
    }
    return null;
  }
  const g = lod === 'full' ? gFull : geoFor(o, 'simple');
  const n = g.nVerts;
  if (sxA.length < n) { sxA = new Float32Array(n); syA = new Float32Array(n); sdA = new Float32Array(n); okA = new Uint8Array(n); }
  const v = g.verts;
  for (let i = 0; i < n; i++) {
    const p = P.project(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
    if (p) { sxA[i] = p[0]; syA[i] = p[1]; sdA[i] = p[2]; okA[i] = 1; } else okA[i] = 0;
  }
  const faces = g.faces;
  if (keyA.length < faces.length) keyA = new Float64Array(faces.length * 2);
  order.length = 0;
  for (let f = 0; f < faces.length; f++) {
    const idx = faces[f].idx;
    let area = 0, depth = 0, ok = true;
    for (let k = 0; k < idx.length; k++) {
      const a = idx[k], b = idx[(k + 1) % idx.length];
      if (!okA[a]) { ok = false; break; }
      area += sxA[a] * syA[b] - sxA[b] * syA[a];
      depth += sdA[a];
    }
    if (!ok || area >= 0) continue; // outward faces wind clockwise on a y-down screen
    let layer = faces[f].layer;
    if (faces[f].part === 'mirror') {
      // a mirror on the camera's side paints over the body, on the far side under it
      const ey = P.eye ? P.eye[1] : 0;
      layer = ey * faces[f].side > 0 ? 3.5 : 1.5;
    }
    keyA[f] = layer * 1e5 - depth / idx.length;
    order.push(f);
  }
  order.sort((a, b) => keyA[a] - keyA[b]);
  // contact shadow
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.fillStyle = rgba(e.trim, 0.26);
  ctx.beginPath();
  let started = true;
  for (let i = 0; i < g.footprint.length; i++) {
    const p = P.project(g.footprint[i][0] * 1.0, g.footprint[i][1] * 1.06, 0);
    if (!p) { started = false; break; }
    if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
  }
  if (started) { ctx.closePath(); ctx.fill(); }
  ctx.strokeStyle = rgba(e.trim, 0.6);
  ctx.lineWidth = 0.8;
  for (let q = 0; q < order.length; q++) {
    const f = faces[order[q]];
    const idx = f.idx;
    ctx.beginPath();
    ctx.moveTo(sxA[idx[0]], syA[idx[0]]);
    for (let k = 1; k < idx.length; k++) ctx.lineTo(sxA[idx[k]], syA[idx[k]]);
    ctx.closePath();
    ctx.fillStyle = shadedColour(pal, f.pi, f.sq);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
  return g;
}
