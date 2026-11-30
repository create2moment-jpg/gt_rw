// @ts-check
/**
 * Geometry in the ego frame (x forward, y left, z up, metres; yaw about +z from +x)
 * and the cylindrical camera model from schemas/README.md.
 *
 * Camera model:
 *   pc = R^T (p - t)          (R row-major camera-to-vehicle, columns = camera axes in vehicle frame)
 *   camera frame: z forward, x right, y down
 *   u = u0 + fu * atan2(x, z)
 *   v = v0 + fv * y / sqrt(x^2 + z^2)
 *   valid iff z > 0.5 and 0 <= u < W and 0 <= v < H
 */

/** @typedef {[number, number]} Vec2 */
/** @typedef {[number, number, number]} Vec3 */
/** @typedef {{center: number[], size: number[], yaw: number}} Box */
/** @typedef {{fu: number, fv: number, u0: number, v0: number}} Intrinsics */
/**
 * @typedef {Object} Camera
 * @property {string} id
 * @property {number[]} image_size [W, H]
 * @property {Intrinsics} intrinsics
 * @property {number[][]} R 3x3 row-major camera-to-vehicle rotation
 * @property {number[]} t camera position in vehicle frame
 * @property {string | null} [image]
 */

export const Z_MIN = 0.5;

/** Wrap an angle to (-pi, pi]. @param {number} a */
export function wrapAngle(a) {
  let x = a % (2 * Math.PI);
  if (x <= -Math.PI) x += 2 * Math.PI;
  if (x > Math.PI) x -= 2 * Math.PI;
  return x;
}

/** @param {ArrayLike<number>} a @param {ArrayLike<number>} b */
export function dist2d(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/** @param {ArrayLike<number>} a @param {ArrayLike<number>} b */
export function dist3d(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/**
 * BEV corners of a rotated box, counter-clockwise, starting front-left.
 * @param {ArrayLike<number>} center
 * @param {ArrayLike<number>} size [l, w, h]
 * @param {number} yaw
 * @returns {Vec2[]}
 */
export function boxCornersBev(center, size, yaw) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const hl = size[0] / 2;
  const hw = size[1] / 2;
  /** @type {Vec2[]} */
  const local = [[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]];
  return local.map(([dx, dy]) => /** @type {Vec2} */ ([center[0] + dx * c - dy * s, center[1] + dx * s + dy * c]));
}

/**
 * 3D corners: 0-3 bottom (CCW from front-left), 4-7 top (same order).
 * @param {ArrayLike<number>} center
 * @param {ArrayLike<number>} size
 * @param {number} yaw
 * @returns {Vec3[]}
 */
export function boxCorners3d(center, size, yaw) {
  const bev = boxCornersBev(center, size, yaw);
  const z0 = center[2] - size[2] / 2;
  const z1 = center[2] + size[2] / 2;
  return [
    ...bev.map(([x, y]) => /** @type {Vec3} */ ([x, y, z0])),
    ...bev.map(([x, y]) => /** @type {Vec3} */ ([x, y, z1])),
  ];
}

/** Edges of the 3D box as corner index pairs (0-1 is the front edge). */
export const BOX_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

/** Signed polygon area (positive for CCW). @param {Vec2[]} poly */
export function polygonArea(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a / 2;
}

/**
 * Point in convex or simple polygon (ray casting).
 * @param {number} x @param {number} y @param {Vec2[]} poly
 */
export function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-30) + xi) inside = !inside;
  }
  return inside;
}

/**
 * Point inside a rotated BEV box (faster than polygon test).
 * @param {number} x @param {number} y @param {ArrayLike<number>} center @param {ArrayLike<number>} size @param {number} yaw
 */
export function pointInBox(x, y, center, size, yaw) {
  const dx = x - center[0];
  const dy = y - center[1];
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const lx = dx * c + dy * s;
  const ly = -dx * s + dy * c;
  return Math.abs(lx) <= size[0] / 2 && Math.abs(ly) <= size[1] / 2;
}

/**
 * Sutherland-Hodgman: clip `subject` by convex CCW polygon `clip`.
 * @param {Vec2[]} subject
 * @param {Vec2[]} clip
 * @returns {Vec2[]}
 */
export function clipPolygon(subject, clip) {
  /** @type {Vec2[]} */
  let output = subject.slice();
  for (let i = 0; i < clip.length && output.length; i++) {
    const a = clip[i];
    const b = clip[(i + 1) % clip.length];
    const input = output;
    output = [];
    const inside = (/** @type {Vec2} */ p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12;
    const intersect = (/** @type {Vec2} */ p, /** @type {Vec2} */ q) => {
      const x1 = p[0], y1 = p[1], x2 = q[0], y2 = q[1];
      const x3 = a[0], y3 = a[1], x4 = b[0], y4 = b[1];
      const den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
      if (Math.abs(den) < 1e-15) return p;
      const t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den;
      return /** @type {Vec2} */ ([x1 + t * (x2 - x1), y1 + t * (y2 - y1)]);
    };
    for (let j = 0; j < input.length; j++) {
      const cur = input[j];
      const prev = input[(j + input.length - 1) % input.length];
      const cin = inside(cur);
      const pin = inside(prev);
      if (cin) {
        if (!pin) output.push(intersect(prev, cur));
        output.push(cur);
      } else if (pin) {
        output.push(intersect(prev, cur));
      }
    }
  }
  return output;
}

/**
 * Rotated BEV IoU of two boxes.
 * @param {Box} a @param {Box} b
 */
export function iouBev(a, b) {
  if (dist2d(a.center, b.center) > (Math.hypot(a.size[0], a.size[1]) + Math.hypot(b.size[0], b.size[1])) / 2) return 0;
  const pa = boxCornersBev(a.center, a.size, a.yaw);
  const pb = boxCornersBev(b.center, b.size, b.yaw);
  const inter = clipPolygon(pa, pb);
  const ia = inter.length >= 3 ? Math.abs(polygonArea(inter)) : 0;
  const ua = a.size[0] * a.size[1] + b.size[0] * b.size[1] - ia;
  return ua > 0 ? ia / ua : 0;
}

/**
 * Vehicle point -> camera frame: pc = R^T (p - t).
 * @param {ArrayLike<number>} p
 * @param {number[][]} R
 * @param {ArrayLike<number>} t
 * @returns {Vec3}
 */
export function vehicleToCamera(p, R, t) {
  const dx = p[0] - t[0];
  const dy = p[1] - t[1];
  const dz = p[2] - t[2];
  return [
    R[0][0] * dx + R[1][0] * dy + R[2][0] * dz,
    R[0][1] * dx + R[1][1] * dy + R[2][1] * dz,
    R[0][2] * dx + R[1][2] * dy + R[2][2] * dz,
  ];
}

/**
 * Pixel of a camera-frame point (x right, y down, z forward): cylindrical, or the deformed cylinder of the real
 * Loomy TV cameras when `intr.cut_angle` > 0 (rad): cylindrical for |elevation| <= cut_angle, shifted spherical parts
 * above / below (reference xtorch/src/xtorch/camera_models/deformed_cylinder.py; backend geometry.deformed_uv).
 * @param {number} x @param {number} y @param {number} z
 * @param {{fu: number, fv: number, u0: number, v0: number, cut_angle?: number}} intr
 * @returns {[number, number]}
 */
export function cameraUV(x, y, z, intr) {
  const pin = /** @type {any} */ (intr);
  if (pin.model === 'pinhole') {      // virtual pinhole of the rectified camera view (core/rectify.js)
    const zz = z > 1e-9 ? z : 1e-9;
    return [pin.cx + pin.fx * x / zz, pin.cy + pin.fy * y / zz];
  }
  const { fu, fv, u0, v0 } = intr;
  const cut = intr.cut_angle || 0;
  const rho = Math.sqrt(x * x + z * z);
  const r = rho > 1e-6 ? rho : 1e-6;
  const alpha = Math.atan2(y, r);
  if (!(cut > 0) || Math.abs(alpha) <= cut) {
    return [u0 + fu * Math.atan2(x, z), v0 + fv * (rho > 1e-9 ? y / rho : 0)];
  }
  const ch = Math.tan(cut);
  const delta = Math.asin(Math.max(-1, Math.min(1, ch * Math.cos(alpha))));
  const upper = alpha < -cut;
  const beta = upper ? alpha + delta : alpha - delta;
  const shift = upper ? -ch : ch;
  const sx = -Math.cos(beta) * (-x / r), sy = Math.sin(beta), sz = Math.cos(beta) * (z / r);
  const rd = Math.max(Math.hypot(sx, sy), 1e-6);
  const f = Math.atan2(rd, sz) / rd;
  const u = u0 + sx * f * fu;
  const w = ((u - u0) / fu) * 0.6366197723675814;
  return [u, (v0 + shift * fv) + sy * f * (1 - 0.329594 * w * w) * fv];
}

/**
 * Cylindrical (or deformed-cylinder, see cameraUV) projection of a vehicle-frame point.
 * `valid` follows the model: z > 0.5 and inside the image. `front` is z > 0.5 only.
 * @param {ArrayLike<number>} p
 * @param {Camera} cam
 * @returns {{u: number, v: number, z: number, front: boolean, valid: boolean}}
 */
export function projectCylindrical(p, cam) {
  const [x, y, z] = vehicleToCamera(p, cam.R, cam.t);
  const [u, v] = cameraUV(x, y, z, cam.intrinsics);
  const front = z > Z_MIN;
  const W = cam.image_size[0];
  const H = cam.image_size[1];
  return { u, v, z, front, valid: front && u >= 0 && u < W && v >= 0 && v < H };
}

/**
 * Project a 3D polyline, sampling each segment (the cylindrical model bends straight lines).
 * Returns runs of image points; a run breaks wherever a sample is behind the camera (z <= 0.5).
 * @param {ArrayLike<number>[]} pts
 * @param {Camera} cam
 * @param {number} [samples] samples per segment
 * @returns {Vec2[][]}
 */
export function projectPolyline(pts, cam, samples = 6) {
  /** @type {Vec2[][]} */
  const runs = [];
  /** @type {Vec2[]} */
  let cur = [];
  const push = (/** @type {number[]} */ p) => {
    const r = projectCylindrical(p, cam);
    if (r.front) cur.push([r.u, r.v]);
    else if (cur.length) {
      if (cur.length > 1) runs.push(cur);
      cur = [];
    }
  };
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    for (let k = i === 0 ? 0 : 1; k <= samples; k++) {
      const t = k / samples;
      push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
    }
  }
  if (cur.length > 1) runs.push(cur);
  return runs;
}

/**
 * Project all 12 edges of a 3D box. Returns a flat list of image polylines.
 * @param {Box} box
 * @param {Camera} cam
 * @param {number} [samples]
 */
export function projectBoxEdges(box, cam, samples = 6) {
  const corners = boxCorners3d(box.center, box.size, box.yaw);
  /** @type {Vec2[][]} */
  const out = [];
  for (const [i, j] of BOX_EDGES) {
    for (const run of projectPolyline([corners[i], corners[j]], cam, samples)) out.push(run);
  }
  return out;
}

/**
 * Is any part of the box in front of the camera and inside the image (corner test)?
 * @param {Box} box @param {Camera} cam
 */
export function boxVisibleInCamera(box, cam) {
  const corners = boxCorners3d(box.center, box.size, box.yaw);
  let anyFront = false;
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const c of corners) {
    const r = projectCylindrical(c, cam);
    if (!r.front) continue;
    anyFront = true;
    minU = Math.min(minU, r.u); maxU = Math.max(maxU, r.u);
    minV = Math.min(minV, r.v); maxV = Math.max(maxV, r.v);
  }
  if (!anyFront) return false;
  return maxU >= 0 && minU < cam.image_size[0] && maxV >= 0 && minV < cam.image_size[1];
}

/**
 * Camera-to-vehicle rotation for a camera looking along heading `yaw` (about +z) and `pitch`
 * (positive = looking down). Columns: camera x (right), y (down), z (forward) in the vehicle frame.
 * @param {number} yaw
 * @param {number} [pitch]
 * @returns {number[][]}
 */
export function cameraRotationFromYaw(yaw, pitch = 0) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const fwd = [cy * cp, sy * cp, -sp];
  const right = [sy, -cy, 0];
  // down = fwd x right  (right-handed: x right, y down, z forward => y = z cross x)
  const down = [
    fwd[1] * right[2] - fwd[2] * right[1],
    fwd[2] * right[0] - fwd[0] * right[2],
    fwd[0] * right[1] - fwd[1] * right[0],
  ];
  return [
    [right[0], down[0], fwd[0]],
    [right[1], down[1], fwd[1]],
    [right[2], down[2], fwd[2]],
  ];
}

/** Planar distance from ego origin. @param {ArrayLike<number>} c */
export function egoDistance(c) {
  return Math.hypot(c[0], c[1]);
}
