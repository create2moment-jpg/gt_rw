// @ts-check
/**
 * Rectified camera view (W25 camera.view = rectified): a virtual pinhole camera with the same pose (R, t) as a real
 * cylinder / deformed-cylinder camera (core/geometry.js cameraUV), so straight 3D lines are straight in the image.
 * Every virtual pixel is a ray d = ((u - cx) / fx, (v - cy) / fy, 1) in the camera frame; its colour is the native
 * image at cameraUV(d) (the native models depend only on the ray direction). Points and boxes are projected with the
 * virtual intrinsics ({model: 'pinhole', fx, fy, cx, cy}) through the same code paths (geometry.cameraUV, glPoints).
 *
 * Virtual camera: horizontal FOV = min(setting, native FOV), symmetric about the optical axis; square pixels; the
 * vertical extent follows the native image at the centre column (tan elevation = (v - v0) / fv), capped at ±80 deg.
 */
import { cameraUV } from './geometry.js';

const MAX_HALF = (85 * Math.PI) / 180;
const MAX_TAN_V = Math.tan((80 * Math.PI) / 180);

/** Native horizontal half-angles (rad) left / right of the optical axis. @param {any} cam */
export function nativeHalfAngles(cam) {
  const [W] = cam.image_size;
  const I = cam.intrinsics;
  return { left: I.u0 / I.fu, right: (W - I.u0) / I.fu };
}

/**
 * The virtual pinhole camera of a native camera.
 * @param {any} cam frame camera {id, R, t, intrinsics {fu, fv, u0, v0, cut_angle?}, image_size}
 * @param {{fovDeg?: number, width?: number}} [o]
 */
export function virtualPinhole(cam, o = {}) {
  const I = cam.intrinsics;
  const [, H] = cam.image_size;
  const nat = nativeHalfAngles(cam);
  const want = (((o.fovDeg ?? 100) * Math.PI) / 180) / 2;
  const half = Math.max(0.05, Math.min(want, Math.max(nat.left, nat.right), MAX_HALF));
  const width = Math.max(16, Math.round(o.width ?? 960));
  const fx = (width / 2) / Math.tan(half);
  const fy = fx;
  const tTop = Math.min(I.v0 / I.fv, MAX_TAN_V), tBot = Math.min((H - I.v0) / I.fv, MAX_TAN_V);
  const cx = width / 2, cy = fy * tTop;
  const height = Math.max(16, Math.round(fy * (tTop + tBot)));
  return {
    id: cam.id, image: cam.image, R: cam.R, t: cam.t, native: cam, image_size: [width, height],
    intrinsics: { model: 'pinhole', fx, fy, cx, cy, fu: fx, fv: fy, u0: cx, v0: cy },
    hfovDeg: (2 * half * 180) / Math.PI,
  };
}

/** Native pixel seen by virtual pixel (u, v). @param {number} u @param {number} v @param {any} virt */
export function sourceUV(u, v, virt) {
  const P = virt.intrinsics;
  return cameraUV((u - P.cx) / P.fx, (v - P.cy) / P.fy, 1, virt.native.intrinsics);
}

/**
 * Lookup map (CPU fallback and tests): for each output pixel the native pixel, NaN outside the native image.
 * @param {any} virt @param {number} outW @param {number} outH
 * @returns {Float32Array} interleaved [su, sv] in native pixels
 */
export function buildMap(virt, outW, outH) {
  const map = new Float32Array(outW * outH * 2);
  const [W, H] = virt.native.image_size;
  const sx = virt.image_size[0] / outW, sy = virt.image_size[1] / outH;
  for (let j = 0; j < outH; j++) {
    for (let i = 0; i < outW; i++) {
      const [su, sv] = sourceUV((i + 0.5) * sx, (j + 0.5) * sy, virt);
      const k = 2 * (j * outW + i);
      const ok = su >= 0 && su < W && sv >= 0 && sv < H;
      map[k] = ok ? su : NaN;
      map[k + 1] = ok ? sv : NaN;
    }
  }
  return map;
}

/**
 * Collinearity residual of image points (max distance to the fitted line, px): ~0 for a straight image line.
 * @param {Array<[number, number]>} pts
 */
export function lineResidual(pts) {
  const n = pts.length;
  const mx = pts.reduce((a, p) => a + p[0], 0) / n, my = pts.reduce((a, p) => a + p[1], 0) / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (const [x, y] of pts) { sxx += (x - mx) ** 2; sxy += (x - mx) * (y - my); syy += (y - my) ** 2; }
  const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const nx = -Math.sin(theta), ny = Math.cos(theta);
  return Math.max(...pts.map(([x, y]) => Math.abs((x - mx) * nx + (y - my) * ny)));
}
