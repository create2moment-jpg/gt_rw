// @ts-check
/** Geometry and the cylindrical camera projection. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const g = await import(base + 'js/core/geometry.js');

  const frontCam = {
    id: 'front', image_size: [640, 320], intrinsics: { fu: 200, fv: 200, u0: 320, v0: 160 },
    R: g.cameraRotationFromYaw(0, 0), t: [1.5, 0, 1.5],
  };

  describe('geometry: boxes', () => {
    it('BEV corners are CCW with area l*w', () => {
      const c = g.boxCornersBev([0, 0, 0], [4, 2, 1], 0.3);
      expect(g.polygonArea(c)).toBeCloseTo(8, 1e-9);
      const c0 = g.boxCornersBev([0, 0, 0], [4, 2, 1], 0);
      expect(c0[0]).toEqual([2, 1]); // front-left first
    });
    it('3D corners: bottom then top', () => {
      const c = g.boxCorners3d([0, 0, 1], [2, 2, 2], 0);
      expect(c[0][2]).toBe(0);
      expect(c[4][2]).toBe(2);
      expect(g.BOX_EDGES.length).toBe(12);
    });
    it('pointInBox respects yaw', () => {
      expect(g.pointInBox(1.9, 0, [0, 0, 0], [4, 1, 1], 0)).toBe(true);
      expect(g.pointInBox(1.9, 0, [0, 0, 0], [4, 1, 1], Math.PI / 2)).toBe(false);
      expect(g.pointInBox(0, 1.9, [0, 0, 0], [4, 1, 1], Math.PI / 2)).toBe(true);
      expect(g.pointInPolygon(0, 0, g.boxCornersBev([0, 0, 0], [2, 2, 1], 0.7))).toBe(true);
    });
    it('rotated BEV IoU', () => {
      const a = { center: [0, 0, 0], size: [2, 2, 1], yaw: 0 };
      expect(g.iouBev(a, a)).toBeCloseTo(1, 1e-9);
      expect(g.iouBev(a, { ...a, center: [5, 0, 0] })).toBe(0);
      expect(g.iouBev(a, { ...a, center: [1, 0, 0] })).toBeCloseTo(1 / 3, 1e-9);
      expect(g.iouBev(a, { ...a, yaw: Math.PI / 2 })).toBeCloseTo(1, 1e-9);
      const r = g.iouBev(a, { ...a, yaw: Math.PI / 4 });
      // square vs 45-degree square: intersection = octagon area 8(sqrt2-1)
      expect(r).toBeCloseTo((8 * (Math.SQRT2 - 1)) / (8 - 8 * (Math.SQRT2 - 1)), 1e-9);
    });
    it('wrapAngle into (-pi, pi]', () => {
      expect(g.wrapAngle(2.5 * Math.PI)).toBeCloseTo(0.5 * Math.PI, 1e-12);
      expect(g.wrapAngle(-Math.PI)).toBeCloseTo(Math.PI, 1e-12);
      expect(g.wrapAngle(0.5)).toBe(0.5);
    });
  });

  describe('geometry: cylindrical camera', () => {
    it('rotation is orthonormal with columns right, down, forward', () => {
      const R = g.cameraRotationFromYaw(0.7, 0.1);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          let dot = 0;
          for (let k = 0; k < 3; k++) dot += R[k][i] * R[k][j];
          expect(dot).toBeCloseTo(i === j ? 1 : 0, 1e-12);
        }
      }
      const R0 = g.cameraRotationFromYaw(0);
      expect([R0[0][2], R0[1][2], R0[2][2]]).toEqual([1, 0, -0]); // forward = +x
    });
    it('pc = R^T (p - t)', () => {
      const pc = g.vehicleToCamera([11.5, 0, 1.5], frontCam.R, frontCam.t);
      expect(pc[0]).toBeCloseTo(0, 1e-12);
      expect(pc[1]).toBeCloseTo(0, 1e-12);
      expect(pc[2]).toBeCloseTo(10, 1e-12);
    });
    it('projects a point straight ahead to (u0, v0)', () => {
      const r = g.projectCylindrical([11.5, 0, 1.5], frontCam);
      expect(r.u).toBeCloseTo(320, 1e-9);
      expect(r.v).toBeCloseTo(160, 1e-9);
      expect(r.valid).toBe(true);
    });
    it('left of the camera is left in the image; below is lower', () => {
      const r = g.projectCylindrical([11.5, 2, 0.5], frontCam);
      expect(r.u).toBeLessThan(320);
      expect(r.v).toBeGreaterThan(160);
      // u = u0 + fu * atan2(x, z) with x = -2, z = 10
      expect(r.u).toBeCloseTo(320 + 200 * Math.atan2(-2, 10), 1e-9);
      expect(r.v).toBeCloseTo(160 + 200 * (1 / Math.hypot(2, 10)), 1e-9);
    });
    it('validity: z > 0.5 and inside the image', () => {
      expect(g.projectCylindrical([1.8, 0, 1.5], frontCam).valid).toBe(false); // z = 0.3
      expect(g.projectCylindrical([-10, 0, 1.5], frontCam).valid).toBe(false); // behind
      expect(g.projectCylindrical([11.5, 0, -40], frontCam).valid).toBe(false); // v below the image
    });
    it('deformed cylinder (real Loomy TV cameras): same pixels as the backend geometry.deformed_uv', () => {
      const intr = { fu: 458.3662, fv: 458.3662, u0: 768.0, v0: 606.0584, cut_angle: 20 * Math.PI / 180 };
      const tv = { R: [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], t: [3.84, -0.1, 0.64], image_size: [1536, 1536], intrinsics: intr };
      // lower spherical part (values from tests/backend/test_real_data_fixes.py)
      const r = g.projectCylindrical([4.84, -0.1, -1.36], tv);
      expect(r.u).toBeCloseTo(768.0, 1e-6);
      expect(r.v).toBeCloseTo(1205.4267682477864, 1e-6);
      expect(r.valid).toBe(true);
      // inside the +-cut band it is the plain cylinder
      const [u, v] = g.cameraUV(0.3, 0.1, 2.0, intr);
      expect(u).toBeCloseTo(768 + 458.3662 * Math.atan2(0.3, 2.0), 1e-9);
      expect(v).toBeCloseTo(606.0584 + 458.3662 * 0.1 / Math.hypot(0.3, 2.0), 1e-9);
      // without cut_angle: unchanged cylindrical behaviour
      const [u2, v2] = g.cameraUV(0.0, 2.0, 1.0, { fu: 458.3662, fv: 458.3662, u0: 768.0, v0: 606.0584 });
      expect(u2).toBeCloseTo(768, 1e-9);
      expect(v2).toBeCloseTo(606.0584 + 458.3662 * 2.0, 1e-9);
    });
    it('box edge projection: polylines in front, none behind', () => {
      const front = g.projectBoxEdges({ center: [20, 0, 1], size: [4, 2, 1.5], yaw: 0 }, frontCam, 4);
      expect(front.length).toBe(12);
      expect(front[0].length).toBe(5);
      const behind = g.projectBoxEdges({ center: [-20, 0, 1], size: [4, 2, 1.5], yaw: 0 }, frontCam, 4);
      expect(behind.length).toBe(0);
      expect(g.boxVisibleInCamera({ center: [20, 0, 1], size: [4, 2, 1.5], yaw: 0 }, frontCam)).toBe(true);
    });
  });
}
