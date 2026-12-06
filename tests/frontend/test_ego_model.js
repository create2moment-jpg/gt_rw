// @ts-check
/** Ego vehicle model: dimensions, reference point, orientation, winding, levels of detail, drawers, settings. */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const E = await import(base + 'js/components/egoModel.js');
  const G = await import(base + 'js/core/geometry.js');
  const { FRONTEND_SETTINGS, frontendDefaults } = await import(base + 'js/core/settingsSchema.js');

  /** @param {any} g @param {string[]} parts */
  const extents = (g, parts) => {
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const f of g.faces) {
      if (!parts.includes(f.part)) continue;
      for (const p of f.v) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    }
    return { lo, hi };
  };

  /** Recording 2D context: counts the calls the drawers make. */
  const fakeCtx = () => {
    /** @type {Record<string, number>} */
    const n = {};
    const grad = { addColorStop() {} };
    const rec = new Proxy({}, {
      get(_t, k) {
        const key = String(k);
        if (key === 'createLinearGradient') return () => grad;
        return (/** @type {any[]} */ ...a) => { n[key] = (n[key] || 0) + 1; return a; };
      },
      set() { return true; },
    });
    return { ctx: /** @type {any} */ (rec), n };
  };
  const pal = { accent: '#4ea1ff', ego: { body: '#c9a86a', bodyHi: '#ecd6a8', glass: '#1a2230', trim: '#0b0e12', light: '#e9f4ff', tail: '#ff3b4a' } };

  describe('ego: dimensions', () => {
    it('extents of body, glass and wheels equal length x width x height', () => {
      const g = E.egoGeometry();
      const { lo, hi } = extents(g, ['body', 'glass', 'wheel']);
      expect(hi[0] - lo[0]).toBeCloseTo(4.99, 1e-6);
      expect(hi[1] - lo[1]).toBeCloseTo(2.0, 1e-6);
      expect(hi[2] - lo[2]).toBeCloseTo(1.71, 1e-6);
      expect(g.bounds.length).toBeCloseTo(4.99, 1e-9);
      expect(g.bounds.width).toBeCloseTo(2.0, 1e-9);
      expect(g.bounds.height).toBeCloseTo(1.71, 1e-9);
    });
    it('custom dimensions scale the model', () => {
      const d = E.resolveDims([4.5, 1.9, 1.5, 2.8]);
      const g = E.egoGeometry(d);
      const { lo, hi } = extents(g, ['body', 'glass', 'wheel']);
      expect(hi[0] - lo[0]).toBeCloseTo(4.5, 1e-6);
      expect(hi[1] - lo[1]).toBeCloseTo(1.9, 1e-6);
      expect(hi[2] - lo[2]).toBeCloseTo(1.5, 1e-6);
      expect(g.wheelX[1] - g.wheelX[0]).toBeCloseTo(2.8, 1e-9);
    });
    it('invalid dimensions fall back to the defaults', () => {
      const d = E.resolveDims([-1, NaN, 99, 0]);
      expect(d.length).toBe(4.99);
      expect(d.width).toBe(2.0);
      expect(d.height).toBe(1.71);
      expect(d.wheelbase).toBe(3.0);
    });
  });

  describe('ego: reference point and heading', () => {
    it('rear axle is the origin: wheel centres at x = 0 and the wheelbase, tyres touch z = 0', () => {
      const g = E.egoGeometry();
      expect(g.wheelX[0]).toBeCloseTo(0, 1e-9);
      expect(g.wheelX[1]).toBeCloseTo(3.0, 1e-9);
      const w = extents(g, ['wheel']);
      expect(w.lo[2]).toBeCloseTo(0, 1e-9);
      expect(w.hi[2]).toBeCloseTo(2 * g.wheelR, 1e-9);
      const b = extents(g, ['body', 'glass']);
      expect(b.lo[0]).toBeCloseTo(-1.02, 1e-9);
      expect(b.hi[0]).toBeCloseTo(3.97, 1e-9);
    });
    it('origin center puts the footprint centroid on x = 0', () => {
      const g = E.egoGeometry({ ...E.EGO_DEFAULTS, origin: 'center' });
      const xs = g.footprint.map((/** @type {number[]} */ p) => p[0]);
      expect(Math.abs((Math.min(...xs) + Math.max(...xs)) / 2) < 0.05).toBe(true);
      expect(g.bounds.xmin).toBeCloseTo(-4.99 / 2, 1e-9);
    });
    it('the front is +x: front decals have the largest x, the tail bar the smallest', () => {
      const g = E.egoGeometry();
      const maxX = (/** @type {string} */ part) => Math.max(...g.faces.filter((/** @type {any} */ f) => f.part === part).flatMap((/** @type {any} */ f) => f.v.map((/** @type {number[]} */ p) => p[0])));
      const tailX = Math.min(...g.faces.filter((/** @type {any} */ f) => f.part === 'tail').flatMap((/** @type {any} */ f) => f.v.map((/** @type {number[]} */ p) => p[0])));
      expect(maxX('grille') > 3.9).toBe(true);
      expect(maxX('light') > 3.6).toBe(true);
      expect(tailX < -1.0).toBe(true);
      const cx = g.footprint.reduce((s, p) => s + p[0], 0) / g.footprint.length;
      expect(cx > 0).toBe(true);
      // left half has y > 0: headlights exist on both sides
      const ys = g.faces.filter((/** @type {any} */ f) => f.part === 'light').map((/** @type {any} */ f) => f.v[0][1]);
      expect(ys.some((/** @type {number} */ y) => y > 0) && ys.some((/** @type {number} */ y) => y < 0)).toBe(true);
    });
  });

  describe('ego: shape', () => {
    it('footprint is counter-clockwise and nearly fills the length x width box', () => {
      const g = E.egoGeometry();
      const a = G.polygonArea(g.footprint);
      expect(a > 0).toBe(true);
      expect(a >= 0.93 * 4.99 * 2.0 && a <= 4.99 * 2.0).toBe(true);
    });
    it('the roof is higher at x = 1.2 than at x = -0.5 (sloping coupe roofline)', () => {
      const g = E.egoGeometry();
      // height of the glasshouse side outline (upper envelope) at x
      const side = g.faces.find((/** @type {any} */ f) => f.solid === 'cabin' && f.part === 'body' && f.v.length === 6);
      /** @param {number} x */
      const zAt = (x) => {
        let z = 0;
        for (let i = 0; i < 6; i++) {
          const p = side.v[i], q = side.v[(i + 1) % 6];
          if (Math.abs(q[0] - p[0]) < 1e-9 || x < Math.min(p[0], q[0]) || x > Math.max(p[0], q[0])) continue;
          z = Math.max(z, p[2] + ((x - p[0]) / (q[0] - p[0])) * (q[2] - p[2]));
        }
        return z;
      };
      expect(zAt(1.2) > zAt(-0.5) + 0.25).toBe(true);
    });
    it('every closed solid has outward-pointing normals', () => {
      for (const lod of /** @type {const} */ (['full', 'simple'])) {
        const g = E.egoGeometry(undefined, lod);
        /** @type {Map<string, any[]>} */
        const bySolid = new Map();
        for (const f of g.faces) if (f.solid) bySolid.set(f.solid, [...(bySolid.get(f.solid) || []), f]);
        expect(bySolid.size >= 6).toBe(true);
        for (const [solid, fs] of bySolid) {
          const pts = fs.flatMap((/** @type {any} */ f) => f.v);
          const c = [0, 1, 2].map((k) => pts.reduce((s, p) => s + p[k], 0) / pts.length);
          for (const f of fs) {
            const m = [0, 1, 2].map((k) => f.v.reduce((/** @type {number} */ s, /** @type {number[]} */ p) => s + p[k], 0) / f.v.length);
            const dot = f.n[0] * (m[0] - c[0]) + f.n[1] * (m[1] - c[1]) + f.n[2] * (m[2] - c[2]);
            if (!(dot > 0) && !(solid === 'cabin' || solid === 'hull')) throw new Error(`${lod} ${solid}: inward normal`);
            // hull and cabin are open at the bottom: only require the normal to point away from the box centre horizontally or up
            if (solid === 'cabin' || solid === 'hull') expect(f.n[2] > -0.01 || Math.abs(f.n[1]) > 0.5 || Math.abs(f.n[0]) > 0.5).toBe(true);
          }
        }
      }
    });
    it('faces carry vertex indices into the shared vertex array', () => {
      const g = E.egoGeometry();
      expect(g.faces.length > 60 && g.faces.length < 400).toBe(true);
      for (const f of g.faces) {
        for (let k = 0; k < f.idx.length; k++) expect(g.verts[3 * f.idx[k]]).toBeCloseTo(f.v[k][0], 1e-5);
      }
    });
  });

  describe('ego: coupe-SUV proportions', () => {
    /** Height of the lower-body top surface at x (beltline, along the body's upper side edge). */
    const beltAt = (/** @type {any} */ g, /** @type {number} */ x) => {
      let z = 0;
      for (const f of g.faces) {
        if (f.solid !== 'hull' || f.n[2] < 0.9) continue;
        const v = f.v.filter((/** @type {number[]} */ p) => p[1] > 0);
        if (v.length !== 2) continue;
        const [a, b] = v;
        if (x < Math.min(a[0], b[0]) || x > Math.max(a[0], b[0]) || Math.abs(b[0] - a[0]) < 1e-9) continue;
        z = Math.max(z, a[2] + ((x - a[0]) / (b[0] - a[0])) * (b[2] - a[2]));
      }
      return z;
    };
    it('the beltline at x = -0.8 is at least 1.18 x the height scale (high shoulders)', () => {
      expect(beltAt(E.egoGeometry(), -0.8) >= 1.18).toBe(true);
      const small = E.egoGeometry(E.resolveDims([4.5, 1.9, 1.5, 2.8]));
      const x = small.wheelX[0] - 0.8 * (4.5 / 4.99);
      expect(beltAt(small, x) >= 1.18 * (1.5 / 1.71) - 1e-9).toBe(true);
    });
    it('the cowl (windscreen base) is at most wheelbase - 0.7 m ahead of the rear axle', () => {
      for (const dims of [undefined, E.resolveDims([4.5, 1.9, 1.5, 2.8]), E.resolveDims([5.4, 2.0, 1.8, 3.2])]) {
        const g = E.egoGeometry(dims);
        const cowl = Math.max(...g.faces.filter((/** @type {any} */ f) => f.solid === 'cabin').flatMap((/** @type {any} */ f) => f.v.map((/** @type {number[]} */ p) => p[0])));
        expect(cowl <= g.wheelX[1] - 0.7 + 1e-9).toBe(true);
      }
    });
    it('cladding is only the sill band, shoulder crease sits above the arches', () => {
      const g = E.egoGeometry();
      const hullClad = g.faces.filter((/** @type {any} */ f) => f.part === 'cladding' && f.solid === 'hull');
      expect(hullClad.length).toBe(6);
      for (const f of hullClad) expect(Math.max(...f.v.map((/** @type {number[]} */ p) => p[2])) <= 0.38 + 1e-9).toBe(true);
      const crease = g.faces.filter((/** @type {any} */ f) => f.part === 'rim' && f.v.length === 4 && f.v.every((/** @type {number[]} */ p) => Math.abs(p[2] - 1.0) < 0.04));
      expect(crease.length).toBe(2);
    });
  });

  describe('ego: details', () => {
    it('side glass is a front and a rear door window with a B-pillar between and a wide D-pillar behind', () => {
      const g = E.egoGeometry();
      const wins = g.faces.filter((/** @type {any} */ f) => f.part === 'glass' && f.solid === '' && f.n[1] > 0.9);
      expect(wins.length).toBe(2);
      const xr = (/** @type {any} */ f) => [Math.min(...f.v.map((/** @type {number[]} */ p) => p[0])), Math.max(...f.v.map((/** @type {number[]} */ p) => p[0]))];
      const [a, b] = wins.map(xr).sort((p, q) => p[0] - q[0]);
      expect(b[0] - a[1] > 0.05 && b[0] - a[1] < 0.3).toBe(true); // B-pillar about 0.1 m
      expect(a[0] > -0.92 + 0.3).toBe(true); // D-pillar: the rear window starts well in front of the glasshouse base
    });
    it('the windscreen curves into the roof (a glasshouse point at x = 1.85, z = 1.5), the deck has a spoiler lip', () => {
      const g = E.egoGeometry();
      const cab = g.faces.filter((/** @type {any} */ f) => f.solid === 'cabin').flatMap((/** @type {any} */ f) => f.v);
      expect(cab.some((/** @type {number[]} */ p) => Math.abs(p[0] - 1.85) < 1e-6 && Math.abs(p[2] - 1.5) < 1e-6)).toBe(true);
      const hull = g.faces.filter((/** @type {any} */ f) => f.solid === 'hull').flatMap((/** @type {any} */ f) => f.v);
      expect(hull.some((/** @type {number[]} */ p) => Math.abs(p[0] + 0.98) < 1e-6 && Math.abs(p[2] - 1.24) < 1e-6)).toBe(true);
    });
    it('tail has a lower diffuser band and a thin crease; mirrors sit at the A-pillar base with a tapered outer face', () => {
      const g = E.egoGeometry();
      const band = g.faces.filter((/** @type {any} */ f) => f.part === 'cladding' && f.solid === '' && f.v.every((/** @type {number[]} */ p) => p[0] < -0.95));
      expect(band.length).toBe(1);
      expect(Math.min(...band[0].v.map((/** @type {number[]} */ p) => p[2])) >= 0.4 - 1e-9 && Math.max(...band[0].v.map((/** @type {number[]} */ p) => p[2])) <= 0.55 + 1e-9).toBe(true);
      const mir = g.faces.filter((/** @type {any} */ f) => f.part === 'mirror' && f.solid === 'mirror1').flatMap((/** @type {any} */ f) => f.v);
      expect(Math.min(...mir.map((/** @type {number[]} */ p) => p[0]))).toBeCloseTo(1.95, 1e-9);
      expect(Math.max(...mir.map((/** @type {number[]} */ p) => p[0]))).toBeCloseTo(2.2, 1e-9);
      expect(Math.max(...mir.map((/** @type {number[]} */ p) => p[1]))).toBeCloseTo(1.08, 1e-9);
      const outer = mir.filter((/** @type {number[]} */ p) => Math.abs(p[1] - 1.08) < 1e-9).map((/** @type {number[]} */ p) => p[0]);
      expect(Math.min(...outer)).toBeCloseTo(2.0, 1e-9);
      expect(Math.max(...outer)).toBeCloseTo(2.15, 1e-9);
      expect(Math.min(...mir.map((/** @type {number[]} */ p) => p[2]))).toBeCloseTo(1.12, 1e-9);
      expect(Math.max(...mir.map((/** @type {number[]} */ p) => p[2]))).toBeCloseTo(1.26, 1e-9);
    });
  });

  describe('ego: camera inside the car', () => {
    const P = (/** @type {number[]} */ eye) => ({ focal: 600, eye, project: (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => /** @type {[number, number, number]} */ ([300 - y * 40, 300 - z * 40, 20 + x * 0.1]) });
    const o = { style: 'car', dims: E.resolveDims([]), origin: 'rear_axle' };
    it('eyeInsideEgo uses the car box grown by 0.2 m', () => {
      const g = E.egoGeometry();
      expect(E.eyeInsideEgo([1.5, 0.3, 1.0], g)).toBe(true);
      expect(E.eyeInsideEgo([g.bounds.xmax + 0.19, 0, 1], g)).toBe(true);
      expect(E.eyeInsideEgo([g.bounds.xmax + 0.25, 0, 1], g)).toBe(false);
      expect(E.eyeInsideEgo([1.5, 1.25, 1], g)).toBe(false);
      expect(E.eyeInsideEgo([1.5, 0, 1.71 + 0.25], g)).toBe(false);
      expect(E.eyeInsideEgo([20, 20, 5], g)).toBe(false);
    });
    it('drawEgoOrbit skips the car (no occluder) when the eye is inside, draws it when outside', () => {
      const inside = fakeCtx();
      expect(E.drawEgoOrbit(inside.ctx, P([1.5, 0.2, 1.0]), pal, o)).toBe(null);
      const outside = fakeCtx();
      expect(E.drawEgoOrbit(outside.ctx, P([12, 6, 4]), pal, o) === E.egoGeometry()).toBe(true);
    });
  });

  describe('ego: GL occluder program and splat culling', () => {
    it('the GL occluder program is built lazily and a link failure only disables the pre-pass', async () => {
      const { GLPoints, orbitGLView } = await import(base + 'js/components/ext/glPoints.js');
      GLPoints.reset();
      const gl = GLPoints.get();
      if (!gl) { expect(true).toBe(true); return; } // no WebGL2 here: nothing to check
      expect(gl.occProg).toBe(null);
      const cv = document.createElement('canvas');
      cv.width = 64; cv.height = 64;
      const c2 = /** @type {CanvasRenderingContext2D} */ (cv.getContext('2d'));
      const view = orbitGLView({ yaw: 0.5, pitch: 0.3, dist: 10, target: [0, 0, 0] }, 64, 1);
      const layer = { xs: Float32Array.of(0), ys: Float32Array.of(0), zs: Float32Array.of(0), colors: Uint32Array.of(0xffffffff), visible: Uint8Array.of(1), sizes: null, size: 2 };
      expect(gl.render(c2, 64, 64, [layer], view, null)).toBe(true);
      expect(gl.occProg).toBe(null); // no occluder, no compile
      expect(gl.render(c2, 64, 64, [layer], view, E.egoOccluder())).toBe(true);
      expect(gl.occProg !== null || gl.occFailed).toBe(true);
      gl.occProg = null; gl.occFailed = true; // as after a failed link
      expect(gl.render(c2, 64, 64, [layer], view, E.egoOccluder())).toBe(true); // points still render
      GLPoints.reset();
    });
    it('the splat occluder skips back-facing triangles', async () => {
      const { OrbitView } = await import(base + 'js/components/ext/OrbitView.js');
      const host = document.createElement('div');
      const ov = new OrbitView(host, {});
      const Pp = { project: (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => /** @type {[number, number, number]} */ ([x, y, z]) };
      ov.splat.begin(20, 20);
      ov._occlude(Pp, Float32Array.of(0, 0, 5, 0, 10, 5, 10, 0, 5), 1); // area < 0: outward / front
      expect(Number.isFinite(ov.splat.depth[2 * 20 + 2])).toBe(true);
      ov.splat.begin(20, 20);
      ov._occlude(Pp, Float32Array.of(0, 0, 5, 10, 0, 5, 0, 10, 5), 1); // reversed: back face
      expect(ov.splat.depth[2 * 20 + 2]).toBe(Infinity);
      ov.destroy();
    });
  });

  describe('ego: dimension edge cases', () => {
    it('extreme inputs resolve to a buildable car with the wheelbase in range', () => {
      const cases = [[2, 1, 4, 0.1], [12, 4, 1, 10], [4.99, 2, 1.71, 1], [2, 4, 4, 9], [3, 1, 1, 5], [null, 'x', undefined, NaN], [], [7, 2.2, 2, 0.01]];
      for (const c of cases) {
        const d = E.resolveDims(/** @type {any} */ (c));
        const g = E.egoGeometry(d);
        expect(Number.isFinite(d.wheelbase) && d.wheelbase > 0).toBe(true);
        expect(d.wheelbase < d.length - d.rearOverhang).toBe(true);
        expect(G.polygonArea(g.footprint) > 0).toBe(true);
        for (const f of g.faces) for (const p of f.v) expect(p.every((/** @type {number} */ x) => Number.isFinite(x))).toBe(true);
        // wheels (both arches) stay inside the body length
        const w = extents(g, ['wheel']);
        const b = extents(g, ['body', 'glass']);
        expect(w.lo[0] >= b.lo[0] - 1e-9 && w.hi[0] <= b.hi[0] + 1e-9).toBe(true);
      }
    });
    it('a too small / too large wheelbase is clamped, a sensible one is kept', () => {
      expect(E.resolveDims([4.99, 2, 1.71, 1]).wheelbase > 2.2).toBe(true);
      expect(E.resolveDims([4.99, 2, 1.71, 9]).wheelbase < 3.4).toBe(true);
      expect(E.resolveDims([4.99, 2, 1.71, 2.9]).wheelbase).toBe(2.9);
    });
  });

  describe('ego: depth occluder', () => {
    it('triangles of the closed solids, cached, inside the car bounds', () => {
      const o = E.egoOccluder();
      expect(o instanceof Float32Array).toBe(true);
      expect(o.length % 9).toBe(0);
      expect(o.length > 9 * 40).toBe(true);
      expect(E.egoOccluder()).toBe(o);
      const g = E.egoGeometry();
      for (let i = 0; i < o.length; i += 3) {
        expect(o[i] >= g.bounds.xmin - 1e-6 && o[i] <= g.bounds.xmax + 1e-6).toBe(true);
        expect(Math.abs(o[i + 1]) <= 1.1 + 1e-6).toBe(true);
        expect(o[i + 2] >= -1e-6 && o[i + 2] <= 1.71 + 1e-6).toBe(true);
      }
      expect(E.egoOccluder(undefined, 'simple').length < o.length).toBe(true);
    });
    it('the Canvas 2D splat path hides points behind an occluder triangle but keeps points on its skin', async () => {
      const { PointSplatter } = await import(base + 'js/components/ext/pointSplat.js');
      const sp = new PointSplatter();
      sp.begin(20, 20);
      // a triangle covering the whole buffer at view depth 5
      sp.occlude(Float32Array.from([-10, -10, 5, 50, -10, 5, -10, 50, 5]), 1, 0.04);
      const col = Uint32Array.of(0xff0000ff, 0xff0000ff, 0xff0000ff);
      sp.draw(Float32Array.of(3, 8, 14), Float32Array.of(5, 5, 5), col, null, 1, Uint8Array.of(1, 1, 1), Float32Array.of(9, 5.02, 3));
      expect(sp.px[5 * 20 + 3]).toBe(0); // behind (9 m): hidden
      expect(sp.px[5 * 20 + 8]).toBe(0xff0000ff); // on the skin (5.02 m, inside the 4 cm bias): visible
      expect(sp.px[5 * 20 + 14]).toBe(0xff0000ff); // in front: visible
    });
    it('the splat occluder interpolates depth perspective-correctly', async () => {
      const { PointSplatter } = await import(base + 'js/components/ext/pointSplat.js');
      const sp = new PointSplatter();
      sp.begin(40, 10);
      // depth 2 at the left edge, 20 at the right edge: at the screen midpoint the depth is 2 / (0.5/2 + 0.5/20 ... ) = 1 / (0.5/2 + 0.5/20) = 3.636
      sp.occlude(Float32Array.from([0, -20, 2, 40, -20, 20, 0, 40, 2]), 1, 0);
      const mid = sp.depth[5 * 40 + 20];
      expect(Math.abs(mid - 1 / (0.5 / 2 + 0.5 / 20)) < 0.3).toBe(true);
    });
  });

  describe('ego: levels of detail and cache', () => {
    it('egoLod by pixels per metre', () => {
      expect(E.egoLod(1)).toBe('marker');
      expect(E.egoLod(5)).toBe('simple');
      expect(E.egoLod(20)).toBe('full');
    });
    it('geometry is memoised per dimensions and level', () => {
      expect(E.egoGeometry()).toBe(E.egoGeometry());
      expect(E.egoGeometry(undefined, 'simple')).toBe(E.egoGeometry(undefined, 'simple'));
      expect(E.egoGeometry(undefined, 'simple') === E.egoGeometry(undefined, 'full')).toBe(false);
      expect(E.egoGeometry().faces.length > E.egoGeometry(undefined, 'simple').faces.length).toBe(true);
    });
  });

  describe('ego: drawers', () => {
    const w2s = (/** @type {number} */ x, /** @type {number} */ y) => /** @type {[number, number]} */ ([200 - y * 10, 200 - x * 10]);
    it('BEV marker style draws exactly one triangle', () => {
      const { ctx, n } = fakeCtx();
      E.drawEgoBev(ctx, w2s, 10, pal, { style: 'marker', dims: E.resolveDims([]), origin: 'rear_axle' });
      expect(n.closePath).toBe(1);
      expect(n.fill).toBe(1);
    });
    it('BEV car style draws more at full detail than at simple, and a small chevron when tiny', () => {
      const a = fakeCtx(), b = fakeCtx(), c = fakeCtx();
      const o = { style: 'car', dims: E.resolveDims([]), origin: 'rear_axle' };
      E.drawEgoBev(a.ctx, w2s, 20, pal, o);
      E.drawEgoBev(b.ctx, w2s, 5, pal, o);
      E.drawEgoBev(c.ctx, w2s, 1, pal, o);
      expect(a.n.fill > b.n.fill).toBe(true);
      expect(c.n.closePath).toBe(1);
    });
    it('orbit marker style draws one dot; car style paints faces', () => {
      const P = { focal: 600, project: (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => /** @type {[number, number, number]} */ ([300 - y * 40, 300 - z * 40, 20 + x * 0.1]) };
      const m = fakeCtx();
      expect(E.drawEgoOrbit(m.ctx, P, pal, { style: 'marker', dims: E.resolveDims([]), origin: 'rear_axle' })).toBe(null);
      expect(m.n.arc).toBe(1);
      const c = fakeCtx();
      const ret = E.drawEgoOrbit(c.ctx, P, pal, { style: 'car', dims: E.resolveDims([]), origin: 'rear_axle' });
      expect(ret === E.egoGeometry()).toBe(true);
      expect(c.n.fill > 5).toBe(true);
    });
    it('options notify subscribers and can be unsubscribed', () => {
      let n = 0;
      const off = E.onEgoOptions(() => { n++; });
      E.setEgoOptions({ style: 'marker', dims: [], origin: 'center' });
      expect(n).toBe(1);
      expect(E.egoOptions().style).toBe('marker');
      expect(E.egoOptions().dims.origin).toBe('center');
      off();
      E.setEgoOptions({ style: 'car', dims: [], origin: 'rear_axle' });
      expect(n).toBe(1);
      expect(E.egoOptions().style).toBe('car');
    });
  });

  describe('ego: settings', () => {
    it('the three ego keys are declared with valid defaults', () => {
      const by = Object.fromEntries(FRONTEND_SETTINGS.map((/** @type {any} */ s) => [s.key, s]));
      expect(by['appearance.ego_style'].choices.includes(by['appearance.ego_style'].default)).toBe(true);
      expect(by['appearance.ego_origin'].choices.includes(by['appearance.ego_origin'].default)).toBe(true);
      expect(by['appearance.ego_dims'].type).toBe('list');
      expect(frontendDefaults()['appearance.ego_style']).toBe('car');
      expect(frontendDefaults()['appearance.ego_dims']).toEqual([]);
    });
  });
}
