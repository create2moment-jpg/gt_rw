"""numpy kernels vs the stdlib generator at tiny size: identical images / PNG bytes, the same lidar ray hits, the same
camera projections, the same GT extraction."""
from __future__ import annotations

import math
import random
import unittest

from synth_helpers import HAVE_NUMPY  # pyrefly: ignore[missing-import]

if HAVE_NUMPY:
    import numpy as np
    import synth_np

import make_synthetic_run as msr
from gtdebug_backend.geometry import make_projector


def legacy_cams():
    cams = msr.build_cameras()
    for c in cams:
        c["_proj"] = make_projector(c)
    return cams


def legacy_frame(seed: int = 7, t: int = 5):
    """GT of a legacy scene frame in the ego frame + the legacy static structures."""
    scene = msr.make_scene(seed, 0, 20)
    pose = scene["poses"][t]
    gts = []
    for o in scene["objects"]:
        st = o.states.get(t)
        if st is None:
            continue
        x, y = msr.world_to_ego(pose, st[0], st[1])
        size = o.size
        if not msr.in_range(x, y) or size is None:
            continue
        gts.append({"id": len(gts), "track_id": o.id, "cls": o.cls, "center": [x, y, size[2] / 2], "size": list(size),
                    "yaw": msr.wrap_angle(st[4] - pose[2]), "ignore": False})
    statics = msr.world_obbs_ego(msr.make_world(seed, 0), pose)
    return pose, gts, statics


@unittest.skipUnless(HAVE_NUMPY, "numpy not available")
class EquivalenceTests(unittest.TestCase):
    def test_png_and_rendering_bytes(self):
        cams = legacy_cams()
        _, gts, _ = legacy_frame()
        for ci, c in enumerate(cams):
            rows, hv = msr.background_rows(c["_proj"], msr.CAMERAS[ci])
            rects = msr.object_rects(c, gts)
            ref = msr.render_png(rows, rects)
            base, hv2 = synth_np.background(c, msr.CAMERAS[ci], c["_proj"])
            self.assertEqual(hv, hv2)
            draw = []
            for u0, v0, u1, v1, cls, rng_ in rects:
                shade = msr.clamp(1.0 - rng_ / 220.0, 0.45, 1.0)
                draw.append((u0, v0, u1, v1, tuple(int(x * shade) for x in msr.CLS_COLOR[cls]),
                             tuple(int(x * shade * 0.5) for x in msr.CLS_COLOR[cls])))
            img = synth_np.draw_rects(base, draw)
            self.assertEqual(synth_np.encode_png(img, 6, "none"), ref, c["id"])

    def test_projection(self):
        rng = random.Random(3)
        cams = legacy_cams()
        deformed = dict(cams[0], intrinsics=dict(cams[0]["intrinsics"], cut_angle=math.radians(20.0)))
        pts = np.array([[rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(-3, 12)] for _ in range(400)])
        for cam in [*cams, deformed]:
            proj = make_projector(cam)
            u, v, _z = synth_np.project(cam, pts)
            for i, p in enumerate(pts):
                uu, vv, _ = proj(*p)
                self.assertAlmostEqual(u[i], uu, places=6)
                self.assertAlmostEqual(v[i], vv, places=6)

    def test_lidar_raycast_matches_stdlib(self):
        pose, gts, statics = legacy_frame()
        ref = msr.lidar_points(random.Random(1), pose, gts, statics, noise=False)
        rows = [dict(ob, kind="solid") for ob in statics]
        rows += [{"cx": g["center"][0], "cy": g["center"][1], "l": g["size"][0], "w": g["size"][1], "yaw": g["yaw"],
                  "z0": 0.0, "z1": g["size"][2], "tag": 1, "refl": 30.0} for g in gts]
        obbs = synth_np.obb_arrays(rows)
        tans = np.tan(np.radians(synth_np.ring_elevations("legacy30")))
        ncol = round(360.0 / msr.LIDAR_AZ_STEP_DEG)
        dist, hid = synth_np.raycast(obbs, msr.LIDAR_MOUNT, tans, ncol, msr.LIDAR_MAX_RANGE)
        sx, sy, sz = msr.LIDAR_MOUNT
        ci, ri = np.nonzero(np.isfinite(dist))
        az = -math.pi + (ci + 0.5) * (2 * math.pi / ncol)
        t = dist[ci, ri]
        mine = np.stack([sx + t * np.cos(az), sy + t * np.sin(az), np.where(hid[ci, ri] == synth_np.GROUND, 0.0,
                                                                            sz + t * tans[ri])], axis=1)
        theirs = np.array([p[:3] for p in ref])
        self.assertGreater(len(theirs), 10000)
        # same scan order (column-major); allow a handful of tie / boundary rays
        self.assertLess(abs(len(mine) - len(theirs)), 0.002 * len(theirs) + 2)
        n = min(len(mine), len(theirs))
        same = np.all(np.abs(mine[:n] - theirs[:n]) < 1e-6, axis=1)
        if same.mean() < 0.995:     # an off-by-one somewhere shifts the order: compare as sets instead
            key = lambda a: {tuple(np.round(r, 4)) for r in a}  # noqa: E731
            km, kt = key(mine), key(theirs)
            self.assertGreater(len(km & kt) / len(kt), 0.995)
        else:
            self.assertGreater(same.mean(), 0.995)

    def test_frame_gt_matches_simulation(self):
        import scale_scene
        import scale_synth
        import synth_profiles

        cfg = synth_profiles.resolve("dev", ["frames=12"])
        scene = scale_scene.make_scene(cfg, 7, 0, 12, cfg["dt"])
        cams, specs = scale_synth.build_cameras(dict(cfg, cameras=dict(cfg["cameras"], set="legacy")))
        for c in cams:
            c.pop("model")
            c["_proj"] = make_projector(c)
        got = {}
        prof = scale_synth.sim_profile(cfg, specs)
        msr.simulate_sequence(7, "a", 0, "seq_0001", 12, scene, cams, msr.learned_refs(7, prof["grid"]), "unused",
                              False, prof, sink=lambda *a: got.__setitem__(a[6]["t"], a[3]["gt"]))
        for t in (0, 6, 11):
            mine = scale_synth.gt_json(scale_synth.frame_gt(scene, t, scene["poses"][t]))
            self.assertEqual(mine, got[t])
            self.assertGreater(len(mine), 0)


if __name__ == "__main__":
    unittest.main()
