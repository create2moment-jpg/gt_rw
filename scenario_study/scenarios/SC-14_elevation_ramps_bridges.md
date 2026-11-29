# SC-14: Elevation (ramps, bridges, tunnels, hills; z range ±5 m, ground)

**Levels:** L2 (no phantom braking under bridges and gantries; ACC on hills), L3 (highway: overpasses, gantries, tunnels, grade changes at 200 m; z correct on ramps), L4/L5 (multi-level roads, parking garages with 10-15% ramps, stacked interchanges) · **Capabilities:** CAP-11 (3D and elevation), CAP-27 (overhead-structure ghosts), CAP-05 (long range on grades), CAP-12 (position incl. z), CAP-24 (tunnels: illumination), CAP-35 (GT z accuracy) · **Setups:** GT, 1v5r

Aliases as in `SC-10_near_field_and_cut_ins.md` (`MM/`, `SD/`, `TC/`, `GT/`, `S1/` = `V5/model.py`, `R1/`, `RFT/`, `PPV/` = `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py`, `RPV/` = `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`, `DCA` = `SD/deformable_cross_attention.py`, `XC/`, `XT/`, `GEO/` = `MM/configs/geometry.py`, `BBL` = `XC/datasets/common/bev_box3d_loader.py`, `EVC`, `EBS`), plus `B3D` = `XT/nn/heads/object_detection/box3d.py`. Static reading only; **effects are hypotheses unless marked measured**. **F-58 caveat:** if the GT lidar map is empty, the lidar statements below are moot and GT z comes from cameras only.

Related: SC-04 (sign-bridge, tunnel and gantry ghosts), SC-06 (tunnel entry/exit illumination), SC-12 (grade pushes far objects out of the z window), SC-13 (trucks on ramps: pitch).

---

## 1. Scenario and requirements

| Sub-scenario | Typical geometry (typical values, not from code) |
|---|---|
| Overpass / bridge above the road | clearance 4.5-5.0 m (EU motorways), deck 1-2 m; vehicles on the bridge at z ≈ 6-8 m relative to the road below |
| Gantry / sign bridge | underside at ~5-6 m, steel, high radar RCS |
| Grade and vertical curves | motorways ≤ 4-5% (mountain 6-8%); a 4% grade change puts the road 5 m above/below the ego plane at 125 m, 7.7 m at 192 m |
| On/off ramps, interchanges | 4-8% grade, curved; ramp traffic above/below the ego carriageway |
| Parking garage ramps | 10-15% (5 m height change in 33-50 m) |
| Tunnels | ceiling 4.5-5.5 m above the road, walls at 1-3 m from the outer lane |
| Ego pitch | braking/acceleration pitch 1-2°: 1° at 192 m is 3.4 m of apparent z (derivation) |

**Expectations** (`../01_levels_and_capabilities.md` CAP-11): L2 no FPs from overhead signs/bridges; L3 z correct on ramps/bridges and no bridge FPs; L4 multi-level roads and garages; GT z error ≤ 0.1-0.2 m and a z range that covers the ODD.

Standards: ISO 21448:2022 (bridges and gantries are textbook triggering conditions for radar FPs); UNECE R157 ALKS (tunnels are in the ODD of the 01 series, subject to conditions); UNECE R152 AEBS (false activations).

## 2. Physics and sensors

Background: `../../docs/sensors/lidar.md` §3.7 (ground), §3.11 (mounting/calibration), §4.1 (ground segmentation); `radar.md` §3.4 (ghosts, sign bridges), §3.8 (elevation ambiguity); `camera.md` §1.4-1.5.

- **Lidar:** measures z well (2-3 cm range noise; vertical beam spacing ~0.11° near the horizon, `lidar.md` §0.2). Ground is not planar: crowns, kerbs, slopes; the ground ring spacing grows as r²·Δθ/h (0.9 m at 30 m, `lidar.md` §0.2). Bridge undersides at 4.5-5 m and tunnel ceilings return dense points. Pitch calibration error appears as a tilted ground (`lidar.md` §3.11).
- **Camera:** elevation is encoded in the image row; a pitch error of 0.1° shifts a point at 100 m by 0.17 m vertically; vehicle pitch dynamics move the horizon (inference: static extrinsics per recording).
- **Radar:** limited elevation aperture; either no elevation (z assumed) or coarse elevation with quality flags that are not loaded (F-60). Overhead structures project onto the road as static, high-RCS, in-lane returns (`radar.md` §3.4, §3.8). Ground-bounce multipath causes RCS fading and false elevation.

## 3. How the current models handle it (code-grounded)

### Shared: z range, labels, box format, propagation, metric

- **Detection range z ∈ [-5, 5] m** (`TC/:376-383`, hard-coded `z_min=-5.0`, `z_max=5.0`, not derived from the layout); learned reference points are normalised over this 10 m range (`SD/fusion_head.py:723-730`).
- **GT boxes are not filtered by z.** Only the centre xy is checked against the BEV grid (`BBL:466-477`; `XT/data/definitions/bev.py:493-507`, "x and y only"). A labelled vehicle on an overpass at z ≈ 7 m is a normal target (if the upstream labels contain it, inference).
- **Reachability in z:** learned anchors start in z ∈ [-5, 5] m (`U[0,1)^3`, `SD/fusion_head.py:721`) but are unconstrained (F-14); the centre is `r + clip(Δ, ±10 m)` (`SD/fusion_head.py:1468`), so z up to ±15 m is reachable in principle. DN references are clamped to [0, 1] (`SD/denoising.py:295-296`), i.e. a DN query for an object at z = 7 m starts at z = 5 m. Memory references are not clamped (`SD/fusion_head.py:1322`); their positional embedding is then out of the trained range (F-14 H-14).
- **Box format is yaw-only:** `(cx, cy, cz, log l, log w, log h, sin yaw, cos yaw, …)` (`B3D:101-133`). Pitch and roll of labels are discarded, so a truck on an 8% ramp (4.6°) is learned as an upright box; over 16 m its ends differ by ~1.3 m in z (derivation).
- **Ego-motion compensation of memory** uses the full 3x4 relative pose (`SD/fusion_head.py:1555-1563`), so pitch changes between frames are applied to propagated reference points. Velocity is 2D (vx, vy) and is rotated with the 3x2 block, which can add a z component (F-47); vertical target motion on ramps is not modelled.
- **Metric:** evil uses the **3D** centre distance (`EBS:166-192`) with 0.5/1/2/4 m thresholds (`EVC:126-137`), so a z error alone can turn a TP into FP + FN; pitch and roll weights are 0 (`EVC:126-137`).
- **Ignore matching** in the loss uses the 3D norm for the radial distance (`SD/fusion_head_loss.py:603-607`); z contributes, slightly, to which predictions are ignored (inference, negligible except on bridges).

### GT (5 cameras + reference lidar, offline)

- **Lidar z window:** points outside the voxel volume (z ∉ [-5, 5] m) are cut before voxelisation (`PPV/:245`); only one z layer exists (`PPV/:250`). Consequences (derivation; vehicle-frame origin assumed near the ground, `lidar.md` §3.7):
  - Vehicles on an overpass (z ≈ 6-8 m) have **no lidar points**; only cameras can support them.
  - Bridge undersides and tunnel ceilings at 4.5-5 m are **inside** the window and are pooled into the same pillars as the vehicles below them (one z layer); only the offset-to-pillar-mean feature and max/sum pooling separate them (`lidar.md` §3.7; DC-E-06).
  - On a 4% grade change, the road leaves the window beyond ~125 m (upwards: objects cut from the top; downwards: cut from the bottom); at 192 m a 3% change is already 5.8 m (derivation). This interacts with SC-12.
- **No ground model:** no ground removal and no height-above-ground feature (`lidar.md` §3.7, §4.1). z is normalised by the volume extent (`PPV/:21-31,145-192`), so on a slope the same car has a different absolute z feature at different ranges.
- **Cameras:** the head projects the 3D sampling point with full extrinsics and the cylindrical model (`DCA:268-292`); z of the sampling point changes the image row, and only `z_cam > 0.5` m is checked (`DCA:273-274`). The z offset is predicted per layer (bias init U(-2, 2) m per axis, `DCA:181`); BEV sampling ignores z (`DCA:346-359`), so on a bridge the lidar s4/s32 samples at (x, y) see the road below while the camera samples see the bridge (inference). TV cameras: the deformed-cylinder mismatch grows with elevation angle (F-11), i.e. for objects on ramps close to the vehicle or on overpasses at short range.
- **No geometric augmentation** (no rotation/pitch/z-shift augmentation configured; the only loader transform is `FixedRadarDropoutConfig`, `MM/configs/model/release_temporal/model.py:1051`), so the model sees grades only as they occur in the data.

### 1v5r (1 camera + 5 radars, online)

- **Radar z** is normalised over 3x the volume, i.e. ±15 m (`RPV/:126-128`, comment "range seems to not fit well for z yet"), so real radar z values occupy a narrow band and carry little signal (`radar.md` §3.8). Elevation quality flags are not loaded (F-60).
- **Overhead structures:** static high-RCS returns from gantries/bridges land in-lane; the training data removes known sign-bridge ghost labels (`gt_filter_path = sign_bridge_ghosts_in_training.json`, `TC/:321`; SC-04), but the radar points themselves remain.
- **z outside the camera FoV:** in the 248.4° radar-only sector there is no measurement of object height or elevation except weak radar z, so predicted z there is essentially a learned prior (hypothesis); on ramps beside the ego carriageway this gives z errors of metres.
- **FC1 at stride 32:** one cell is ~1.55° (DC-E-02), so the vertical position of a far object on a grade is resolved to ~2.7 m at 100 m from the camera alone (derivation).
- **Tunnels:** walls and ceiling produce dense static radar clutter and mirror ghosts (`radar.md` §3.4); FC1 exposure transitions (SC-06).

## 4. Expected behaviour today (hypotheses)

| Symptom | Setup | Mechanism | Severity | Confidence |
|---|---|---|---|---|
| FN or poor z for vehicles on overpasses and high ramps | GT | lidar points cut above 5 m; camera only | L3/L4 medium (not in ego path but in GT completeness) | medium |
| FPs or corrupted features under bridges / in tunnels | GT | bridge/ceiling points within z ≤ 5 m pooled with road objects in one z layer | L2/L3 medium | medium |
| Phantom objects at gantries/bridges | 1v5r (GT 5v5r1l) | radar elevation ambiguity, z normalised over ±15 m | L2/L3 high (phantom braking) | medium-high |
| Far objects on grades lost beyond 120-190 m | GT | z window ±5 m relative to ego plane | L3 high | medium |
| z errors of 0.5-2 m on ramps; boxes not pitched | both | yaw-only boxes, no height-above-ground, radar-only z prior outside FC1 | L3 medium, GT role high (CAP-35 ≤ 0.2 m) | medium |
| TP/FP flips from z error alone in evil | both | 3D centre distance with 0.5 m threshold | medium (metric) | high |
| Track jumps when ego pitches strongly (braking on a crest) | both | 1° pitch = 3.4 m apparent z at 192 m; full-pose memory compensation is correct if odometry pitch is accurate | low-medium | low |

## 5. Observing it in the workbench

- **Sensors** tab (planned, `../../docs/architecture/SENSOR_EXPLORER_DESIGN.md`): lidar z histogram with ±5 m markers, per-pillar z min/max/mean (S1), fitted ground height vs range (`lidar.md` §3.7 check) — shows points cut by the window and bridge/ceiling points inside it; radar z histogram per sensor.
- **Detections** tab: camera views with projected boxes reveal z errors (box floating/sunken); BEV alone hides them.
- **FP / FN Investigation**: *localisation* badge (nearest GT 2-4 m) for z-only errors; evidence `lidar_points` = 0 for objects above 5 m (*under-observed*).
- **Sampling Microscope**: per-layer sampling z vs GT z; whether camera and BEV samples refer to different levels under a bridge.
- **Missing:** no side/elevation view of boxes; no scene tags for bridges, tunnels, ramps; no ego pitch/grade timeline; no 1v5r capture.

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Widen the z range (e.g. [-10, 15] m) for points and the detection range, or define z relative to a fitted ground | yes | yes (detection range only; radar z) | small-medium | overpass vehicles and far objects on grades kept | CAP-11, SC-12 |
| Height-above-ground per point (`z - z_g(x, y)`) and an `is_ground` pillar ratio | yes | n/a | small | robust z on slopes; separates low objects from ground | `lidar.md` §3.7, §4.1 |
| Multi-z pillars or sparse 3D voxels | yes | n/a | medium-high | road objects separated from bridge/ceiling points in the same column | DC-E-06 |
| Pitch/roll in the box format (at least for GT; or a ground-normal per box) | yes | optional | medium | correct boxes on ramps; evil pitch/roll scores usable | `B3D:101-133`; `EVC:126-137` |
| Radar z: normalise to the true range, use elevation quality, mask low-quality z | 5v5r1l | yes (loader + QNN buffers) | small | fewer bridge/gantry phantoms | F-60, DC-E-11, `RPV/:126-128` |
| Map/odometry prior: road grade and overhead-structure positions as inputs or for ignore regions | yes | yes (if map available) | medium | grade-aware z; gantry FP suppression | SC-04 |
| Grade/pitch augmentation (rotate point clouds, boxes and camera extrinsics consistently) | yes | yes | medium | robustness on unseen grades | - |
| Offline: multi-sweep + map-based ground; bidirectional tracking to recover z on overpasses from cameras across frames | yes | no | medium | GT z accuracy on bridges/ramps | CAP-39 |
| Report BEV and 3D matching separately; add a z-error KPI | yes | yes | small | z errors visible but not conflated with BEV errors | `EBS:166-192` |

## 7. Experiments

**Data selection.**
- Ego grade/pitch from relative odometry (pitch component of the 4x4 relative pose) and from a fitted lidar ground plane at 5-30 m (`lidar.md` §3.11 check).
- GT boxes with |cz| > 3 m (ramps, overpasses) in raw annotations; frames where lidar points at z ∈ [4, 5] m cover the road (bridge/tunnel ceiling).
- Sign-bridge sequences listed in `sign_bridge_ghosts_in_training.json` (2,354 sequences, SC-04) as a ready-made bridge/gantry set.
- Static high-RCS radar clusters in-lane with no lidar support (`SENSOR_EXPLORER_DESIGN.md` hypothesis `radar_ghost_candidate`).

**Metrics.** z error p50/p95 per range bin and per |grade| bin; recall for GT boxes with |cz| > 3 m; FP rate per km under bridges/gantries and in tunnels (confident FPs ≥ 0.35); BEV-only vs 3D match rates (difference = z-only failures).

**Ablations.** A1 (GT): z range [-5, 5] vs [-10, 15] (points and head); A2 (GT): height-above-ground feature; A3 (1v5r): radar z normalisation ±15 m vs measured range; elevation quality as feature; A4 (both): pitch augmentation; A5 (eval only): 3D vs BEV centre matching.

**Acceptance (proposal).** GT: z error p95 ≤ 0.3 m within 80 m on grades ≤ 6%; recall for overpass/ramp vehicles within 60 m ≥ 0.9; 1v5r: confident in-lane FP rate under gantries/bridges reduced by ≥ 50% without recall loss.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-174 (SC14-C1) | ARCH | GT targets are filtered by centre xy only, while lidar points are cut to z ∈ [-5, 5] m. Labelled objects above 5 m (overpasses, high ramps) are targets with no lidar evidence, and DN references for them are clamped to z = 5 m. | `BBL:466-477`; `XT/data/definitions/bev.py:493-507`; `PPV/:245`; `SD/denoising.py:295-296` | Confirmed mechanism; frequency of such labels unknown |
| F-175 (SC14-C2) | ARCH | The detection-range z bounds are hard-coded (`z_min=-5.0`, `z_max=5.0`) in the task config, independent of the BEV/lidar layout, so widening the lidar z range alone would leave the head normalisation unchanged (same build-time coupling pattern as F-33). | `TC/:376-383`; `MM/components/lidar/definitions.py:103-104` | Confirmed by reading |
| F-176 (SC14-C3) | ARCH | Bridge undersides and tunnel ceilings at 4.5-5 m lie inside the single-layer pillar volume and are pooled with objects below them; there is no height-above-ground or multi-z feature to separate them. | `PPV/:245-250`; `lidar.md` §3.7 | Hypothesis (effect unmeasured) |
| F-173 (SC14-C4) | EVAL | evil matches on the 3D centre distance with a 0.5 m strictest threshold while boxes have no pitch/roll; on ramps and for tall objects z errors flip matches without any BEV error, and no separate z KPI exists. | `EBS:166-192`; `EVC:126-137`; `B3D:101-133` | Confirmed config; impact unmeasured |
