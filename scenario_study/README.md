# Scenario study: driving scenarios, automation levels and our two setups

What a state-of-the-art object detection and tracking system must handle, per automation level, and how our two setups cope today:

| Setup | Sensors | Constraints | Role |
|---|---|---|---|
| **GT (offline)**: `sparse_detection_temporal_ground_truth_loomy` | 5 cameras (4 TV + FC1) + reference lidar | **None in principle**: offline, can use future frames, multiple sweeps, any compute | Produces ground truth; must be better than any online model it trains or evaluates |
| **1v5r (online)**: `sparse_detection_temporal_1v5r` | 1 FC1 camera (mono/trifocal) + 5 radars | Compute, latency, QNN quantisation, sensor set; **trained at ~2 Hz, run at ~15 Hz** (owner, to be verified in config) | Deployed perception |

For each scenario the study answers:
1. Which levels need it, and what is expected.
2. What physically happens: sensors, motion, geometry.
3. How the current code handles it, citing `path:line`.
4. Expected behaviour and performance today (a **hypothesis** unless measured).
5. How to observe it in the workbench.
6. Improvements:
   - **offline/GT**: unconstrained
   - **online/1v5r**: compute- and sensor-bound
7. Experiments to measure it.

## Index

| File | Content | Status |
|---|---|---|
| `01_levels_and_capabilities.md` | SAE levels L2-L5 and ODD; catalogue of SOTA detection and tracking capabilities (CAP-xx) with expectations/KPIs per level | done (CAP-29 row corrected 2026-11-29: `subsampling_factor=3` is sequence-level, see `02` §1) |
| `02_operating_conditions.md` | Cross-cutting conditions that are not scenarios but shape behaviour, especially FPs: **training at 2 Hz vs inference at 15 Hz**, frame-rate and Δt dependence of the temporal model, latency, sensor sync | done |
| `scenarios/SC-xx_*.md` | One file per scenario (list below) | done (all 14) |
| `03_expectation_matrix.md` | Level × capability group × setup (GT, 1v5r): expected performance today (Meets / Partially / Gap / Unknown), limiting factor, driving scenarios, confidence, GT margin; FP-critical capabilities; per-scenario summary; conclusions blocked by runtime checks | done |
| `04_improvement_plan.md` | Ranked plan per setup (GT offline, 1v5r online) in phases 0-3, linked to OPP-xx (design-study SUMMARY), F-xx, DC-xx and new scenario items SCN-01..23; targets per level; the owner's three concerns | done |

## Scenarios

| ID | Scenario | Group | Status |
|---|---|---|---|
| SC-01 | Fast ego rotation (high yaw rate, U-turns, roundabouts): is the temporal model good enough, is it sensor dependent, does yaw in ego-motion compensation help? | Motion | done |
| SC-02 | Highway cross traffic and high relative speed: lidar not target-motion-compensated; effects on boxes, velocity and tracking | Motion | done |
| SC-03 | Target turning and accelerating (intersections, cut-ins): constant-velocity propagation limits | Motion | done |
| SC-04 | False positives from clutter: radar ghosts (multipath, guardrails, bridges, tunnels), reflections, spray, exhaust, vegetation, construction | False positives | done |
| SC-05 | Stationary and stopped objects (end of jam, broken-down vehicle, static clutter vs real obstacles) | False positives | done |
| SC-06 | Adverse conditions: rain, fog, snow, night, glare, low sun | False positives | done |
| SC-07 | Sensor degradation and failure: blocked camera, missing radar, lidar dropout, miscalibration | False positives | done |
| SC-08 | Occlusion and reappearance: track continuity, ID persistence | Temporal | done |
| SC-09 | Dense traffic exceeding query/memory capacity (256 / 192 tokens) | Temporal | done |
| SC-10 | Near field and cut-ins: blind spots, truncation, FoV borders | Geometry | done |
| SC-11 | Vulnerable road users: small, crowded, partially visible | Geometry | done |
| SC-12 | Long range (highway L3: 150-250 m) | Geometry | done |
| SC-13 | Large and articulated vehicles: trucks, trailers, buses | Geometry | done |
| SC-14 | Elevation: ramps, bridges, tunnels, hills (z range ±5 m, ground) | Geometry | done |

## Key results

All results are hypotheses from static reading; nothing was measured. Four runtime checks can still move them:
- **F-58** lidar `delta_t`: now likely benign;
- **F-94** camera init;
- the **frame-rate histogram**;
- the **frequency of the 250-box label cap**.

See `03_expectation_matrix.md` §6.

**GT (offline, 5 cameras + reference lidar).**
- **Fitness:** a plausible label source for **L2 and most of L2+**, but not yet for **L3**.
- **Why not L3:**
  - The BEV range (192 m forward, 96 m rear) is shared with the online model, so GT is never ≥ 1.2× the online range, and it is below L3 highway needs.
  - The model runs causally like an online detector. It leaves its offline advantages unused: future frames, multi-sweep, smoothing, ensembles (CAP-39).
- **Label quality issues:**
  - The lidar per-point time is discarded, so labels of fast objects can carry an along-velocity bias of up to ±1.5 m at 30 m/s (SC-02).
  - The autolabels contain an evidenced confident static-ghost mode at gantries. It was fixed label-side only, with a list (SC-04).
  - Training labels are capped at 250 per frame, and the surplus is trained as background (SC-09).
  - Labels come at ~2.14 Hz, while the online model runs at ~15 Hz.
- **Ego rotation is handled exactly** for positions and velocities (SC-01).
- **Top 5 actions:**
  1. Run the Phase 0 checks.
  2. **OPP-01** extended: fill lidar `delta_t` from the per-point timestamp.
  3. **SCN-10**: label cap → ignore.
  4. **OPP-05**: offline association, RTS smoothing, rigid size, labels densified to 10-15 Hz.
  5. **OPP-10 + SCN-04**: multi-sweep deskew and target-motion-compensated refit. With OPP-20, lidar-support acceptance for static labels.

**1v5r (online, FC1 + 5 radars, QNN).**
- **Fitness:** fits **L2** inside the ±55.8° FC1 sector and is **partially** fit for supervised L2+. It is **not credible for L3 or above with this sensor set.**
- **Why not L3:** 248.4° of azimuth is radar-only, which means:
  - one modality and no counter-evidence against ghosts;
  - lateral accuracy of about 0.9 m at 50 m;
  - no classification, lights or elevation;
  - side/rear VRUs very weak.
- **Largest unmeasured risk: confident FPs from the 2 Hz training vs 15 Hz inference mismatch.**
  - Δt is not a network input, and the tracker counts frames (death after 0.33 s).
  - Consecutive 15 Hz frames share 83-89% of their radar points, so evidence is over-counted.
  - No KPI is measured at the deployment rate.
- **Other FP drivers:** the out-of-view camera constant on 248.4° (F-10), the broken radar-dropout path (F-56, F-62, F-64, F-65), radar query placement in clutter, and radar z normalisation (F-97, gantry phantoms).
- **Top 5 actions:**
  1. **SCN-13**: seconds-based tracker with M-of-N birth. It is post-processing and ships first.
  2. **SCN-14**: deployment-rate evaluation (FP/h, ECE at 15 / 7.5 / 2 Hz).
  3. **OPP-27 + OPP-28**: decode K = memory 192; radar-dropout bundle.
  4. **OPP-08**: validity mask.
  5. **OPP-33 + OPP-18**: multi-rate training on full-rate data; Δt- and age-conditioned memory. Then OPP-29, distillation from an improved GT.

## Scenario file template

```markdown
# SC-xx: <title>

**Levels:** L2 / L3 / L4 / L5 (why) · **Capabilities:** CAP-xx, … · **Setups:** GT, 1v5r

## 1. Scenario and requirements
What happens on the road; what each level expects (KPIs: range, recall/precision, latency, velocity/yaw accuracy, ID stability).

## 2. Physics and sensors
What each sensor delivers in this scenario (lidar, radar, camera), with typical numbers. Classical knowledge from docs/sensors/.

## 3. How the current models handle it (code-grounded)
### GT (5 cameras + reference lidar, offline)
### 1v5r (1 camera + 5 radars, online)
Mechanisms with path:line; relevant DC-xx / F-xx.

## 4. Expected behaviour today (hypotheses)
Failure symptoms (FP / FN / localisation / velocity / ID); severity per level; confidence.

## 5. Observing it in the workbench
Tabs, cards, tensors, hypothesis codes; what is missing (planned sensor explorer etc.).

## 6. Improvements
| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect | Links |
Separate unconstrained offline options from online options under compute/sensor limits.

## 7. Experiments
Data selection (how to find these scenes), metrics, ablations, acceptance criteria.

## Candidate findings
Code-level issues found while writing (IDs SC<xx>-C<k>; merged centrally into docs/ground_truth/11_findings.md).
```

## Conventions
- **Citations:** cite code `path:line` (aliases as in `docs/ground_truth/09_code_navigation.md`; `V5/` for the 1v5r config dir).
- **Evidence levels:** label hypotheses and inferences explicitly. Cite literature and standards by title/venue/year (SAE J3016, ISO 26262/21448 SOTIF, UNECE R157 ALKS, Euro NCAP protocols, papers).
- **Reuse:** link to `docs/ground_truth/`, `docs/online_1v5r/`, `docs/design_study/`, `docs/sensors/` and `docs/ground_truth/11_findings.md`; don't duplicate.
- **Scope:** `project/tmp/` is not a source of truth.
