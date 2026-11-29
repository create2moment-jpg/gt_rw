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

| File | Content |
|---|---|
| `01_levels_and_capabilities.md` | SAE levels L2-L5 and ODD; catalogue of SOTA detection and tracking capabilities (CAP-xx) with expectations/KPIs per level |
| `02_operating_conditions.md` | Cross-cutting conditions that are not scenarios but shape behaviour, especially FPs: **training at 2 Hz vs inference at 15 Hz**, frame-rate and Δt dependence of the temporal model, latency, sensor sync |
| `scenarios/SC-xx_*.md` | One file per scenario (list below) |
| `03_expectation_matrix.md` | Level × capability × setup (GT, 1v5r): expected performance today, gap, and confidence |
| `04_improvement_plan.md` | Ranked improvements to meet the requirements: offline vs online, cost, links to design study (DC-xx), findings (F-xx), roadmap (P0-P4) |

## Scenarios

| ID | Scenario | Group |
|---|---|---|
| SC-01 | Fast ego rotation (high yaw rate, U-turns, roundabouts): is the temporal model good enough, is it sensor dependent, does yaw in ego-motion compensation help? | Motion |
| SC-02 | Highway cross traffic and high relative speed: lidar not target-motion-compensated; effects on boxes, velocity and tracking | Motion |
| SC-03 | Target turning and accelerating (intersections, cut-ins): constant-velocity propagation limits | Motion |
| SC-04 | False positives from clutter: radar ghosts (multipath, guardrails, bridges, tunnels), reflections, spray, exhaust, vegetation, construction | False positives |
| SC-05 | Stationary and stopped objects (end of jam, broken-down vehicle, static clutter vs real obstacles) | False positives |
| SC-06 | Adverse conditions: rain, fog, snow, night, glare, low sun | False positives |
| SC-07 | Sensor degradation and failure: blocked camera, missing radar, lidar dropout, miscalibration | False positives |
| SC-08 | Occlusion and reappearance: track continuity, ID persistence | Temporal |
| SC-09 | Dense traffic exceeding query/memory capacity (256 / 192 tokens) | Temporal |
| SC-10 | Near field and cut-ins: blind spots, truncation, FoV borders | Geometry |
| SC-11 | Vulnerable road users: small, crowded, partially visible | Geometry |
| SC-12 | Long range (highway L3: 150-250 m) | Geometry |
| SC-13 | Large and articulated vehicles: trucks, trailers, buses | Geometry |
| SC-14 | Elevation: ramps, bridges, tunnels, hills (z range ±5 m, ground) | Geometry |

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
