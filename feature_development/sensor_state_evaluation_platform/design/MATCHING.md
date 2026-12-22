# Matching predictions to labels: one interface, several implementations (cards S2.1, S2.4, S2.6)

Owner request (2026-12-22): use the same matching logic as the project's evaluation, through an interface, so that the
project's code can be reused or another implementation plugged in.

## What the project does today (two evaluations, two definitions)

| | `DetectionMetric` | evil offline evaluation |
|---|---|---|
| Code | `sparse_detection/metrics/detection_matcher.py` `_match_boxes` | `evil/.../preprocessors/detectionMatcher.py` |
| Distance | centre distance on the ground (2D) | centre distance in 3D, limits 0.5 / 1 / 2 / 4 m |
| Order | highest score first, nearest free label | highest score first, best free label |
| Classes | per class | class-agnostic; pairs of different classes count neither as hit nor as error (F-130) |
| Ignore regions | not used | absorb predictions that no label took |
| Result per box | computed, then thrown away (only totals are saved) | same |

Details and sources: `docs/ground_truth/12_evaluation_and_visualization_infra.md` §2.2, §3.3. The same box can be a hit in
one and a false object in the other, so every answer names the matcher and rule it used.

## Design: ports and adapters

```
prediction reader (IF-03) -> predictions --+
                                           +-> Matcher (port) -> pairs -> core: result, errors, storage -> SQL
stored facts --------------> labels -------+
```

**The port is small.** A matcher gets the boxes of ONE frame and returns pairs, nothing else:

```python
class Matcher(Protocol):
    name: str
    version: str
    def match(self, labels: Boxes, predictions: Boxes, rule: MatchRule) -> Pairs: ...
```

- `Boxes`: numpy columns (centre x/y/z, size, yaw, class id, score, ignore flag, row number). No torch, no project types.
- `Pairs`: label row, prediction row, distance or similarity; plus predictions absorbed by an ignore region.
- **The core decides everything else, once for all matchers:** hit, miss, false, below_score, ignored, not_supported,
  position/speed/yaw errors, keys, storage. So matchers differ only in who belongs to whom.
- Matchers are found like readers: entry point group `sensor_state.matchers`, switched on by name, never implicitly.
- The match set id contains matcher name, matcher version and rule. Results of two matchers are stored side by side.

## Implementations

| Name | Where | Runs | Purpose |
|---|---|---|---|
| `greedy_center_bev` | built in, numpy only | anywhere | daily use; same rule as `DetectionMetric` (as gt_rw `evidence/`) |
| `project_detection_metric` | plug-in package outside the module (it imports the project) | project environment | calls the project's own function; the referee |
| `evil_center_3d` | plug-in | project environment | the official offline evaluation's rule, when I-4 names it as the judge |
| Hungarian, overlap | plug-in | anywhere | only when a question needs it |

**Why not only the project's function?** It is private (`_match_boxes`), needs numba and the project environment, and may
change without notice. **Why not only our own?** Then nobody could prove that it is the same. So: own one for speed,
project one as proof.

**Parity test (acceptance):** same boxes, same rule -> the same pairs from `greedy_center_bev` and
`project_detection_metric`, box by box. On made-up frames including ties and empty frames, then on one real evaluation;
the totals must equal what the project reports. A difference stops the use of the built-in one for release questions.

## Rules for other implementations

1. Same input, same pairs; ties are broken in a documented way (score, then x, then y).
   The project sorts with `np.argsort(scores)[::-1]`, which does not define the order of equal scores: the adapter hands
   the boxes over in our order, and the parity test treats frames with equal scores separately.
2. A matcher never filters by range, score or class on its own: that is the rule's job, so that it is visible.
3. A new version number for every change of behaviour.
4. It passes the shared contract tests (`tests/matcher_contract.py`, card S2.1), which any package can import.

## Owner decisions (2026-12-22: "go with the defaults"; can be changed later)

| Question | Decision |
|---|---|
| Which rule our questions use | centre distance on the ground, 2 m, per class (`greedy_center_bev`) |
| Which score judges a 1v5r release (I-4) | the project's own `DetectionMetric` score. It is more than the 2 m rule: AP averaged over 0.5, 1, 2 and 4 m, plus attributes and tracking (combined score config `box3d_sequential.yml`). Our 2 m numbers are never called the official score |
| At which operating point are gates checked | the release score threshold per class, plus a comparison at equal false alarms per hour |
| Length and label rate of a test recording | assumed about 28 s at 2 Hz until the target trial (S1.7) measures it |
| `label_occlusion` | taken as judged from the lidar view; 0 is not a judgement where the box holds no lidar points (unknown) |
| Sensor facts for false boxes | computed on demand, for false boxes above the release threshold |

Tables, statistics and the order of work: [IMPROVEMENTS.md](IMPROVEMENTS.md) B, C and F.

The interface does not depend on these answers: they are values of a rule, not code.
