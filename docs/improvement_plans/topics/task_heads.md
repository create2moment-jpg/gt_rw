# Other task heads

Applies to: occupancy first, then road symbols. Status: **idea; not before the first error table**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

### 7.1 What is generic already, what is box-specific
| Part | Generic? | Evidence |
|---|---|---|
| Store, manifests, versions, catalog, sets, questions (SQL), bootstrap, report | yes | `SS/store/`, `SS/sets/`, `SS/questions/`: tables, keys, versions only |
| Levels | yes, a registry | `SS/core/levels.py:26-54`; new levels register without core change |
| Result classes hit / miss / false / below_score / ignored / not_supported | yes for any instance task | `SS/matching/classify.py:1-9`: decided once, outside the matcher |
| Backend view | nearly box-free | `backend/gtdebug_backend/sensor_state_view/`: "box" appears in 3 of 21 files (metrics, results, sets) |
| Label record | **box** | `SS/core/model.py:118-132` (`LabelBox`); `DatasetReader.labels()` returns it (`SS/ports.py:33`) |
| Prediction record | **box** | `SS/runs/model.py:85-102` (`PredictionBoxes`); `PredictionReader.boxes()` (`SS/runs/port.py:27`) |
| Matcher input and rule | **box** | `SS/matching/port.py` (`Boxes`, `MatchRule.distance_m`, `Pairs.distance_m`) |
| Pair errors | **box** | `SS/matching/classify.py`, `pair_errors` (x, y, speed, yaw, length) |
| Object level key | box-flavoured but reusable | `SS/core/levels.py:48` (`frame_key, label_set, kind, track_id`) |
| Facts `object_*`, `why` limits and class sizes | **box and 1v5r** | `SS/facts/object_*.py`, `SS/metrics/why_config.py` (`CLASS_FACTS`) |

### 7.2 The smallest contract: a task kind with three shapes, not a universal geometry
Heads fall into three families. Only the first needs a matcher.

| Family | Heads in `MM/tasks/` | What the framework needs |
|---|---|---|
| **Items** (things with a place and a class) | sparse_detection, box3d, road_symbol, specific_static_objects_3d, traffic_light, traffic_sign, light_detr, lane3d / lanesegnet (a lane is an item with a polyline) | item tables + matcher + pair errors |
| **Fields** (a value per cell) | occupancy, gmd | counts per frame and zone, no matcher |
| **Frame labels** | blockage | one row per frame |
| Plans | hydra_mdp_planner | do not serve |

```python
# sensor_state.tasks.port  (proposal; version 1)
class TaskKind(Protocol):
    name: str            # "box3d", "road_symbol", "occupancy_zone", "blockage"
    version: str
    family: Literal["items", "field", "frame"]
    label_level: str     # a registered level, e.g. "object", "road_symbol", "zone_frame"
    columns: Columns     # typed columns with units, as FactSpec does today

    def match(self, labels: pa.Table, predictions: pa.Table, rule: Mapping[str, float | bool | str]) -> Pairs: ...
        # items only. Pairs gains `cost: float64` (unit named by the kind); `distance_m` stays for boxes.
    def errors(self, labels: pa.Table, predictions: pa.Table, pairs: Pairs) -> pa.Table: ...
        # one row per pair, columns declared with units
```
Example: `TaskKind(name="road_symbol", family="items", label_level="road_symbol", ...)` with
`rule = {"distance_m": 1.0, "same_class": True}`; labels and predictions carry `x_m, y_m, length_m, width_m, heading_deg, class, score`
(the head's own output: centre, centre-to-front, length / width, class: `MM/tasks/road_symbol/definitions.py:159-167`).
Errors: `PluginError("unknown task kind")`, `UsageError` when a rule key is not declared by the kind. Boxes become the first `TaskKind`; nothing else moves.

Generic afterwards without more work: night (one saver per head is the real cost, on the project side), metrics (classify + questions), report.
The **Player** is the expensive part: each family needs its own drawing. Do not generalise it; add one overlay per head when someone uses it.

### 7.3 First head to try
**Occupancy, as a "field" kind at frame x zone level.** Reasons: it is the only other head in the release model (`R1/:378-386`), so it is the
one the owner ships; it needs no matcher (smallest step that proves the second family); and it gives the detection study an independent witness:
"is the cell under a false box occupied?" is the same question as "sensor points in predicted boxes" (topics/error_budget.md), answered by the model itself.
Unknown: whether an occupancy prediction saver exists in the project (not checked). If not, this waits; do not write a saver for the weak assistant to maintain.
**Second:** road_symbol, the cheapest proof of the item family beyond boxes.

### 7.4 Multi-task training and sparse detection
*Observation (code):* shared camera and radar encoders; detection weight 42 vs occupancy 12.2; data 9:1; uncertainty weighting with post-normalisation.
*Inference:* (1) the fixed weights matter less than they look once the log-sigmas adapt (DD04-C2), so "raise the detection weight" is not a lever;
(2) the radar encoder serves two masters: occupancy rewards static structure, detection rewards movers and box centres; (3) QAT and quantisation
overrides are shared, so an encoder change for detection can cost occupancy accuracy after quantisation.
*Cheapest check (S, no training):* if a single-task `S1` checkpoint and a two-task `R1` checkpoint of the same data version exist, run both through
the same night. The detection difference is the price or the benefit of sharing. If only one exists, record that as unknown.
**Every result must name which of the two it was measured on.**

### 7.5 What NOT to build
A universal geometry type; a generic matcher with pluggable costs before a second item head exists; planner support; Player overlays ahead of use;
Databricks publishing (IF-16/17) before one finding has been acted on.
