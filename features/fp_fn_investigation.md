# FP / FN investigation ✅ (tab 3): the centrepiece

## What it answers
Why is this detection a false positive, or why was this object missed? It moves from the final error back through the model's computation and shows the evidence for each candidate explanation.

## How to use
1. Open **FP / FN Investigation**. Errors are ranked: FPs by score (confident errors first), FNs by distance (near misses first). Filter by hypothesis type.
2. Select an error. Evidence cards appear:
   - **Detection / GT card:** class, score, box, nearest GT (distance, BEV IoU), duplicates. *Observation.*
   - **Hypotheses:** rule-based suggestions with the evidence that triggered them. *Hypothesis.* Mark each one confirmed or rejected; verdicts are saved in the session.
   - **Decoder-layer evolution:** score, displacement and distance to GT per layer.
   - **Query origin and lineage:** slot and slot type (learned, memory, radar); track; where the query came from in previous frames; whether it was kept in memory.
   - **Sensor contributions per layer:**
     - cross-attention weights when the model has them
     - otherwise the norm share of each sensor's sampled feature, plus per-camera validity
   - **Sampling points per layer:** in BEV and the camera views.
   - **Self-attention partners**, when captured.
   - **Similar errors and similar TPs**, for contrast.

| Hypothesis code | Meaning |
|---|---|
| `duplicate` | Another same-class TP within 1 m |
| `localization` | Same-class GT within 2-4 m |
| `class_confusion` | Other-class GT nearby |
| `background` | No GT within 4 m |
| `temporal_carryover` | Memory slot whose parent was not a TP |
| `fov_border` | Valid in at most 1 camera |
| `late_layer_rise` | Score crossed the threshold only in a late layer |
| `ignore_region` | Centre inside an ignore box |

## What it needs
| Capture level | What you get |
|---|---|
| `standard` | Detection card, hypotheses, decoder evolution, origin |
| `detailed` | Adds sampling, sensor contributions and self-attention |
| model with temporal memory | Lineage and `temporal_carryover` |

## Limits
- **Hypotheses are rules over observations, not causal attributions.** "Feature sampled at X" does not prove "X caused the FP".
- Sensor-evidence hypotheses (under-observed objects, radar ghosts) arrive with the [sensor data explorer](sensor_data_explorer.md).

## Related
- `docs/architecture/DEBUGGER_DESIGN.md` §6
- `backend/gtdebug_backend/hypotheses.py`
- Findings F-10 (camera out-of-view leak), F-13 (no refinement), F-32 (eviction)
