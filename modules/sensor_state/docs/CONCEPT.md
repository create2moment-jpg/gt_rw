# Sensor state: the concept

## The question
"How good is this model for the objects that matter to me: cars in my lane on a highway, objects near a roundabout, at night?" Averages over a test set hide this. The module answers it for **any selection of objects or scenes**, with the usual scores (recall, precision, false boxes, F1, AP), and shows how the answer changes when the matching rule is relaxed (0.5 / 1 / 2 / 4 m).

## Four tables
```mermaid
flowchart LR
    D["dataset<br/>(labels, ego, sensors)"] -->|"once per dataset, CPU"| F["facts<br/>key: recording, frame, object"]
    D --> S["scenes<br/>key: recording, frame"]
    M["model"] -->|"saved boxes"| P["predictions<br/>key: run, recording, frame, box"]
    F --> X["matches<br/>key: match set, label or box"]
    P --> X
    S --> Q["selection + scores"]
    F --> Q
    X --> Q
```
| Table | Holds | Key |
|---|---|---|
| facts | per labelled object: class, distance, speed, lane, path, radar and lidar evidence, camera view, history | recording, frame, object |
| scenes | per recording and frame: road type, time of day, weather, tunnel, roundabout, ego speed | recording, frame |
| predictions | the boxes of one model run, with scores | run, recording, frame, box |
| matches | which box belongs to which label under a rule (class, distance), plus the path facts of the boxes | match set, label or box |

## Why computed once
Facts depend on the data, not on the model. They are computed on CPU once per dataset version and kept; every new model only adds a run and a match set. A **fact** is one value about one object or frame, with a unit and a version, and it may be **unknown** (no radar in range, no lane known). Unknown is stored as unknown, never as zero.

## How a selection gets its metrics
A selection is a SQL condition on the facts (a named file such as `my_lane.sql`, or `--where`). The match is made first, for all objects; the selection is applied afterwards. A label decides found or missed, a box decides false box. A pair across the edge of the selection is counted and shown. A selection is checked by the database (one read-only condition, no side effects), so a file cannot write or read elsewhere.

## Estimate and unknown
Numbers with unknown facts come as a range ("if unknown counted": low to high), never as a single value that hides the gap. A 95 % interval over recordings is given only from 20 recordings. The time and size for a full set are estimates from the sample. Facts that need sensors a recording does not have stay unknown, and the report says how large that share is.

## Later: a Loomy dataset
The facts are plain tables with stable keys. When it is clear which facts matter, the same tables can be written as extra streams of the Loomy dataset (a processor), so that every user gets them with the data and no side store is needed. Until then the side store avoids new dataset versions for every change.

See `trial/README.md` for trying it on a new machine, `DESIGN.md` for the module structure and `DECISIONS.md` for the reasons.
