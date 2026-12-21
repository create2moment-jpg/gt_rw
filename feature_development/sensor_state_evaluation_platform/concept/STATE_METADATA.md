# Metadata + sensor state: the foundation

**Status:** concept (2026-12-21), no code. Owner idea: join the metadata that Loomy already has (the Loomy Browser shows it) with the sensor state. This is the fact layer
of [FRAMEWORK.md](FRAMEWORK.md): without rich facts, the six slots have nothing to ask about.

## 1. The idea in one picture

```mermaid
flowchart LR
    L["Loomy metadata<br/>the world around"] --> S["One state<br/>per labelled object"]
    G["Labels<br/>what it is"] --> S
    E["Sensor state<br/>what the car could see"] --> S
    S --> X["Derived facts<br/>lane, direction, events"]
    X --> Q["Any question"]
```

Each source alone is weak. Metadata knows "rain, night, tunnel" but no object. Sensor state knows "6 radar points" but not why. **Together** they can ask:
*far cars at night in rain on a curve, with few radar points, that are braking.*

## 2. What exists today (read in the code and the local sample)

| Source | Content | Resolution | In gt_rw today |
|---|---|---|---|
| **Loomy recording fields** (shown in the browser) | weather, time of day, road type, lanes, speed limit, tunnel, bridge, ego speed and turn rate (min/avg/max), vehicle, radar type | one per recording | no, the field `metadata_json` is empty |
| **Loomy scene stream** `scene_metadata` | weather, **sun position**, ego motion, **curvature**, slope, lane widths, intersection, tunnel | **one per second** | no |
| **Labels, new format** | occlusion, brake light, turn signals | per object | brake light and signals no |
| **Labels, old format** | occlusion, truncation, speed, acceleration, turn rate | per object | partly |
| **Sensor state** (gt_rw) | points per box, radar strength, camera visibility, occlusion, track age, neighbours, ego motion | per object and frame | **yes**, about 50 columns |
| **Model output** | boxes, scores, matches | per prediction | yes |

In the local sample brake light and signals are filled for all 105 new-format boxes, but 55 of them say "Unsure" or "NotSet". Filled does not mean known.

Complete list of fields: [METADATA_CATALOGUE.md](METADATA_CATALOGUE.md). It also shows two sources missing in this table: driver and assistance state, and scenarios of the
behaviour team.

## 3. The key finding
**Loomy can already create the per-second scene data, but the object detection tasks do not ask for it.** Only the End2End task lists the stream `SCENE_METADATA`. The tasks DYO
(1v5r) and DYO_GROUND_TRUTH (GT model) do not (`loomy_usecases/ada/task_stream_specs.py`).

Why it matters: recording fields are lists over the whole recording. "Tunnel: yes and no" does not say **which frames** are in the tunnel. Per second, we know.

So the "once per dataset" idea may start with a **small addition to an existing list** (as an optional stream, so that no recording is lost) and a new dataset version, instead of
a new pipeline. To confirm with the Loomy team: is the source table filled for our recordings, and what does it add in creation time?

## 4. How to join

| Level | Key | Joined how |
|---|---|---|
| Recording | `split_hash` | directly |
| Second | `split_hash` + time | nearest second to the frame; unknown if more than 1 s away |
| Frame | `split_hash` + timestamp | directly |
| Object | frame + `per_sequence_track_id` | directly |

**Check the clocks first.** The recording documents its start time as TAI, the scene stream uses a field called `emitted_at_unix`. If these really are two time systems, they
differ by 37 s, more than a whole 30 s recording, and every join would be silently wrong. Easy test, no trust needed: **ego speed exists in both** the scene stream and
our own ego motion. The two curves must lie on top of each other. This test belongs into every import.

## 5. What the join makes possible

| New fact | Made from | Example question |
|---|---|---|
| **Low sun in the camera** | sun position + ego heading + camera direction | Do we miss cars against the sun? |
| **Lane of the object** | object position + path ego really drove + lane width | Oncoming car, next lane, within 40 m |
| **Expected against real radar points** | range, size, radar type + counted points | Is it a hard object, or did the sensor fail? |
| **Too fast or slow for the road** | object speed + speed limit | Stopped car on a highway |
| **Curve ahead** | curvature + ego turn rate | Is it the curve, or is it our own turning? |
| **Braking car ahead** | lane + brake light + acceleration | How early do we see it? |
| **Weather effect on a sensor** | precipitation + points per box at equal range | How much does rain cost the lidar? |

The third row is the strongest: it turns a count into a judgement. "4 radar points" says little; "4 where 15 are normal" says something is wrong.

## 6. One fact, fully described
Every fact carries the same short description, so that other teams can trust and extend it:

`name · unit · level (recording, second, frame, object, track, event) · source · version · trust A-D · when is it unknown · checked how`

Example: `sun_in_camera · yes/no · frame · scene stream + ego heading + camera angles · v1 · B · unknown without scene stream · 20 frames checked by eye`

**Rules**
- Two sources for the same fact stay **two columns** (weather from the metadata, weather from an image label). Where they disagree is a finding of its own.
- Coarse facts keep their level. A recording value must never look like a frame value.
- **Location stays out:** latitude, longitude, street and city, also vehicle number. Country only if a question needs it. This is personal data.
- Facts about the world never use a model's output. Otherwise a model would be judged by itself.

## 7. Where to compute what

| Compute | Where | Why |
|---|---|---|
| World and road facts | Loomy, at dataset creation | same for everyone, only once |
| Points per box, visibility, lane, track facts | Loomy processor later, gt_rw first | needs trying out before it is fixed |
| New or experimental facts | add-on table in gt_rw | quick, no new dataset needed |
| Everything about a model | after each run | changes with every model |

A fact moves from gt_rw to Loomy when several people use it and its definition has stopped changing. That is the same idea as your questions that become fixed requirements.

## 8. Steps

| Step | Result | Done when |
|---|---|---|
| **M0** | List of all fields, with fill rate and share of "unknown", on the real test set | we know which fields can be trusted |
| **M1** | Recording fields joined to every object | "at night in rain" works on real data |
| **M2** | Scene stream in one small DYO test dataset | ego speed curves match, tunnel frames correct |
| **M2b** | New sensor state, step 1 of [SENSOR_STATE_CATALOGUE.md](SENSOR_STATE_CATALOGUE.md) | same numbers as the trial on the local sample |
| **M3** | First derived facts: lane, sun, expected radar points | each checked by eye on 20 scenes |
| **M4** | Fact list published to other teams | someone else adds a fact without us |
| **M5** | Stable facts moved into Loomy creation | a new dataset version has them from the start |

M0 is cheap, needs no change anywhere and decides everything after it: a field that is empty or wrong in half of the recordings must not become a release question.
