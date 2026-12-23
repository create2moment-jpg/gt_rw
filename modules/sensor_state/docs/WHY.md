# WHY: where was it lost?

`weakspots` says WHERE the model is weak ("cars hidden by traffic, 20 to 40 m"). `why` says WHY: it takes every missed object and every false box of a selection (or of a row of the weak spot list) and puts it into the step where it was lost, so that the owner knows what to fix: the **label**, the **sensor**, the **model** or the **tracking**. Backlog W47 D4; background in `feature_development/sensor_state_evaluation_platform/concept/ERROR_BUDGET.md`.

```
python -m sensor_state why --store S [NAME ...] [--where TEXT ...] [--run A [--run B]] [--kind misses|false|both]
                           [--score 0.3] [--distance 2] [--label-kind manual] [--limits FILE.toml] [--list CAUSE]
                           [--by-class] [--slices-file FILE.json] [--json]
```

The selection is the one of `metrics` (named filters, `--where`, nothing = everything). Two runs give the change per cause. `--list CAUSE` also lists the objects of one cause (an id from the tables below, one of `score` / `class` / `position` / `nothing`, or `misses` / `false`).

`--by-class` and `--slices-file` (a JSON list of `{"name", "condition"}`) give one more answer per class or condition, all from one calculation of one run (`slices[]`); the night run uses them.

Two runs count what `metrics` counts: the frames both evaluated, the labels both support, the score limits of the first run for both, boxes under the higher lowest stored score left out, and boxes outside the range or classes both models support are no false boxes (their number is in a message). The label kind is decided once, from the first run, and used for both.

## The rules

1. **One cause each.** The checks below run in a fixed order. The first that fits decides, so a missed object (a false box) is counted once, and the causes add up to the misses (false boxes) that `metrics` counts for the same selection, run, score limit and distance. Objects whose membership of the selection is unknown are counted apart, as in `metrics`.
2. **Unknown is never a guess.** A check needs known facts. If a fact is missing (no camera view, no radar count), the check does not fit; if nothing else fits, the answer is "cannot be said" (`unknown_inputs`, `unexplained`), never "no".
3. **Domain first.** The model is a front camera plus five radars (1v5r). The lidar is only a reference: it helps to doubt a label, never counts as an input. The limits follow the sensors and the traffic and were not read off the sample data; every one is a parameter (`why_config.py`, or `--limits FILE`).
4. **What is special for this selection.** Next to each cause stands its share among ALL misses of the same class(es) of the run ("all of class"). A cause that is much larger in the selection than there is what the selection adds. With a selection of everything the two are equal.
5. **The coarse groups stay.** Each cause belongs to one of the four groups of the metrics view ("score too low", "wrong class", "too far off", "nothing near") and to one fix area (label, data / sensor, model, tracking, cannot be said).
6. **Suggestions, not verdicts.** "What to look at next" is a hint where to look first. A split shows a correlation; only a change of the input or the model (What-if, sensor drop, memory off) proves a cause.

## Missed objects, in the order of the checks

| Step | Cause (`id`) | Fix area | Group in the metrics view | How it is decided | What to look at next |
|---|---|---|---|---|---|
| 1 | label doubtful (`label_doubtful`) | Label | nothing near | No lidar and no radar point in the box although the object is close and not hidden from the camera; or the box has an implausible size for its class; or the label exists only for one frame in the middle of a recording. A hint, never a proof. | Maybe look at these labels by eye first (label review): the ground truth may be wrong, not the model. |
| 2 | just appeared (`just_appeared`) | Tracking | nothing near | In the first seconds of its track, or in the first seconds of the recording: the model needs time (and memory) to pick an object up. | Maybe accept it, or look at the warm-up of the temporal model; keep the first seconds of recordings out of release numbers. |
| 3 | seen, score too low (`score_low`) | Model | score too low | A box of the right class is close enough (the match rule) but its score is under the limit. | Maybe score calibration: a limit per class or per distance, or loss balance. |
| 4 | seen, wrong class (`wrong_class`) | Model | wrong class | No box of the right class, but a box of another class (at the score limit) within the class distance that is itself not a correct find of another object. A box that found its own object does not count. | Maybe more data of this kind, or look at the class loss: the object is found, but named wrongly. |
| 5 | merged with the neighbour (`merged_with_neighbour`) | Model | too far off | A box of the right class lies within the wider distance, and that nearest box already belongs to another object. | Maybe more dense scenes in the training data, or look at duplicate suppression and the number of queries. |
| 6 | wrong place, along the line of sight (`wrong_place_along`) | Model | too far off | A box of the right class lies within the wider distance, not matched to any label, and mostly off along the line of sight (depth). | Maybe look at range estimation: radar range as input, or more far-range examples. |
| 7 | wrong place, across the line of sight (`wrong_place_across`) | Model | too far off | A box of the right class lies within the wider distance, not matched to any label, and mostly off across the line of sight (sideways). | Maybe check the ego motion and the calibration; sideways errors are rarely a depth problem. |
| 8 | outside the camera, too little radar (`outside_camera`) | Data / sensor | nothing near | Not in the front camera's view (or beyond its range) and the radar has fewer points than the minimum. The model had too little input. Only asked when no box of the model is near it, and not when the same track was found a moment ago. | Maybe a sensor limit: accept it for this sensor set, or ask whether another sensor set (side cameras, more radar coverage) would be worth it. |
| 9 | hidden from the camera, no radar (`hidden_from_camera`) | Data / sensor | nothing near | Hidden behind other traffic for the camera and the radar has fewer points than the minimum. The model had too little input. Only asked when no box of the model is near it, and not when the same track was found a moment ago. | Maybe a sensor limit: accept it, or check whether more radar points or a longer memory could bridge it. |
| 10 | lost while hidden (`lost_hidden`) | Tracking | nothing near | The same track was found a moment ago; now neither the camera nor the radar has it. | Maybe tracking memory: keep a track through a short occlusion, with ego motion in memory. |
| 11 | lost while visible (`lost_in_view`) | Tracking | nothing near | The same track was found a moment ago; now the camera or the radar still sees it, and there is no box. | Maybe tracking memory or association: the track was dropped although the input still shows it. |
| 12 | lost, view not known (`lost_unknown_view`) | Tracking | nothing near | The same track was found a moment ago; whether the sensors still see it is not known. | Maybe tracking memory; build the camera and radar facts to tell hidden from visible. |
| 13 | never found, camera sees it (`never_found_camera`) | Model | nothing near | No box near it; the camera sees it and the radar has too few points. | Maybe more data of this kind: an object the image shows but the model does not pick up. |
| 14 | never found, only radar sees it (`never_found_radar`) | Model | nothing near | No box near it; the camera does not see it but the radar has points. | Maybe radar-only evidence is not used enough: more data of this kind, or radar queries. |
| 15 | never found, camera and radar see it (`never_found_both`) | Model | nothing near | No box near it; the camera sees it and the radar has points. | Maybe more data of this kind, or the loss and the matching in training: the input is there, the model ignores it. |
| 16 | cannot be said (`unknown_inputs`) | Cannot be said | nothing near | No box near it, and the camera view or the radar points of this object are not known. | Build the camera and radar facts for these recordings, then ask again. |

Why this order: what is wrong with the *ground truth* comes first, because then nothing about the model is learned; then *time* (the model needs a moment to pick an object up); then the *evidence of the model*: a box that exists (score), a box of another class, a box in the wrong place. Only when the model has no box near the object do we ask whether the *sensors* gave it enough (outside the camera, hidden, too little radar: "too little input"); a model that produced a box had input. Then a track it had and lost, and last "never found". An object that was found a moment ago and is now hidden is "lost while hidden" (memory could bridge it), not a sensor limit.

"Sees" means: the cameras and radars of the run's **sensor set** (`sets assign`, `--sensor-set`; `docs/architecture/SENSOR_SETS.md` of the repository). With two runs one set chooses the objects (default the first run's) and every run is explained with its own set; the answer says so. A set never changes what the model computed: boxes, scores and matches stay the same. The check "label doubtful" always uses the stored lidar count and the stored radar counts of every radar, also when the set leaves these sensors out: they are the reference for the label, not an input of the model. A `camera_range_m` of the set replaces the limit `camera_range_m`. In a store without the tables per sensor the totals are used as built: when they count cameras the model does not have, the sensor causes use the range only and the rest ends as "cannot be said"; when they count fewer cameras than the model has, "seen" is known but "outside" and "hidden" are not. `why` says so in a message. The radar counts as known only when either count reaches the minimum, or both counts are known and below it.

"Seen, wrong class" and "box of another class on a labelled object" use only a neighbour that is not itself a correct find: a box that found its own object does not count. The coarse group "wrong class" of the metrics view counts every box of another class within 2 m, found or not, so the two can differ.

"Wrong place" is split by the line of sight from the car to the object: depth errors (along) and sideways errors (across) have different fixes. "Merged with the neighbour" means the nearest box of the class already belongs to another object.

## False boxes, in the order of the checks

| Step | Cause (`id`) | Fix area | Group in the metrics view | How it is decided | What to look at next |
|---|---|---|---|---|---|
| 1 | duplicate of a found object (`duplicate`) | Model | - | A second box of the same class very close to a box that found an object. | Maybe duplicate removal: non-maximum suppression, or merging of queries. |
| 2 | box of another class on a labelled object (`neighbour_other_class`) | Model | - | A box close to a label of another class (the object is there, the class is wrong); a label that was itself found does not count. | Maybe class confusion: more data of this kind, or look at the class loss. |
| 3 | outside the labelled range (`outside_labelled_area`) | Label | - | Farther than the range in which labels exist. A false box here is a property of the measurement, not of the model. | Maybe cut the evaluation at the labelled range; no training change. |
| 4 | box beside a missed object (wrong place) (`wrong_place`) | Model | - | A box of the same class within the wider distance of a label of this frame that was missed: the model saw the object, but put the box too far off, so it counts twice (a miss and a false box). | Maybe look at the position of the box: range estimation and calibration; fixing it turns a miss and a false box into one find. |
| 5 | ghost of a track that was right (`ghost`) | Tracking | - | The same model track number was matched to a label of the same class a moment ago, and this box lies where that object could have moved to in the time passed; now nothing is labelled there (the object left or is hidden). A track number is not unique over a recording, so class and distance are checked. | Maybe tracking memory: let a track end sooner when the input shows nothing. |
| 6 | on something real without a label (`real_unlabelled`) | Label | - | Lidar or radar points lie inside the box, and no label is there (needs points in the predicted box). | Maybe label review: a real object may be missing in the ground truth. |
| 7 | single-frame flicker (`flicker`) | Model | - | The model track of this box has one stored frame only (counted over all boxes the run stored for that track, not only those above the score limit). | Maybe score calibration or a minimum track length. |
| 8 | nothing there (`nothing_there`) | Model | - | No lidar and no radar point inside the box and none of the checks above fits. | Maybe score calibration, or more empty-background examples. |
| 9 | cannot be said (needs points in the box) (`unexplained`) | Cannot be said | - | None of the checks above fits, and the points inside the predicted boxes are not stored, so "real" or "nothing there" cannot be told. | Store the lidar and radar points inside predicted boxes (the place is `box_points` in why_causes.py), then ask again. |

Why this order: the relation to a *label* is the strongest statement (duplicate; the box of another class on a labelled object that was not itself found), then what is *not a model matter* (outside the labelled range), then a box beside a *missed* object of the same class ("wrong place": the model saw it but put the box too far off, so it counts twice), then *time* (ghost of a track that was right: same model track number, same class, a place the object could have moved to; a track number is not unique over a recording), then what is *there* (points inside the box). "Flicker" counts the frames the run stored for the model track, not only those above the score limit. The points inside predicted boxes are **not stored today**: the check "on something real without a label" (and so "nothing there") needs `lidar_points` and `radar_points` on the boxes. The place is `box_points` in `why_causes.py`: when `box_v` gets those two columns, both checks work without any other change. Until then a false box that no other check explains is "cannot be said (needs points in the box)".

## Limits

All in `why_config.py` (`--limits FILE.toml` changes them without code; `[limits]` and `[class.NAME]`).

| Limit | Default | Meaning |
|---|---|---|
| `radar_min_points` | 3 | radar points in the box (as counted, or moved with the object) that count as "the radar sees it"; fewer is "hardly any" |
| `camera_range_m` | 100 | beyond this distance the front camera is taken as not seeing the object (it sees well to about 40 m and little beyond 100 m) |
| `blink_max_frames` | 1 | a label whose track has at most this many frames, and is not at the start or end of the recording, "exists only for a moment" |
| `appear_s` | 1 | the first seconds of a track: the model needs time to pick an object up |
| `start_s` | 1 | the first seconds of a recording: no memory yet |
| `lost_window_s` | 10 | the same track found this long ago or less counts as "lost" |
| `class_m` | 2 | a box of ANOTHER class this close to a missed object: wrong class |
| `place_m` | 4 | a box of the SAME class this close, but not matched: wrong place (the wider distance) |
| `duplicate_m` | 1.5 | a false box this close to a found box of the same class: duplicate |
| `neighbour_m` | 2 | a false box this close to a label of another class |
| `ghost_window_s` | 3 | the same model track was right this long ago or less: ghost |
| `ghost_speed_m_s` | 60 | a ghost lies within this speed times the time passed (plus place_m) of where its track was right |
| `label_range_m` | 100 | false boxes farther than this are outside the labelled range |
| `box_points_min` | 3 | lidar or radar points in a predicted box that show something real is there (only when the boxes carry points) |
| `examples` | 5 | examples per cause |

Plausible sizes per class, and the range in which "no lidar and no radar point at all" is suspicious (a pedestrian has few points far away; a car has many):

| Class | Length m | Width m | Doubt range m |
|---|---|---|---|
| PassengerCar | 2.5 to 6.5 | 1.4 to 2.5 | 40 |
| LargeVehicle | 4 to 25 | 1.8 to 3.2 | 40 |
| Truck | 4 to 25 | 1.8 to 3.2 | 40 |
| Bus | 6 to 25 | 2 to 3.2 | 40 |
| Motorcycle | 1.2 to 3 | 0.4 to 1.4 | 25 |
| Bicycle | 1 to 2.6 | 0.3 to 1.3 | 25 |
| Cyclist | 1 to 2.6 | 0.3 to 1.3 | 25 |
| Pedestrian | 0.2 to 1.3 | 0.2 to 1.3 | 15 |

## Reading the answer

- `answers[i].misses.causes[]`: `id`, `title`, `area`, `coarse`, `n`, `share`, `recordings`, `share_all_same_class`, `ratio` (share divided by the share among all misses of the class), `next` (the suggestion), up to 5 `examples` (recording, frame, object, distance, and the numbers that decided).
- `groups[]` are the four coarse groups, `areas[]` the fix areas, `unknown` the objects whose membership is unknown.
- Two runs: `compare.misses.causes[]` with `a`, `b`, `change` per cause (B minus A), on the labels both runs support.
- `catalogue` is the table above as data. `list` is set with `--list`.
- The night run writes `export/why.csv` (the top weak spots and each class).

## Limits of the method

- Camera view and "hidden by traffic" come from the labelled boxes only: a wall or an unlabelled car can hide an object too; "visible" means "not hidden by a labelled box".
- The track of a label is the labeller's; a split track makes "just appeared" and "lost" appear too often. A model track id is the model's own.
- Radar points are counted inside the label box (as counted and moved with the object); a radar point can belong to a neighbour.
- A reason is the first that fits, not the only one that fits.
