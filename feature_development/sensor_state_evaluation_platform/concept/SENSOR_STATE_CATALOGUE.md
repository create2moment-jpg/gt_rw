# Catalogue: sensor state properties

**Status:** concept plus a trial on real data (2026-12-21). The trial ran outside the repository; no gt_rw code was changed. World and road facts are in
[METADATA_CATALOGUE.md](METADATA_CATALOGUE.md), joining in [STATE_METADATA.md](STATE_METADATA.md).

**Question behind every property:** *could the car have seen this object, and how well?*

**Status words:** **Have** = in gt_rw today · **Tried** = computed on real data in the trial · **Easy** = data is there, not tried · **Later** = needs image decoding, another
stream or more work

## 1. Radar, per object

| Property | Meaning | Status |
|---|---|---|
| Points in box | how much radar evidence | Have |
| **Points in box, moved with the object** | same, but old points are shifted to where the object is now | **Tried** |
| Number of scans that hit it | seen steadily or only once | Tried |
| Number of radars that see it | overlap of sensors | Tried |
| Age of the newest point | how old is the information | Tried |
| Signal strength (RCS), mean | strong or weak target | Have |
| Signal to noise, mean | reliable detection | Tried |
| Radar speed against track speed | do radar and labels agree | Have (as residual), Tried |
| Quality of angle and distance | radar's own judgement | Easy |
| Speed range limit reached (Gen7) | measured speed may be ambiguous | Easy |
| Angle between movement and line of sight | radar cannot measure speed of crossing objects | Easy |
| Expected points, and **actual / expected** | hard object, or sensor problem | Easy with the full test set |
| Points near the box, but outside | reflections, wrong position | Easy |

## 2. Lidar, per object (reference lidar)

| Property | Meaning | Status |
|---|---|---|
| Points in box | how much lidar evidence | Have |
| **Share of blocked rays** | measured occlusion: rays that stop in front of the object | **Tried** |
| Covered part of the length | whole car or only the rear visible | Tried |
| Covered part of width and height | same | Easy |
| Mean intensity | dark or bright surface | Easy |
| Distance from box to nearest points | is the label placed correctly | Easy |
| Expected points, and actual / expected | as for radar | Easy with the full test set |

For 1v5r the lidar is **evidence only**: the car does not have it, but it tells "nothing to see" from "visible, but missed".

## 3. Camera, per object

| Property | Meaning | Status |
|---|---|---|
| Number of cameras that see it, best camera, image position | visibility | Have |
| Part outside the image | cut off at the edge | Have |
| **Height and width in pixels** | the camera's version of "number of points" | Easy |
| In the overlap of two cameras, distance to the image edge | handover between cameras | Easy |
| Hidden by our own car | fixed mask per camera exists in Loomy | Easy |
| Covered by other objects in the image | occlusion as the camera sees it | Easy |
| Brightness, contrast, blur at the object | dark, glare, motion blur | Later |
| Against the sun | sun position + camera direction | Later (scene stream) |

## 4. All sensors together, per object

| Property | Meaning | Status |
|---|---|---|
| **Seen by**: camera / radar / lidar / none | pattern of evidence | Tried (radar, lidar) |
| Seen by no sensor at all | label comes from tracking, not from this frame | Tried (radar, lidar) |
| Position shift between sensors = speed x time difference | delta-t effect in metres | Easy |
| Position of radar points against lidar points | calibration or time problem | Easy |

## 5. Motion and surroundings, per object

| Property | Meaning | Status |
|---|---|---|
| Position, distance, angle, side, size, speed | basics | Have |
| **Speed from the track** | also for labels without speed | Tried |
| Acceleration, turn rate, lateral speed from the track | braking, turning, cutting in | Easy |
| Direction against ego (same, oncoming, crossing) · heading against road | manoeuvre | Easy |
| Lane relative to ego | ego lane, next lane | Easy from the path ego really drove |
| Time to collision, time gap | how critical | Easy |
| Neighbours within 10 m, nearest neighbour | density | Have |
| Similar object right beside or behind | risk of mixing up two objects | Easy |

## 6. Over time, per object and track

| Property | Meaning | Status |
|---|---|---|
| Track age, gap since last seen, just reappeared | history | Have |
| Lifetime, hidden phases, closest distance | whole track | Have |
| **Evidence in the last second** (points, visible frames) | what a model with memory could know | Easy |
| First time any sensor saw it | fair start for "time until found" | Easy |
| Just entered the view, changed camera | handover | Easy |

## 7. Per frame

| Property | Meaning | Status |
|---|---|---|
| Ego speed, acceleration, jerk, turn / pitch / roll rate | own motion | Have |
| Points per sensor, number of images | is a sensor missing | Have |
| **Time offset of each sensor to the label** | synchronisation | Tried |
| Points per radar against its normal level | blocked or broken sensor | Easy |
| Ego motion within the radar window (metres, degrees) | how much old points must be corrected | Easy |
| Distance driven since start, history length | model memory not yet filled | Have |
| Camera brightness, glare, dirt | image quality | Later |

## 8. Trial on real data
Two recordings, 20 frames, **237 objects**, 49 s in plain Python. One recording has Gen5 radar and manual labels, the other Gen7 and automatic labels.

**Finding 1: moving objects have about twice as many radar points as we count today.**

| Radar points in the box | Gen5 (61 objects, 7 tracks) | Gen7 (20 objects, 2 tracks) |
|---|---|---|
| counted as today | 2,119 | 1,245 |
| **moved with the object** | **4,260** | **2,834** |
| moved the wrong way (control) | 1,182 | 801 |

Moving = faster than 5 m/s. For standing objects moving changes nothing (1,633 to 1,635 and 11,295 to 11,374), as expected.
- *For the framework:* the current count makes moving objects look poorer than they are. "Few radar points" would then partly mean "it moves". **Store both counts.**
- *For the model:* first support on real data for F-158 (points of moving objects are smeared). It does **not** show that 1v5r suffers: the network receives speed and age and may
  correct this itself.

**Finding 2: the occlusion label cannot be used everywhere.** In the automatically labelled recording it is 0 for all 132 objects, while the measured value says mostly blocked
for 49 of them. With manual labels it is filled (18 objects at 0.99). So occlusion must be measured, not only read.

**Finding 3: radar and track speed agree** to 0.11 m/s (median, 210 objects). Track speed can be used where the label has none.

**Finding 4: evidence falls fast with distance.** Median lidar points under 30 m: 749 and 1,231; beyond 60 m: 8 in both. Gen7 still has 52 radar points beyond 60 m, Gen5 has 0
(different scenes, so no fair comparison of the two radars).

**Finding 5: some labels have no evidence.** 6 of 237 objects have neither a lidar nor a radar point. Cameras not checked.

**Limits:** only 9 moving tracks; the lidar position was assumed (Loomy gives 0, 0, 0); **blocked rays are not verified**: manual label and measurement agree beyond 60 m (10 of 10),
but only for 8 of 20 hidden objects nearer than that; rays without a return are not stored; the stored lidar has one time for all points, so the age of single
lidar points is not available here.

## 9. Order

| Step | Properties | Why |
|---|---|---|
| **1** | radar points moved with the object, scans, radars, age, signal to noise · speed from the track · "seen by" · time offsets | tried, works, most useful for 1v5r |
| **2** | pixel size, own-car mask, lane, direction, turn rate, evidence in the last second | data is there; needed for driving questions |
| **3** | measured occlusion | valuable, but check 20 scenes by eye first |
| **4** | expected points and actual / expected | needs the full test set to learn what is normal |
| **5** | image quality, sun | needs image decoding or the scene stream |

**Not now:** anything without a question that uses it. Each property should answer at least one question of the catalogue (D3a).

## 10. Definitions used in the trial
- *Point moved with the object:* `p - v * dt`, with `dt` = age of the point (negative) and `v` = object speed from the track. Box enlarged by 0.3 m.
- *Track speed:* position before and after in world coordinates, divided by time, then turned into the car's axes. Uses the next frame, so it is a fact for evaluation, never a
  model input.
- *Blocked rays:* rays in the angle range of the box at 30-100 % of its height; share that stops more than 0.5 m in front of it; unknown with fewer than 5 rays.
