# 07 Radar field check: what the unloaded fields say (2026-12-22)

First look at the radar fields the 1v5r model does not load, on real data. Reproduce with
[scripts/radar_field_check.py](scripts/radar_field_check.py) (read-only, CPU, prints aggregates only).

**Data and limits.** The two recordings shipped with the project's Loomy test data: one Gen5, one Gen7, 10 frames each. Both drive
almost straight. The newest scan of each radar is used. Two recordings show *that* an effect exists, not how large it is in the fleet.
**No model was run**: nothing here says that the model suffers or would improve.

## Results

| # | Question | Answer on this data | Consequence |
|---|---|---|---|
| 1 | Are the fields in the Loomy PCDs? | Yes, no NaN: raw `radial_velocity`, SNR, azimuth / elevation / distance-velocity quality; the Doppler interval on Gen7 only | A **loader** change is enough on datasets that carry them; no new dataset needed for a first test |
| 2 | Does the 100k point cap lose data (F-59)? | Gen7: 9 of 10 frames are over the cap (up to 118,862). All cut points come from the two **side** radars (ids 187, 188) | Those are not in the 5R set (inference: front + 4 corners), so 1v5r lost nothing **here**. It depends on the storage order. Filter to 5R before the cap |
| 3 | From where is the velocity measured? | `v_over_ground - v_raw` fits the line of sight **from each radar** (residual 0.01-0.10 m/s within 15 m). From the vehicle origin the residual is 0.15-1.3 m/s | The over-ground speed is still **radial, seen from the radar**, not a vehicle-frame velocity. The model gets only the range from the vehicle origin and no radar id |
| 4 | Does azimuth quality mean anything? | Yes, **higher is better**. Estimated angle error from the lowest to the highest bin: Gen5 1.3° to 0.5°, Gen7 3.6-6.3° to 0.8° (range: speed cut 1.0 or 2.5 m/s) | Best candidate feature |
| 5 | Is it just range or SNR in disguise? | No: low quality is worse than high quality in every range bin, every SNR bin and every one of the 5 radars, in both recordings | It adds information the model cannot derive |
| 6 | Does SNR do the same? | Gen5: no (0.7° for low and high SNR). Gen7: yes (2.1° to 1.0°) | SNR alone is not a substitute; meaning differs per generation |
| 7 | Distance-velocity quality | Gen5: 81 % of the points at the top of the scale, no effect on angle. Gen7: some effect (2.1° to 1.2°) | Second choice, Gen7 |
| 8 | Height | Half of the points lie between about -1 and 4 m; 2 % (Gen5) and 7 % (Gen7) beyond the ±15 m scaling | The useful band uses about 1/6 of the input range (F-97) |

## Why the angle matters: standing things seem to move

Compensation adds the ego motion along the measured direction. If the direction is wrong by *e*, a standing point keeps a false speed of
about `v_ego · sin(azimuth) · e`. At 14 m/s to the side, 4° give **1.0 m/s: walking speed** (derivation).

Gen7, points outside all labels, seen well off the driving direction: 31-52 % of the slow points in the lowest azimuth-quality bin
report more than 0.5 m/s, against 2 % in the highest.

This is a **candidate mechanism for MI-03 / MI-04** (vegetation as a walking pedestrian). It is not shown yet that those false
positives sit on low-quality points: that is card R3 of the backlog item.

## How the angle error was estimated

For points outside every labelled box (+1 m), with a side component of the ego speed above 4 m/s, the robust spread of
`v_over_ground / (v_ego · |sin(azimuth)|)` is read as an angle error. Limits:

- Unlabelled moving objects and mirror points can enter, more so at low quality. The speed cut limits that but also cuts real large errors,
  so Gen7 low bins are given as a range.
- Points of one frame are not independent; there is one recording per generation, so Gen5 and Gen7 must not be compared with each other.
- The official meaning of our quality fields (0..255) is still unconfirmed; public radar interfaces describe such a field as a trust score (below).

## What the literature says (searched 2026-12-22)

| Source | What it shows | For us |
|---|---|---|
| [NVIDIA radar interface](https://developer.nvidia.com/docs/drive/drive-os/7.2.5/public/drive-os-linux-sdk-api-ref-ea/structdwRadarDetectionQuality.html) | Azimuth, elevation, range and Doppler quality per detection, 0..100. High = fits the signal model. Low = a large error is more likely, not certain | Same behaviour as our fields: a **trust score, not an error in degrees**. That our fields mean the same is an inference |
| [Bosch Engineering driver](https://github.com/bosch-engineering/off_highway_sensor_drivers) (off-highway radar) | Separate fields for the angle **variance** and the **probability of a correct angle model**, plus SNR | Another Bosch product, not ours. Ask whether a variance also exists for ours |
| [RadarPillars](https://arxiv.org/html/2408.05020v1) (View-of-Delft) | Compensated speed split into x and y parts along the viewing direction: 39.5 to 43.3 mAP. Without compensated speed: 32.3 | Best published support for **direction from the radar**. They have one radar; we have five, so the direction must be per radar |
| [Simple-BEV](https://arxiv.org/html/2206.07959) (nuScenes) | Radar outlier filter switched off: 53.7 to 55.7 IoU. All radar fields instead of position only: 55.0 to 55.7 | Supports "feature, not filter" |
| [RCBEV](https://arxiv.org/pdf/2208.12079) (nuScenes) | Uses the radar's own position and speed uncertainty as the width of its radar heatmap | A second way to use quality: spread a doubtful point sideways. Its gain is not reported alone |
| [Tackling clutter](https://arxiv.org/html/2303.09530) (RadarScenes) | Clutter that seems to move (0.5 m/s or more): 5.6 % of detections. Really moving objects: 3.4 % | False motion is a known, common radar problem |
| [Histogram paper](https://arxiv.org/pdf/2303.02975) | States that the azimuth gets noisy at low SNR | Matches our Gen7, not our Gen5 |

**Gap:** no paper was found that measures the gain from an azimuth-quality input alone. This is a targeted search, not a full review. The gains above
come from other data and models and do not transfer as numbers.

## Value ranges (5R radars, all scans, 10 frames per recording)

| Field | Gen5: 5 % / median / 95 % | Gen7: 5 % / median / 95 % | Note |
|---|---|---|---|
| azimuth quality | 24 / 191 / 255 | 0 / 148 / 240 | Gen7 has 101 distinct values: a 0..100 scale stretched to 0..255 (inference) |
| elevation quality | 6 / 131 / 255 | 186 / 250 / 255 | Gen7 nearly always high |
| distance-velocity quality | 81 / 255 / 255 | 26 / 171 / 255 | Gen5: 81 % at the maximum, little information |
| SNR | 8.9 / 17.2 / 30.1 | 6.6 / 10.6 / 23.6 | Gen5 stops at 31; 4 % sit there |
| RCS (dBsm) | -22.8 / -10.4 / 1.2 | -22.5 / 0.5 / 15.5 | up to about 54; the model scales to 35.2 |

The two generations use the scales differently: **scale each field per generation**, or the model learns the generation instead.

## Which fields to add, and how

| Order | Field | How to give it to the model | Do not |
|---|---|---|---|
| 1 | direction from the radar | over-ground speed split into x and y along the bearing from **that** radar (needs mounting positions from calibration). Best published support | use the direction from the vehicle origin |
| 2 | azimuth quality | scaled 0..1, one extra point feature; per generation. Best support in our own data | filter hard: weak real objects also have low quality |
| 3 | SNR | clipped, scaled per generation | expect gains on Gen5 from angle |
| 4 | distance-velocity quality, elevation quality | after F-97 is fixed | add all at once |
| check only | raw radial velocity, Doppler interval | data checks | feed raw speed: it mostly repeats ego speed |

An added field that is NaN in an old dataset would delete the whole point (`RPV/`: any NaN drops the point), so missing values need a
fixed neutral value.
