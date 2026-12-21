# Catalogue: all metadata available in the code base

**Status:** read from the code and the 2 recordings of the local sample (2026-12-21). "Exists" means a field or table exists, **not** that it is filled for our recordings;
that is step M0 in [STATE_METADATA.md](STATE_METADATA.md). Levels: **R** recording · **S** second · **F** frame · **O** object.

## 1. Overview

| Group | Fields | Level | Reaches 1v5r / GT dataset today |
|---|---|---|---|
| Map and road (section 2) | 50 | R, S | R yes (46 fields), S no |
| Weather, light, time (3) | 6 + 11 | R, S, F | weather and time R yes, rest no |
| Ego motion (4) | 8 | R, S, F | yes |
| Driver and assistance state (5) | ~40 | S | **no**, only in the source table |
| Scenarios: cut-in, lane change, ... (6) | 177 labels | S, O | **no**, behaviour team, Databricks |
| Object labels (7) | 13 | O | yes |
| Recording, vehicle, sensors (8) | ~35 | R | yes |

## 2. Map properties
Recording level gives a list of all values that occurred, second level gives one value per second.
Example values are from the two local recordings or the project's own test data.

**Road type and class**

| Field | Meaning | Example |
|---|---|---|
| `road_type` | type of road | rural, urban, highway, highway_ramp |
| `road_functional_class` | importance of the road, a small number | 3, 4 |
| `is_highway` · `is_rural` · `is_urban` | area type | yes / no |
| `is_ramp` | highway entry or exit | yes / no |
| `is_priority_road` | has right of way | yes / no |
| `is_controlled_access` · `has_limited_access` · `has_public_access` · `is_private` | access | yes / no |

**Special places**

| Field | Meaning |
|---|---|
| `is_tunnel` | tunnel |
| `is_bridge` | bridge |
| `overpass_underpass` | above or below another road (empty in both recordings) |
| `is_roundabout` | roundabout |
| `is_intersection` | intersection |
| `is_railway` | railway crossing |
| `is_parking_area` · `has_on_street_parking` · `is_off_street` | parking |
| `is_building` | building nearby |
| `is_pedestrian` | pedestrian road (see 9) |

**Lanes and layout**

| Field | Meaning | Example |
|---|---|---|
| `road_lane_count` | number of lanes | 1, 2 |
| `lane_widths` | width of each lane in cm | 325, 325, 325 |
| `lane_markings` | marking types | Dashed blocks, Single solid, Long dashed line, Double solid |
| `has_lane_change` | lane change during the recording | yes / no |
| `has_transition_area` | transition area, e.g. lanes begin or end | yes / no |
| `road_divider` | divider | LEGAL, NO DIVIDER |
| `is_one_way` · `is_multi_digitized` | one way; directions mapped as separate roads | yes / no |
| `is_paved` | paved | yes / no |

**Shape, only per second**

| Field | Meaning |
|---|---|
| `road_absolute_curvatures_per_meter` · `road_curve_radiuses_meters` | how sharp the curve is |
| `road_absolute_slopes_degrees` · `road_slope_percentages` | uphill / downhill |

**Signs, lights, speed**

| Field | Meaning | Example |
|---|---|---|
| `road_speed_limit` · `road_speed_unit` | speed limit | 50, 70 · km/h |
| `has_traffic_signal` | traffic light | yes / no |
| `traffic_signs` · `has_traffic_signs` | signs | STEEP HILL DOWNWARDS |
| `has_traffic_signs_row` · `has_traffic_signs_sl` | unclear: the code says "row" and "slanted row"; more likely *right of way* and *speed limit*. Ask | yes / no |

**Location: personal data, not used** (country only if a question needs it):
`geo_city` `geo_street` `geo_state` `geo_country` `geo_iso_country_code_alpha2` `geo_iso_country_code_alpha3` `loc_lat` `loc_lon`

**Full map as geometry:** the streams `map_s` and `map_m` hold road links as GeoJSON per time step. Object detection tasks do not ask for them. Best source for the real
lane of an object, but more work.

## 3. Weather, light, time

| Field | Level | Values seen | Note |
|---|---|---|---|
| `weather.precipitation` | R, S | None | rain and snow possible |
| `weather.sky` | R, S | Overcast, Clear | |
| `weather.atmospheric_condition` | R, S | Clear, NotSet | fog possible |
| `time_of_day` | R, S | Day | dawn, dusk, night possible |
| `sun_altitude` · `sun_azimuth` | S | 16.45, 155.09 (test data) | low sun in the camera |

**Image labels by people** (only recordings labelled for those tasks): `visibility_range` `road_condition` `road_cover` `light_condition` `weather_sky`
`weather_precipitation` `atmospheric_condition` `scene_description` `road_type` `time_of_day` `blockage_condition`. There are also own tasks for fog, road condition, tunnel,
**construction zone** and **camera blockage**.

## 4. Ego motion
`speed` `accel_long` `accel_lat` `yaw_rate` `yaw_angle` `steering_angle` `direction` (Forward, Stop, ...) `odometer`. Per recording as average, minimum, maximum; per second as
one value. Exact motion per frame comes from the odometry stream, which gt_rw already uses. **Unit:** here speed is in km/h, in gt_rw in m/s.

## 5. Driver and assistance state (new)
In the source table `scene_index`, once per second, but **not** passed on by Loomy:

| Group | Fields |
|---|---|
| Assistance | `activation_state` `control_mode` `hands_mode` `aca_control_state` `adas_enabled` `current_maneuver` `target_object_id` |
| Warning to the driver | `escalation_stage` `escalation_reason` |
| Driver action | `brake_pedal_pressed` `accelerator_pedal_position` `steering_wheel_driver_torque` `hands_on_steering_wheel_detected` `turn_indicator_lever` `hazard_light_request_status` |
| Set speed | set, resume, increase, decrease, deactivate, time gap |
| Other | `map_is_available`, number of GPS satellites, software version, tags set during the drive |

**Why this matters for Level 2+:** "assistance active and the driver brakes" marks a possible takeover. Those seconds are the most valuable scenes we have. These fields describe
a driver's behaviour, so ask first whether they may be used for this.

## 6. Scenarios that already exist (new)
The behaviour team computes scenario tables in Databricks. The queries are in `xtorch_common/behavior/dataset/sample_labels_queries.py`, the 177 label names in `constants.py`
(`DataBalancingLabels`).

| Group | Labels (selection) |
|---|---|
| **Own detections, with object id** | `cutin` (with direction), oncoming (with type), `lane_change` (with direction), `stopping`, `drive_off`, curvature in 5 steps |
| Lead car | `has_lead`, `has_slower_lead`, `has_faster_lead`, critical time gap, critical time to collision |
| Closeness | critical proximity, collisions, `nudging`, crossing the boundary |
| Traffic density | number of road users, number moving, average speed |
| Intersections (OpenStreetMap) | number of roads, protected by stop / light / yield, roundabout, motorway link, zebra crossing, lane merge, ramp merge |
| Lights and signs | red / amber / green, stop sign, priority road |
| Speed limit | value, increases, decreases |
| Ego driving | stop and go, reverse, hard braking or jerk, curve radius, distance to lane centre |

**Consequence:** events are not a blank page. FRAMEWORK part P6 should first try to **reuse** these definitions, also so that perception and planning mean the same by "cut-in".

**Limits:** (1) unknown whether *our* recordings are covered; (2) their object ids are probably not our track ids, so match by place and time; (3) if they were computed from
recomputed model output rather than manual labels, trust is lower and they must not judge that same model (table names suggest a recompute, ask); (4) many labels describe
the planner, not the scene.

## 7. Object labels
`label` `source_label` `occlusion` `truncation` `dimensions` position and yaw · `velocity` `acceleration` `yaw_rate` · `brake_light_status` `left_turn_signal_appearance`
`right_turn_signal_appearance` · `has_valid_3d_information` `per_sequence_track_id`

Motion and truncation only in the old label format, lights only in the new one. gt_rw adds about 40 computed facts (points per box, visibility, neighbours, track age, ...).

## 8. Recording, vehicle, sensors
Radar generation (`radar_combined_gen5` / `gen7`), which cameras and lidars exist, vehicle size and wheel base, vehicle software version, `source_fleet`, `usage`, `tasks`,
interval `weight`. Vehicle number and name stay out.

## 9. Do not trust blindly

| Seen | Meaning |
|---|---|
| `is_pedestrian` is "yes" in **both** recordings, one of them rural up to 49 km/h | probably "pedestrians allowed", not "pedestrian zone" |
| One lane, but 3-4 lane widths in the same recording | `road_lane_count` may count one direction only |
| `is_intersection` is only "yes" for one complete 30 s recording | recording level is too coarse, use seconds |
| `atmospheric_condition` = NotSet | filled, but unknown |
| The project's own loader turns a **missing** `is_urban` or `is_intersection` into "no" | breaks our rule "unknown is not no": read the raw field, not this loader |

## 10. First choice for 1v5r

| Priority | Facts | Why |
|---|---|---|
| **1** | weather, time of day, road type, tunnel, intersection, roundabout, speed limit, radar generation | already in the dataset, only to be joined |
| **2** | curvature, sun, everything per second | small change in the dataset list |
| **3** | cut-in, oncoming, lead car | reuse from the behaviour team |
| **4** | takeover seconds | highest value, needs permission first |
