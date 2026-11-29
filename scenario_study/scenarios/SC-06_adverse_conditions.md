# SC-06: Adverse conditions (rain, spray, fog, snow, night, glare, low sun, tunnel transitions)

**Levels:** L2 (system may degrade, but must not produce confident FPs; driver supervises), L3 (ALKS must detect the limit of its ODD and hand over in time; confident FPs in rain/spray at highway speed are not acceptable), L4/L5 (ODD includes the weather by definition; degradation must be graceful and self-aware) · **Capabilities:** CAP-xx for robustness per condition, condition/ODD awareness, calibrated confidence under degradation (IDs in `../01_levels_and_capabilities.md`) · **Setups:** GT, 1v5r

Aliases: `MM/`, `SD/`, `TC/`, `GT/`, `R1/`, `S1/` (= `V5/`), `RT/`, `XC/`, `XT/`, `ADEF/`, `DCA` as in `../../docs/ground_truth/11_findings.md`; `EV/` = `evil/src/evil/config/configs/prototypes/dynamic_objects/`; `AUG/` = `XC/datasets/common/augmenter/`; `AF/` = `SD/autolabel_filter/`. Static reading; **effects are hypotheses**. Per-sensor physics is in `../../docs/sensors/`; this file focuses on what it means for confident FPs and for label quality.

---

## 1. Scenario and requirements

| Condition | What changes on the road | Main FP risk | Main FN/quality risk |
|---|---|---|---|
| Rain (light/heavy) | wet road (specular), water film, drops on lenses/windshield, spray from vehicles | lidar spray FPs and elongated rear boxes; camera wet-road reflections; radar clutter slight | far-range lidar loss; camera blur; label noise |
| Road spray (wet highway behind trucks) | dense water cloud 0.3-2 m high, several metres behind wheels | **classic lidar FP**; camera haze | occluded vehicles inside spray |
| Fog | backscatter shell near the sensor; range and contrast drop | lidar near-range shell clutter | camera and lidar range collapse; radar becomes primary |
| Snow / blowing snow | falling flakes, plumes behind vehicles, snow on sensors, white-out | lidar random near-range points and plumes | radar blockage by snow on the fascia; camera low contrast; label noise |
| Night | low light, headlight glare, LED flicker | camera headlight/reflection FPs; lidar blooming from retro-reflectors illuminated | camera FNs for unlit objects, pedestrians |
| Glare / low sun / dusk / dawn | saturation, lens flare, long shadows | camera flare or shadow FPs | camera blind sector |
| Tunnel entry/exit | exposure transients over several frames, dense radar static walls | radar multipath (SC-04), camera transients | camera dark/bright frames |

**Level expectations** (working proposals):

| Level | Expectation | KPI |
|---|---|---|
| L2 | Precision at the operating point not lower than in dry daylight; recall may drop if the driver is informed | Δprecision (adverse − dry) ≥ −0.01 for confident boxes; FP rate per 1000 km per condition |
| L3 | Within the declared ODD: recall and precision within a defined margin of nominal; outside: detect the condition and request take-over with lead time (R157 requires ODD monitoring) | per-condition precision/recall; condition-detection latency; calibrated score (ECE) per condition |
| L4/L5 | Nominal KPIs inside the ODD; self-estimated per-sensor reliability | per-condition KPIs; sensor-reliability estimate vs measured |

Frameworks: ISO 21448:2022 SOTIF (environmental triggering conditions, known/unknown hazardous scenarios), UNECE R157 (ODD boundaries, weather), SAE J3016 (2021) ODD definition, ISO 34503:2023 (ODD taxonomy: weather, illumination, particulates).

## 2. Physics and sensors

| Condition | Camera | Lidar (GT) | Radar (1v5r) |
|---|---|---|---|
| Rain | blur from drops (windshield FC1 has wipers; TV fisheyes do not, inference), wet-road mirror images below vehicles, lower contrast (`../../docs/sensors/camera.md` §1.7) | sparse random near-range points; wet road gives missing ground and mirrored points below the road; 905 nm less affected than 1550 nm (`lidar.md` §1, §3.3) | small attenuation at 77 GHz over 100-200 m; water film on the radome attenuates; rain clutter weak, low RCS, random v_r (`radar.md` §3.7) |
| Spray | haze, local contrast loss | **dense cloud behind wheels, 0.3-2 m high**, can be classified as obstacle or lengthen boxes (`lidar.md` §3.3) | mostly transparent |
| Fog | contrast loss, range collapse | backscatter shell within a few metres; max range and intensity drop (Bijelic et al., CVPR 2020 "Seeing Through Fog") | largely unaffected; becomes the only long-range sensor |
| Snow | low contrast, white-out, snow on lenses | random near-range points, plumes; snow on the sensor window (Charron et al. CRV 2018; Hahner et al. CVPR 2022) | snow/ice on the bumper fascia can block or detune the sensor (sensor-specific blockage detection exists in production radars; not in our inputs) |
| Night | noise, motion blur from long exposure, headlight glare and blooming, LED flicker (`camera.md` §1.1-1.2) | unaffected by light; retro-reflectors more often illuminated is irrelevant (active sensor), blooming unchanged | unaffected |
| Glare / low sun | saturation, flare ghosts, black shadows | sunlight can raise the noise floor of some lidars (inference) | unaffected |

Consequences for the two setups:
- **GT** relies on cameras + lidar: both degrade together in rain/snow/fog, and nothing in the inputs is weather-immune. Labels made by GT under adverse conditions are therefore the least reliable, and they are the labels the online model learns adverse conditions from.
- **1v5r** has the weather-robust sensor (radar) but only one camera; in fog/night the camera's contribution falls, and the fixed sum (F-12) cannot re-weight towards radar explicitly; the model must learn it from data frequency.

## 3. How the current models handle it (code-grounded)

### GT (5 cameras + reference lidar, offline)

- **No weather-aware input or augmentation.** No lidar weather simulation or tag features; the library's `AUG/global_noise_in_air.py` targets **radar** points ("reduces its RCS", `:174`), and none of the point augmenters is configured for GT (`../../docs/sensors/lidar.md` §5). Camera photometric augmentations exist (`AUG/image_augmentation.py:74-204`: ColorJitter p 0.2, GaussianBlur p 0.2, RandomGrayscale p 0.1) but no multimodal config uses them (grep: no `ColorJitterAugmentation` reference under `MM/`); `train_transforms=[]` in the release base (`RT/model.py:556`, also `R1/:444`).
- **Intensity:** fixed [0, 255] scaling (`XT/.../pointpillars_voxelizer.py:23`); wet asphalt and dirt shift intensity; `zero_out_intensity` only in the Innoviz variant (`GT/model.py:822`, F-08).
- **Fusion:** fixed sum over 7 maps (F-12); no per-frame sensor reliability input. A degraded camera contributes degraded features with the same weight as a clean one.
- **Label quality:** the GT dataset is 5% manual, 95% auto labels (`../../docs/design_study/1v5r/README.md` §3.3). The ghost list (`AF/sign_bridge_ghosts_in_training.json`) shows that confident autolabel FPs occur across conditions: of 2,354 listed sequences, precipitation Rain 219, HeavyRain 173, Snow 99, HeavySnow 72 (24% non-dry in total), Night 427 (18%), Dusk/Dawn 166 (7%), `atmospheric_condition` RoadSpray 96, Fog 30. Without dataset base rates this does not show over-representation; it shows that the weather metadata exists per sequence and can be used for stratification.
- **Evaluation:** the GT evil config has only `alliance` and `alliance_manual_labels` subsets, no weather or time-of-day strata (`EV/offline_ground_truth.yml:98-118`; selected via `evil_config_selection_name="ground_truth"`, `GT/model.py:290`; `MM/configs/evaluate.py:148-150`). **GT label quality in bad weather is not measured by the standard evaluation.**
- **Caveat F-58:** if lidar contributes nothing, GT is camera-only, i.e. it is most fragile exactly in night/glare/rain, and lidar weather artefacts are irrelevant today.

### 1v5r (1 camera + 5 radars, online)

- **Inputs:** radar `v_r_og`, RCS, `delta_t`; no SNR (F-60), so rain clutter (low SNR, random v_r) is not separable by reliability; no radar blockage/health flag (not in these PCDs, inference).
- **No augmentation** (`R1/:443-444`: `common_transforms=[]`, `train_transforms=[]`, affine augmentation commented out); radar `global_noise_in_air` available, unused.
- **Modality dropout drops radar only** (`R1/:356`): the model is trained for "camera without radar", never for "radar with a degraded camera", which is the realistic adverse-weather/night mode (camera degrades first). See SC-07.
- **Evaluation:** `alliance_sequential` → `EV/offline_multimodal.yml` (`MM/configs/evaluate.py:144-146`), which does have `time_of_day_day/night`, `road_type_*`, country and `weather_dry/rain/snow` subsets (`EV/offline_multimodal.yml:122-212,310-316`). But:
  - `weather_dry` selects `weather_precipitations: "Dry"` (`:196-200`), while the precipitation values present in the label metadata are `None`, `Rain`, `HeavyRain`, `Snow`, `HeavySnow` (observed in the ghost-list metadata), and "Dry" is documented as a **road condition** value (`evil/src/evil/components/common/data/metadata.py:70`). The dry baseline subset is probably empty (candidate SC06-C1).
  - `weather_snow` selects only `"Snow"` (`:202-206`), missing `HeavySnow`; there is no fog, spray, dusk/dawn or glare subset (candidate SC06-C2).
  - The scenario-specific evaluator strips weather/time-of-day subsets for focused datasets on purpose (`MM/evaluate_scenario_specific_datasets.py:83-97`).
- **Weighted loss:** `use_weighted_loss` creates a `fence_scenes` group with empty `split_hashes` (`S1/:221-228`, CF-R-6); the mechanism (`MM/utils/sample_weights.py:22-35`, weight by split-hash prefix) could up-weight adverse-condition sequences but is not used for that.

## 4. Expected behaviour today (hypotheses)

| ID | Symptom | Setup | Mechanism | Severity | Confidence |
|---|---|---|---|---|---|
| H6-1 | Spray FPs and elongated rear boxes behind trucks on wet highways | GT (if lidar is active, F-58) → propagated into 1v5r labels | spray points summed into lidar samples; no weather tag; no augmentation | L3/L4 high (label noise trains online FPs or rear-length errors) | Low-medium |
| H6-2 | **Lower precision at night** from headlight reflections on wet roads and glare | GT (camera-dominated if F-58 holds) and 1v5r (in FOV) | camera features with fixed weight; no exposure-aware augmentation | L2 medium, L3 high | Medium (camera-only behaviour typical in literature) |
| H6-3 | Calibration drift: scores stay high when evidence quality drops (confident FPs and confident mislocalisation in fog/rain) | both | no sensor-reliability input; quality head off (DC-F-15); focal loss calibrated on mostly clear-weather data | L3/L4 high (ODD monitoring cannot rely on scores) | Medium |
| H6-4 | 1v5r degrades unevenly: camera-sector FPs/FNs rise at night/fog while the radar-only sector is stable | 1v5r | camera is the weather-sensitive part, radar the robust part; fixed sum | L3 medium | Medium; testable with sector metrics |
| H6-5 | Adverse-weather label noise in the 95% autolabels (missed objects in spray/snow, phantom objects at night) | GT as labeller | GT is camera+lidar, both weather-sensitive; no weather-stratified QA | All levels (affects every online model trained on these labels) | Medium |
| H6-6 | KPI blind spot: dry-vs-rain comparison silently wrong (dry subset empty) | 1v5r eval | SC06-C1 | process risk | Medium (needs one evil run to confirm) |
| H6-7 | Rain clutter in radar seeds radar queries at low threshold (0.01) | 1v5r | no SNR; radar queries positional only | low-medium | Low |
| H6-8 | Tunnel exits: camera transients for several frames plus radar wall multipath; FP burst persisted by memory | both | FP-2 persistence; no exposure feature | L3 medium | Low |

## 5. Observing it in the workbench

- **Available:** FP/FN Investigation (tab 3) with sensor contribution shares; Run comparison (tab 9) for before/after on the same adverse frames; Detection explorer (tab 2) for camera overlays. Frames have to be selected outside the workbench (no metadata filter in the UI was found in `../../features/`).
- **Missing:**
  - Scene metadata (precipitation, atmospheric condition, time of day, sky, road type) in the capture manifest and as a filter: the fields exist in the label metadata (as seen in the ghost list) and in evil (`evil/src/evil/components/common/data/env_metadata.py:14-54`).
  - Sensor-explorer statistics that act as weather proxies (`../../docs/architecture/SENSOR_EXPLORER_DESIGN.md`): near-range lidar points outside GT boxes and isolated-point fraction, 99th-percentile lidar range, intensity-vs-range drift (`lidar.md` §3.3 checks); camera luminance/saturation/black fraction and blur metric (`camera.md` checks C1, C2); radar point count per sensor over time (`radar.md` R10).
  - Per-condition calibration plots (needs per-detection TP/FP, F-55, available via the workbench matcher).

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Verify F-58 | decides whether GT has a weather-robust-ish geometric sensor at all | - | S | - | F-58 |
| **Stratified evaluation per condition** | add time/precipitation/atmospheric (incl. RoadSpray, Fog) and Dusk/Dawn subsets to `offline_ground_truth.yml`; label QA (manual vs auto) per condition | fix `weather_dry` ("None"), include `HeavySnow`, add fog/spray/dusk-dawn | S | makes every other row measurable | SC06-C1, SC06-C2 |
| **Weather-stratified GT label QA** | compare auto vs manual labels on `alliance_manual_labels` per condition; reuse the OWLv2/CLIP data-quality filter (`MM/scripts/dyo/filter_data_quality/`) for frame flags and CLIP weather labels where metadata is missing | consumes cleaned labels | M | quantifies H6-5; feeds label weighting | P2-7 |
| Label weighting / ignore by condition | down-weight or ignore autolabels in heavy rain/snow/spray unless manually verified or multi-sensor consistent | same labels | S | less adverse-weather label noise in training | `MM/utils/sample_weights.py`; P2-7 |
| Data distribution | measure the share of each condition in train/val (Loomy metadata); up-weight rare conditions by split hash | same | S | better adverse-condition coverage without new data | sample-weight mechanism, CF-R-6 |
| **Augmentation: camera** | enable existing ColorJitter/GaussianBlur/Grayscale; add exposure-transient, glare/flare, raindrop and blockage masks | same (QNN-neutral, training only) | S-M | robustness at night/glare; fewer camera FPs in degraded images | `AUG/image_augmentation.py`; `camera.md` §1.1, §1.7 |
| **Augmentation: lidar** | physics-based fog (Hahner et al. ICCV 2021), snowfall (Hahner et al. CVPR 2022), spray injection behind vehicles **without** GT boxes; intensity dropout | - | M | fewer spray/snow FPs; robust labels | I-29, I-19 |
| Augmentation: radar | `global_noise_in_air` (exists), per-scan dropout, attenuation by range | same | S | robust to rain clutter and radome attenuation | I-16 |
| Lidar artefact tags | DROR isolation flag, near-range noise density as a per-frame weather embedding | - | S-M | model can down-weight lidar in bad weather | `lidar.md` §3.3 |
| **Per-sensor reliability and learned weighting** | softmax weights; reliability inputs (luminance stats, near-range noise density, blockage head output) | ReLU6 gating (`avoid_softmax`) with a camera-quality input | M | camera down-weighted at night/fog, radar up-weighted | F-12, DC-F-06, I-22 |
| Calibrated scores per condition | quality head on (DC-F-15), varifocal/IoU-aware targets (P2-1) | same | M | scores usable for ODD monitoring | DC-F-15, P2-1 |
| Use radar in GT for weather robustness | `_5v5r1l` with radar head on (radar queries) as fog/night fallback | - | M | GT recall in fog; cross-check of lidar/camera labels | DC-R-03 |
| Condition-aware temporal smoothing | offline: bidirectional confirmation suppresses single-frame spray/snow FPs | online: existence probability with condition-dependent P_D | M | fewer persistent FPs | I-11, I-12 |

## 7. Experiments

**Data selection.** Loomy label metadata per sequence: `precipitation ∈ {None, Rain, HeavyRain, Snow, HeavySnow}`, `atmospheric_condition ∈ {Clear, Fog, RoadSpray, …}`, `time_of_day ∈ {Day, Night, Dusk, Dawn}`, `sky`, `road_type` (value sets observed in the ghost-list metadata). Combine with evil `metadata_provider: "GT"` selectors. For conditions without metadata (glare, tunnel), use camera luminance/saturation statistics.

**Metrics.** Per condition: precision at the GT-model F1 threshold fixed from dry daylight (do **not** re-optimise per subset, otherwise degradation hides in a different threshold), confident-FP rate per frame and per km, recall by range bin, ECE of scores, FP-track lifetime. For GT as labeller: auto-vs-manual agreement per condition.

**Ablations.**
- C1: camera augmentation on/off (both setups), evaluated on night and rain subsets.
- C2 (GT): lidar weather augmentation + spray injection without GT, on RoadSpray/Rain highway sequences: FP rate and LargeVehicle length error.
- C3 (1v5r): `compute_weights` gating with a camera-quality input vs fixed sum on night/fog; per sector.
- C4: label weighting by condition (down-weight heavy rain/snow autolabels) vs none.
- C5 (eval sanity): count frames per evil subset; `weather_dry` should be the largest subset.

**Acceptance (proposal).** For every condition inside the declared ODD: confident-FP rate ≤ 1.5x dry daylight at the fixed threshold; ECE ≤ 0.05 per condition; `weather_dry` non-empty and dominant.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-162 (SC06-C1) | EVAL | The 1v5r evil subset `weather_dry` selects `weather_precipitations: "Dry"`, but precipitation labels use `None` / `Rain` / `HeavyRain` / `Snow` / `HeavySnow`; "Dry" is a road-condition value. The dry baseline is probably empty, so dry-vs-rain comparisons in the combined metrics are invalid. | `EV/offline_multimodal.yml:196-200`; `evil/src/evil/components/common/data/metadata.py:70`; values observed in `AF/sign_bridge_ghosts_in_training.json` metadata | Hypothesis (confirm by counting frames per subset in one evil run) |
| F-161 (SC06-C2) | EVAL | `weather_snow` misses `HeavySnow`; no subsets for fog, road spray, dusk/dawn or glare in either DYO config; the GT config (`offline_ground_truth.yml`) has no condition strata at all, so GT label quality under adverse conditions is never reported. | `EV/offline_multimodal.yml:122-135,202-212`; `EV/offline_ground_truth.yml:98-118` | Confirmed (by reading) |
| F-163 (SC06-C3) | CFG | Camera photometric augmentations (ColorJitter, GaussianBlur, RandomGrayscale) exist in the shared augmenter library but are not used by GT or 1v5r; all point-cloud augmenters are also unused (`train_transforms=[]`). | `AUG/image_augmentation.py:74-204`; `RT/model.py:555-556`; `R1/:443-444` | Confirmed (by grep) |
| F-164 (SC06-C4) | ARCH | Neither setup has a per-frame or per-sensor reliability input (weather, exposure, blockage), and aggregation is a fixed sum, so the model cannot condition sensor trust on conditions except implicitly through feature statistics. A blockage task exists in the repository (`blockage_loomy`, `MM/configs/config_collection.py:421`) but its output is not an input to sparse detection. | `TC/:338,431`; `DCA:603-610`; `MM/configs/config_collection.py:18-19,421` | Confirmed (by reading) |
