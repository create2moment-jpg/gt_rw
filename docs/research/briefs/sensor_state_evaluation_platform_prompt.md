# Owner brief: Sensor State & Evaluation Intelligence Platform

**Source:** the owner's PDF "Prompt: Sensor State & Evaluation Intelligence Platform", provided 2026-11-29. This is a faithful structured transcription for use by agents and assistants.

## 1. Objective
A modular, production-quality evaluation platform that turns a dataset into a **versioned, queryable evidence layer**. Characterise sensor, scene, object and temporal state once; persist model predictions and matching results; allow metrics, failure analysis and forensic queries without reprocessing raw data.

**Primary principle:** do not build another metric calculator. Build an evaluation data platform that can answer **why** a model succeeds or fails.

## 2. Core architecture
RAW DATA → Sensor/Scene State + GT/Object/Track State → Model Predictions → Matching/Association → Canonical Evaluation Records → Context Enrichment → Forensic Analysis.

Keep dataset-derived state independent of model-specific evaluation. Analysis depends on stable interfaces, not on a storage technology.

## 3. Required domain artifacts
| Artifact | Responsibility |
|---|---|
| scene_state | Scene characteristics, environment, ego-motion context, density, reusable scene attributes |
| frame_state | Timestamp, sampling frequency, delta-t, sensor characteristics, camera/LiDAR state, frame quality indicators |
| object_state | GT geometry, class, distance, motion, visibility, occlusion, sensor evidence |
| track_state | Temporal history, track age, visibility, gaps, occlusion episodes, recovery, motion history |
| prediction | Structured model outputs, retained (not discarded after metrics) |
| match | Versioned GT-to-prediction matching/association: strategy, threshold/cost, status |
| evaluation_record | Canonical comparison: TP/FP/FN, localisation, velocity, orientation, association and tracking errors |

## 4. Sensor state
Store **raw measurable quantities**; derive buckets and cohorts at query time.

| Area | Quantities |
|---|---|
| Ego motion | Speed, acceleration, yaw/pitch/roll rate, lateral acceleration, jerk |
| Camera | Visibility, image position, truncation/occlusion, blur, exposure/saturation, temporal visibility, coverage |
| LiDAR | Points in GT box, points in predicted box, nearby points, density, range, vertical/angular coverage |
| Temporal | `sampling_frequency_hz`, `frame_interval_s`, `temporal_window_frames`, `temporal_window_seconds`, `track_age_seconds`, `observation_gap_seconds` |
| Scene | Object density, road/intersection, parked vehicles, traffic complexity, weather/lighting metadata |

## 5. Object and track state
- **Example question:** "How does the model perform on passenger cars beyond 30 m with more than five LiDAR points?"
- **Continuous values:** keep `distance_m`, `lidar_points_in_gt_box`, `object_speed_m_s`, `occlusion_fraction` as continuous values.
- **Tracking:** analyse trajectories, not independent frames: long occlusion, track survival, fragmentation, ID switches, post-occlusion recovery.

## 6. Predictions and matching
- **Predictions:** persist structured predictions for every model.
- **Matching:** run GT-to-prediction matching once per evaluation configuration and persist it. Matching is **versioned**: different association rules, thresholds or costs give different versions. Store more than a boolean.
- **Tracking:** distinguish frame-level detection matching from temporal track association.

## 7. Context enrichment
- **Join context after base evaluation:** base evaluation answers "what happened"; enrichment answers "under what conditions".
- **Example:** an FP can be enriched with ego yaw rate, LiDAR evidence, nearby GT count, camera visibility, density, track age, confidence trajectory and temporal persistence.
- **Materialisation:** precompute expensive reusable state; perform joins and cohort predicates dynamically.

## 8. FP forensics (required)
- **Categories:** instantaneous FPs, persistent FPs, ghost tracks, duplicate predictions.
- **Concentrations:** find them automatically by class, distance, LiDAR evidence, ego motion, camera visibility, occlusion, confidence, track lifetime, sensor disagreement and temporal sampling.
- **Representative cases:** highest-confidence FP, longest-lived FP, high-sensor-evidence FP, high-ego-motion FP, model-regression FP, plus success and boundary cases.
- **Visual inspection:** camera, LiDAR/BEV, GT, predictions and temporal history.

## 9. Query-first evaluation
SQL/DataFrame-like querying over state and evaluation artifacts, e.g.

```sql
SELECT * FROM object_state
WHERE class = 'passenger_car' AND lidar_points_in_gt_box > 5 AND distance_m > 30 AND ego_yaw_rate_deg_s > 15;
```

Then join evaluation records for recall, FP rate, localisation error and tracking continuity on exactly that population.

## 10. Dataset versioning and pipeline
- **Same pipeline for every dataset:** every dataset (test, validation, smoke, experimental) passes the same registration and state-materialisation pipeline.
- **Immutable versions:** each dataset version has a manifest with source/version, selection definition, sampling definition, GT version, state-extractor version and schema version.
- **Storage split:** code and config in Git; large data and derived Parquet in a data store.
- **Physical vs logical:** support physical datasets and logical datasets/cohorts. A cohort is a **query over an immutable physical dataset**, not a copy.

## 11. Storage and scalability
- **Start local:** Parquet + DuckDB + PyArrow/Polars.
- **Interfaces:** hide storage behind `SensorStateStore`, `ObjectStateStore`, `PredictionStore`, `EvaluationStore`, so it can later move to Azure, or to Delta/Databricks/Spark if justified.
- **Scale:** about 48,000 frames, comfortable on a workstation.

## 12. Reproducibility and caching
- **Traceability:** every artifact traces to dataset_version, sensor_state_version, object_state_version, model_version, prediction_version, matching configuration and evaluator version.
- **Caching:** content/version-based cache keys. Re-running an analysis never re-runs inference or matching; recompute only when an upstream immutable dependency changes.

## 13. Engineering requirements
- **Code quality:** Python 3.10+, strongly typed, modular, SOLID. Clear domain interfaces for extraction, storage, evaluation, analysis and visualisation.
- **Robustness:** validation, error handling, logging, deterministic behaviour. Schema contracts and explicit versioning for every artifact.
- **Tests:** unit, integration and end-to-end, on a tiny deterministic fixture dataset.
- **Automation:** CLI/API ready for CI and Azure ML. No hard-coded paths, thresholds or environment assumptions. Dry-run/validation mode. Provenance and lineage for every derived artifact.

## 14. Suggested structure
`domain/ dataset/ extraction/ storage/ predictions/ matching/ evaluation/ enrichment/ analysis/ visualization/ registry/ cli/ tests/`.

Interfaces: `DatasetAdapter`, `StateExtractor`, `SensorStateStore`, `PredictionStore`, `MatchingEngine`, `EvaluationEngine`, `QueryEngine`, `CohortDefinition`.

## 15. Definition of done
- **Datasets:** register a dataset and materialise it automatically into sensor/object/track/scene state.
- **Predictions and matching:** predictions are persisted; matching runs once and is persisted with provenance.
- **One source of truth:** headline metrics and diagnostics come from the same canonical artifacts.
- **Querying:** arbitrary object populations can be queried without rerunning inference.
- **FP analysis:** FPs are clustered by context and temporal behaviour, and representative forensic cases can be visualised.
- **Comparison:** two model versions can be compared on exactly the same object/track populations.
- **Reproducibility:** results are reproducible through dataset and evaluator versions.
- **Portability:** local storage can move to shared Azure without changing domain or analysis logic.

## 16. Final design principle
Build the evaluation substrate before more sophisticated model-improvement automation. Make the evidence behind every metric queryable. The target is not "the model scores 0.92" but "we can explain which objects, scenes, sensor conditions and temporal states caused the score, and compare that evidence across models and datasets".
