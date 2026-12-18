# 0006: The online 1v5r trifocal config is the default setup; the lidar GT config stays supported

- **Status:** accepted (owner, 2026-12-18: "keeping 1v5r as the default set up, keeping in mind that it should support lidar config as well")
- **Changes to the reference:** none.

## Decision
1. **Default config** of every entry point that takes none: `sparse_detection_temporal_1v5r_loomy_trifocal`
   (`gtdebug_capture.DEFAULT_CONFIG`; `run_capture`, `tools/validate` and `config/validation.toml`, Run Control
   `launcher.CONFIGS[0]`, the `commands/` scripts). The mono `sparse_detection_temporal_1v5r_loomy` is selectable in
   Run Control. The lidar GT config (`gtdebug_capture.GT_CONFIG`) is selected explicitly everywhere and is tested
   (`tests/capture/test_default_setup.py`, `tests/validate/test_defaults_file.py`, `tests/backend/test_launcher.py`,
   `tests/backend/test_radar_aware.py` "GtLidarStaysSupported").
2. **GPU validation:** the main config is the 1v5r one; the 1v5r checks (E4, R3, S1 rate, S6) run on it; the lidar parts
   (F-58, GT explain, the largest config of the S6 hardware estimates) run on `--config-gt` / `--checkpoint-gt`.
3. **Lidar-only tools keep GT:** `check_lidar_nan` (F-58), the training probe (`probe/config.py`; training stays GT,
   owner decision 4 of the plan), and `loomy_direct`, which reads the GT 5v5r1l streams only and refuses any other
   config (`export.check_config_name`).
4. **Data for 1v5r:** remote Loomy data, mirrors (`16_mirror_split.sh`) and raw recordings (scene source, decision
   0005). The reference's local GT test data is the offline lidar smoke test.
5. **Model knowledge as data:** capture profile `online_1v5r` (`adapters/capture/profiles.toml`); per-profile recorder
   trigger defaults (`unsupported_birth` counts radar points on 1v5r; provisional, calibrate on the A6000).
6. **Schema 1.5** (optional `manifest.model` fields `fov_metric_ranges_deg`, `label_stream`, `radar_detection_range`)
   so the workbench evaluates per metric FOV sector like the reference (`schemas/README.md`), plus `fov_sector_cameras`
   (sector -> camera ids, the explicit mapping; the reference sector is `fc1`, the capture camera id `camera_fc1_0`).
   New GT (lidar) bundles are `1.5.0` too: they carry `label_stream` (additive); readers accept 1.1-1.5 unchanged.

## Consequences
- A run without `--config_name` is a 1v5r run (no lidar, one camera). GT users pass the config name; nothing else changes.
- Hypotheses and studies that assumed several cameras are camera-count aware (`fov.py`): with one camera, "valid in <= 1
  camera" is no longer every detection.
- Pass 2 (built, off-hardware): `radar_off` what-if and preset filtering by run capabilities, live L2.2 on 1v5r, radar
  proposal hooks (`r.prop.*`, study `qs.radar_proposals`), reference-metric parity (`run_capture --reference-metrics`,
  `manifest.reference_metrics`). Their A6000 checks are listed in roadmap/BACKLOG.md W38.
