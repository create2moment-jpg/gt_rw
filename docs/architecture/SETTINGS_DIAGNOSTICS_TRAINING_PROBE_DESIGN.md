# Settings (W25), diagnostics (W26) and the training probe (W27)

Owner requests 2026-11-30: one place to configure every tool parameter; a basic live diagnosis panel; and a way to
"see the learning process" during (huge) training runs.

## W25 Settings

**Principle:** every tunable parameter is declared once in a settings registry and edited in one Settings tab.
No hidden constants, no scattered config files.

- **Registry:** each module declares its settings: `key` (e.g. `player.lidar.max_points`), type, default, range or
  choices, unit, description, scope (`user` or `run`), `apply` (live | reload | restart), owner module. Backend
  settings are declared in Python; frontend-only settings are declared in JS and merged into the same schema.
- **Storage:** a user settings file at `$XDG_CONFIG_HOME/gt_workbench/settings.toml` (Windows:
  `%APPDATA%\gt_workbench`). The precedence chain is: defaults < `config/*.toml` (repo, shared defaults) <
  user file < env `GTWB_<KEY>` < per-run overrides. The UI shows which layer set each value.
- **Groups:**
  - **Appearance:** theme, density, colour palettes, units.
  - **Plot and performance:**
    - max lidar/radar points drawn
    - decimation strategy (uniform / range-stratified / keep-in-boxes)
    - point size, colour field, filters (range, height, intensity, ROI, sensors, field predicates)
    - BEV range
    - frames prefetched
  - **Camera:** native vs rectified-to-pinhole view (reprojects the deformed-cylinder / cylinder images to a
    virtual pinhole using the calibration, so straight lines look straight), FOV and resolution of the virtual
    camera, overlay toggles.
  - **Evaluation:** score threshold, match distance, classes, ignore handling.
  - **Local AI:** base URL (localhost only unless `allow_remote`), model, timeouts, context budget, temperature.
  - **Resources:** RAM and disk budgets, cache root, min free disk, prefetch.
  - **Capture defaults** (as documentation of the CLI).
  - **Advanced:** debug logging, perf overlay.
- **API:** `/api/settings` schema/values GET and PUT, with validation; `reset` per key, per group or all;
  export/import JSON.
- **UI:** Settings tab with search, groups, "modified" badges, per-key reset and an apply-mode hint.

## W26 Diagnostics (live health panel)

- **Checks**, each OK / WARN / FAIL with details and a fix hint:
  - **Backend:** up, version, Python, numpy present.
  - **Extensions:** each one loaded, or its import error.
  - **Run store:** runs found, manifests valid, missing files, schema versions, capture levels, capabilities.
  - **Real data:** camera calibration present and projection sanity on one frame; NaN or degenerate fields (F-58);
    ego motion present; GT present.
  - **Resources:** RAM and disk budget headroom, cache root writable, evictions per minute.
  - **Performance:** route latency p50/p95 (last N requests), slowest routes, frame-switch timing from the client.
  - **Frontend:** JS errors and unhandled rejections captured since load, failed requests, WebGL availability.
  - **Integrations:** local AI endpoint reachable, integrity guard status (reference unchanged), git state,
    a running capture and its progress.
- **Self-test:** one button runs a quick smoke test (load a frame of each run, project one point, query the
  evidence store) and reports timing.
- **Export:** a diagnostics bundle as JSON with no data content, to attach to a bug report.
- **Surfacing:** the Diagnostics tab, plus a status dot in the header that turns amber or red when a check fails.

## W27 Training probe: seeing the learning process

**Recording every training step is too much**: thousands of steps × multi-GPU × full tensors, and it would slow
training. What is effective and cheap:

1. **Probe set:** a fixed small set of frames (e.g. 20-50 val frames chosen to cover hard cases), evaluated in eval
   mode (no grad) every N steps or at each checkpoint, on rank 0 only, with the existing capture adapter at
   `standard` level (optionally `explain` on 5 frames). Cost: seconds per probe. Output: one bundle per probe step
   in the cache, linked by a `training_run_id` and `step`.
2. **Training-batch snapshot** (optional, rare): at sampled steps, hooks record the *training* forward's Hungarian
   assignment and DN queries for one batch. This is the "what the loss saw" view. No extra forward pass.
3. **Scalars:** loss components, UW sigmas, grad norms and LR come from the Lightning logs (Training & Loss tab
   already parses them).

**Workbench, Training timeline view:**
- a step slider over the probe bundles
- per-object evolution of score, box error and matched/unmatched across steps
- FP/FN counts and per-class recall over steps
- query/slot usage over steps
- per-sensor contribution shares over steps
- "when did this FP appear / when did this object get learned"
- trace diff between two steps (W21)
- overlay of the loss curves at the same step axis

**Integration:** a Lightning callback (`gt_workbench` change set, additive), enabled by config, writing through the
capture adapter into the cache (W24). No effect on training numerics (eval mode, separate no-grad forward, RNG state
saved and restored; checked by an equivalence test).
