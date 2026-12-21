# Plugin migration plan (decision 0013)

Design: [docs/architecture/PRODUCT_ARCHITECTURE.md](../docs/architecture/PRODUCT_ARCHITECTURE.md). Each card is one
reviewable change (one commit or a short series), keeps every suite green (`tools/dev/check.py`) and changes no behaviour
unless the card says so.

**Who does what**
- **Copilot**: cards marked `Copilot`. The card is the spec; follow it, add the listed tests, run `check.py`.
- **Copilot + review**: Copilot implements; a stronger model or the owner reviews the diff line by line before merge.
- **Opus**: design-heavy work and danger zones 1, 2 and 4 (AGENTS.md §5 "Danger zones"); Copilot may prepare, not
  merge. Zone 3 (jobs, caches) may be Copilot + review, with the load tests listed in the card.
- Capture cards (zone 1) need the **bit-identity check** (P0.4): the same CPU synthetic capture before and after gives
  identical frame JSON and tensor blobs (`tools/dev/bundle_diff.py`, volatile fields allowlisted). `compare_bundles`
  (detections within tolerances) is only for the A6000 GPU comparison: same `kept` count and detections.

**Order:** phases run in order; cards inside a phase are independent unless "after" says otherwise.

## Phase 0: guardrails (no behaviour change)

### P0.1 Layer contract test · Copilot · ✅ done
- Add `tests/backend/test_layers.py`: an AST import scan (like `test_aeb_isolation.py`) with a table
  `{module prefix: allowed import prefixes}` for today's code, and an **allowlist of the known violations** listed in
  PRODUCT_ARCHITECTURE §1 (each with the card that removes it). New violations fail; removing one requires deleting its
  allowlist entry (the test fails on stale entries).
- Acceptance: test passes; adding `import gtdebug_backend.explain` to `guard/limits.py` makes it fail.

### P0.2 Supplier denylist scan · Copilot · ✅ done
- `tools/dev/supplier_scan.py` (stdlib): scans tracked files for supplier import names (`xtorch`, `xcontract`, `loomy`,
  `evil`, `xusecases`, `azure_tools`), config-name patterns (`sparse_detection_temporal_`), and fragments from a
  git-ignored local list (`config/supplier_terms.local.txt`, for internal names that must not be committed even in the
  scanner). Output: counts per top-level folder, JSON report. `check.py --supplier-report` prints it; it does **not**
  fail yet (it fails per folder once that folder is clean: `--enforce backend/gtdebug_backend/kernel`).
- Acceptance: unit test with a temp tree; report on the repo matches the inventory order of magnitude.

### P0.3 Plugin API package skeleton · Opus · ✅ done
- `backend/gtdebug_backend/api/` (L0): `errors.py` (move `store`'s error types here, re-export from `store` for
  compatibility), `capabilities.py` (the token list from `profile.py` and `studies/core.REQUIREMENTS`), `protocols.py`
  (only the Protocols the next cards need; the rest of §4.2 arrive with their cards), `PLUGIN_API_VERSION = (1, 0)`.
- Acceptance: no behaviour change; `resources/api`, `settings/api`, `guard/*`, `jobs/core` import errors from `api`
  (removes 4 allowlist entries of P0.1).
- Done: errors moved (same classes, `store` re-exports; removed 5 entries); `capabilities.py` is the token
  *registry* (`declare`, `undeclared`), the studies declare their `REQUIREMENTS` into it (model metadata
  `CAPABILITY_KEYS` stays in `profile.py`: a different concept); `protocols.py` has only `Warmer` (for P1.2).

### P0.4 Exact bundle diff · Opus · ✅ done
- `tools/dev/bundle_diff.py` (stdlib): compares two bundles completely: manifest, every frame JSON, every tensor blob
  and index (bytes and dtype/shape), images by hash; an explicit allowlist of volatile fields (timing, perf, created,
  host, pid, paths) with a reason each. Exit 1 on any other difference, listing the first N per kind.
- Acceptance: two captures of the same synthetic run are identical; changing one tensor value, one detection or one
  frame field is reported. This is the gate for P3.2 and every P5 card.
- Done: `VOLATILE` (writer `created`, live `progress.updated` / `frames.jsonl` `t`, `_env/**`, `profile/**`) and
  `VOLATILE_LINES` (timing lines of `source.notes`); `--ignore-run-id` when the run id is not pinned. Validated with
  the real `BundleWriter` and a replay of `run_capture`'s end-of-run notes, **not yet with a real model capture**
  (no torch on the dev box): the first P5 card runs it on two real CPU/A6000 captures and extends the list if needed.

### P0.5 Contract test kit · Opus · ✅ done (backend part)
- `gtdebug_backend/api/testing.py` and `adapters/capture/gtdebug_capture/api_testing.py`: reusable pytest checks per
  Protocol (`DataSourceContract`, `TapContract` incl. detach bit-identity, `InterventionContract` incl. uninstall
  bit-identity, `FieldCatalogContract`). Grown card by card as each Protocol is introduced.
- Done: `api/testing.py` with `WarmerContract` (applied to `sensors.warm` in `tests/backend/test_api_package.py`).
  The capture-side kit arrives with P5.1, when the first capture Protocol exists.

## Phase 1: untangle the core (no behaviour change)

### P1.1 `run_has_gt` & co. into the task layer seam · Copilot · ✅ done
- Move `run_has_gt`, `NO_GT_LABEL`, `declares_no_gt` from `explain/common.py` to a new `det3d_common.py` (future
  `task.det3d`); `explain.common` re-exports. `analysis.py`, `summary.py` import the new module.
- Acceptance: allowlist entries removed; backend suite green.
- Done: `det3d_common.py`; its module is part of the code version of every result that uses it.

### P1.2 Warm-up hook instead of `guard`/`persist` → `sensors.warm` · Copilot + review (zone 3) · ✅ done
- Kernel gets `resources/hooks.py`: `register_warmer(name, fn)`. `sensors/warm.py` registers at **module import**
  (server.py already imports it eagerly), not when its extension is first used. `guard` and `resources/persist.py`
  dispatch through the registry **at call time**, never by binding the function at guard start.
- Acceptance: same warm behaviour (existing tests); a test that guard memory pressure reaches the warmer right after
  boot without any player request; two allowlist entries removed.
- Done: `resources/hooks.py`; the last pressure is replayed to a warmer that registers late.

### P1.3 Break `sensors ↔ diagnostics` cycle · Copilot + review · ✅ done
- Diagnostics checks for sensors move into `sensors/checks.py` and are contributed through a `DIAGNOSTIC_CHECKS` list;
  `diagnostics` iterates contributions. `sensors/health.py` stops importing `diagnostics.checks` (move the shared
  dataclass to `api`).
- Acceptance: identical diagnostics output on the synthetic runs (snapshot test), cycle gone.
- Done: `api/diagnostics.py` (`DiagnosticCheck`), `sensors/checks.py`, `sensors/calibration.py`; golden test of the real-data checks.

### P1.4 Job kinds and studies by contribution · Copilot + review (zone 3) · ✅ done
- `jobs/kinds.py` keeps the kernel kinds; domain kinds move next to their packages as `JOB_KINDS` lists, collected by a
  registry (static list of providers for now; P2 replaces it with discovery). Same for `studies` registration.
- Acceptance: same job keys (content-key test), AEB isolation test without the `jobs/kinds` exception.
- Done: `jobs/registry.py` `PROVIDERS`, `det3d_jobs.py`, `aeb/job.py`; `jobs/kinds.py` is a compatibility shim. Persisted job results are recomputed once.

### P1.5 Class lists to settings · Copilot · ✅ done
- `aeb/params.py:65-66` and `negative_effects/scan.py:25` read class groups from settings `det3d.class_groups`
  (default = today's tuples). Settings page shows them.
- Acceptance: defaults reproduce today's results (existing tests); overriding changes them (new test).
- Done: four settings instead of one `det3d.class_groups`, because the lists match differently: `aeb.{vehicle,pedestrian,cyclist}_classes` (substring) and `negative_effects.vehicle_classes` (exact). AEB tab and CLIs apply them; the capture trigger uses the profile file.

### P1.6 Remaining chart `destroy()` wiring · Copilot (handover leftover from H1) · ✅ done
- The 13 tabs/components that call `createChart` without destroying (attention, queries, tracking, microscope,
  learnedVsTracked, evidence, ext tabs): keep the charts and destroy on re-render and `unmount`, as Overview does.
- Acceptance: a counting-ResizeObserver test per tab family (pattern: `tests/frontend/test_chart_lifecycle.js`).
- Done: most tabs already did; the remaining leaks (error, empty and superseded loads) are fixed and tested. No test yet for the Feature maps and Sensor Player fixes.

### P1.7 Multi-root store into the data layer · Copilot · ✅ done
- `resources/api.make_multi_root_store` subclasses `Store`; move it to `storage/` (or `store.py`) and let
  `resources.api` call it through the data layer's public function. Removes the `("resources.api", "store")` entry.
- Acceptance: the runs-search-path tests unchanged; layer allowlist entry removed.
- Done: `multiroot_store.py` (not in `storage/`: that is a switchable feature the core must not import); the server registers it with `resources.api.set_store_factory`.

### P1.8 Track history and radar groups into `det3d` · Copilot + review · ✅ done
- `sensors/track_history.py` (uses `analysis`, `hypotheses`, `matching`) and `radar_attrs/groups.py` (uses
  `analysis`) are task-level code living in the sensors group; move them (or the parts that match and score) into
  the `det3d` group, keeping the sensors group's API. Removes 4 `ALLOWED` entries of `test_layers.py`.
- Acceptance: Sensor Player and Radar attributes outputs unchanged (existing tests); entries removed.
- Done: `det3d_track_history.py`; `radar_attrs` is classified as `det3d` (it analyses TP / FP / FN), no code move.

## Phase 2: plugin registry and discovery

### P2.1 Manifest loader · Opus · ✅ done
- `kernel/plugins.py`: parse `plugin.toml` (tomllib), validate (id pattern, kind, API range, `module:attr` targets
  inside the package), dependency graph (cycles, missing), lazy import with fault isolation, `available()` with errors.
  Sources: entry points `gtwb.plugins` + `plugins.local_dir` setting.
- Acceptance: unit tests for every validation error; a broken plugin is listed with its error and the others load.
- Done: `backend/gtdebug_backend/plugins/` (manifest, loader, settings). Local plugins come from the fixed, git-ignored
  `plugins/` folder: no `plugins.local_dir` setting (whoever can write there can also edit the backend).

### P2.1b Frontend plugin assets · Opus (zone 2: HTTP shell) · ✅ done
- `/plugins/<id>/static/<path>` route per PRODUCT_ARCHITECTURE §4.4 (enabled plugin only, containment, no symlinks
  out, fixed MIME types, nosniff, cache-busting); `ctx.api_version`. Tests for traversal, unknown plugin, disabled
  plugin, wrong extension. Before P2.2.
- Done: `plugin_asset` in `server.py`, `ctx.api_version` = 1.0. Revalidation (ETag) instead of a version in the URL.

### P2.2 Built-in plugins as manifests · Copilot + review · ✅ done
- One `plugin.toml` per existing extension package (22), mapping today's `NAME/handle/SETTINGS/...`. `EXTENSIONS`,
  `DECLARING_MODULES`, the static `TABS` and gadget lists are generated from the registry (keep them as a fallback for
  one release behind a setting `plugins.discovery = true`).
- Acceptance: `/api/ext` and the tab bar list the same items as before (snapshot test); disabling a plugin in settings
  hides its tab and routes (404) without errors elsewhere.
- Done: 21 manifests in `builtin_plugins/`; `GET /api/plugins`; setting `plugins.disabled`. No `plugins.discovery` fallback:
  a test pins the manifests to the old lists. Built-in tabs keep text and module in `tabs/registry.js` (the manifest names the
  id). Open: gadgets from manifests, a plugin list with switches in the GUI (P3 Solution page).

### P2.3 Capability gating as data · Copilot · ✅ done
- Tabs and studies declare `needs`; `profile.tabGate` switch replaced by `needs ⊆ run.capabilities`; hidden items
  show the missing capability.
- Acceptance: same visibility on the synthetic GT / 1v5r / no-GT runs (frontend tests).
- Done: `needs` in `tabs/registry.js`, `gate()` / `CAPABILITY_REASONS` in `core/profile.js`. Studies already had `requires`.

## Phase 3: configurator

### P3.1 `plugin` and `solution` settings layers · Opus · ✅ done
- Includes `locked = "site|user"` declarations for security and host settings (bind host, update source, launcher
  and guard limits, bridge switches): a plugin default or solution file setting one is a validation problem (test).
- `settings/registry.py` `LAYERS = ("default", "plugin", "solution", "hardware", "repo", "user", "env", "run")`;
  `defaults.toml` per plugin (validated against its declarations, own keys only); solution TOML loader (any key,
  unknown keys are errors with suggestions); `effective()` returns value + source layer.
- Acceptance: precedence tests; a typo in a solution file is a GUI-visible problem with a fix.
- Done: `solutions/` package, layer `solution`, `Setting.locked`. No `plugin` layer / `defaults.toml`: it would repeat the declared
  default. `[config]` is flat (setting keys).

### P3.2 Effective config in every run · Opus (zone 1: capture side) · ✅ done
- Run Control resolves the effective config and passes a snapshot file (JSON + hash) to capture as one argument;
  capture never imports the settings registry. Capture writes `manifest.source.config = {solution, plugins: {id: version}, hash, values}`; Compare warns when
  hashes differ and lists the differing keys (generalises the radar-filter warning).
- Acceptance: old bundles without the field still load; warning test.
- Done: `solutions/snapshot.py` → `GTDEBUG_CONFIG` / `--config-snapshot` → `config_snapshot.py`. The path travels in the environment
  like `perf.mode`, so no command script changed. Open: one real capture on the A6000.

### P3.3 Solution page · Copilot · ✅ done
- Kernel feature tab: active solution, plugins (status, version, origin, errors), effective config by plugin with
  source layer, problems with fix buttons, "save as user solution".
- Acceptance: frontend tests; every `Problem` without a fix fails a unit test.
- Done: `ext/solution.py`, `tabs/ext/solution.js`. `Problem` cannot be built without a `Fix`.

## Phase 4: schema namespaces (zone 4)

### P4.1 Namespace declarations · Opus · ✅ done
- As built: `api/bundle.py` (contract), `bundle.py` (core), `namespaces/` (one module per owner), manifest key `schemas`. One
  namespace `s` for all sensors until they are separate plugins. No real 1.0, 1.1, 1.3-1.5 bundle was at hand: those minors are
  covered by synthetic runs only.
- Each domain plugin declares `legacy_paths` (today's field paths it owns); the store validates core only and asks
  namespaces to validate theirs (`store.py:298-305` → `sq`). No byte change.
- Acceptance: every synthetic fixture and one archived real bundle per schema minor (1.0-1.5) load with identical API
  output (snapshot); new compatibility test pinned in `tests/backend/test_schema_compat.py`.

### P4.2 Freeze v1 · Opus · ✅ done
- `schemas/README.md` rewritten as core + namespaces; the 1v5r-only fields (`label_stream`, radar-proposal parking,
  `fov_metric_ranges_deg`) documented under `integ.ref`.

## Phase 5: capture kernel and integration interfaces (zone 1, the big one)

> **Built 2026-12-21, A6000 check pending.** `api.py` (four Protocols: `ModelRuntime`, `DataSource`, `BatchAdapter`,
> `Intervention`), `api_testing.py`, `hook_manager.py`, `interventions.py`, `integ_ref/{runtime,sources,batch,binding,scoring}.py`;
> `hooks.py` keeps the old import path. `run_capture`, `equivalence`, the What-if server and head replay build the model
> through `ModelRuntime`. `tests/capture/test_reference_imports.py` lists the files that still import the reference.
> Not built, no second user yet: `HookBinding`, `Tap`, `ScoreDecoder` and neutral types. Moved to P7.1: the listed files,
> the `sys.path` edit of `backend/live`. Version before Phase 5 for comparisons: 7de8751.

### P5.1 Capture Protocols · Opus
- `adapters/capture/gtdebug_capture/api.py` with §4.3's Protocols and neutral types (`Box3D`, `CameraFrame`,
  `EgoMotion`, `PointCloud`, `FrameKey`, `HookPoint`).

### P5.2 Wrap, don't move: `integ_ref` implementations in place · Opus
- `adapters/capture/gtdebug_capture/integ_ref/` implements `ModelRuntime` (from `build_config`, `load_weights`,
  `build_inference_module`), `DataSource`s (Loomy `iterate_batches`, `scene_source`, `mirror`), `BatchAdapter`
  (`extract_gt`, `cameras.py`, `egomotion.py`), `HookBinding` (the isinstance / submodule lookups of `hooks.py`).
  `run_capture.main` calls them through the Protocols; the functions themselves are unchanged.
- Acceptance: bit-identity on all synthetic capture tests; on the A6000 the same `kept`/detections for one Loomy and
  one scene run.

### P5.3 Taps and interventions · Opus
- `hooks.py` splits into the generic hook manager (kernel), `SparseQueryTap` (family) and the binding (integ_ref).
  Radar frames and the radar point filter become `Intervention`s (`sensor.radar` + binding point `RADAR_VALID_MASK`).
  `explain/{dn,scoring}` call the family `ScoreDecoder`, implemented in integ_ref with the private supplier function.
- Acceptance: bit-identity; explain validation (`adapters/capture/EXPLAIN_VALIDATION.md`) unchanged.

### P5.4 Live server on the same interfaces · Opus
- `gtdebug_live.model_engine` / `head_replay` use `ModelRuntime`, `DataSource`, taps; no import of `run_capture`
  internals. `backend/live` stops editing `sys.path` (adapters become installed packages, P7).

## Phase 6: move supplier knowledge out of the core

### P6.1 Backend supplier constants to `integ.ref` contributions · Copilot + review · ✅ done (backend part)
- `configs.py` (config registry parsing), `launcher.py` command table and `CONFIGS`/`_TESTDATA`, `radar_scans/params.py`
  constants, `sensors/fields.py` radar names, `fov.py` camera names, `training_logs/profiles.py`, `resources/sources.py`
  Loomy kinds: each becomes data or a provider contributed by `integ.ref`; the core keeps the mechanism.
- `adapters/loomy_direct` (the Loomy reader) moves to `integ.ref` too.
- Acceptance: supplier scan clean for `backend/gtdebug_backend` except `integ_ref/`; enforce it in `check.py`.
- Done: package `backend/gtdebug_backend/integ_ref/`, reached by name only: manifest `[provides.data]` + `plugins.registry().data_module()`
  (a layer test fails when the core imports it). Moved: `configs.py`, `training_logs/profiles.py`, `namespaces/integ_ref.py`, the
  `loomy_runtime` source kind, launcher `CONFIGS` / `_TESTDATA` (with the P6.2 table). Enforced by `tests/backend/test_supplier_names.py`
  (per-file `ALLOWED` with reason and removing card; stale entries fail) instead of a `check.py` flag. Not moved: `radar_scans/params.py`,
  `sensors/fields.py`, `fov.py` hold physical model constants, only comments named the supplier (reworded; moving them would touch zone 1 and
  persistent content keys). `adapters/loomy_direct` stays for P7.1.

### P6.2 Launcher: kernel runner + integration command catalogue · Opus (zone 2) · ✅ done
- The safe process runner, gates and form memory stay kernel; the command table (`commands/*.sh`, `Param` lists)
  becomes `integ.ref` data. All launcher isolation tests pass unchanged.
- Done: `integ_ref/launch_commands.py` (`CATALOG`, `BY_ID`, `FIXED_SOURCE`, `SOURCE_NAMES`, validation bundle names, data-source script,
  `PARAM_SETTINGS`, `VALUE_CHECKS` for the radar filter kind). `launcher.py` reads it through `commands_data()`; no table = nothing can be
  started. No gate changed. Test assertions unchanged, only import paths (`L.CATALOG` -> `LC.CATALOG`).

### P6.4 One process runner · Opus (zone 2) · ✅ done (4 of 5)
- The launcher's runner becomes the kernel's shared runner; `ext/update.py`, `hardware/detect.py`, `hardware/live.py`,
  `diagnostics/checks.py`, `mf_bridge/runner.py` move onto it one by one (each its own change, gates unchanged). The
  AST allowlist of `subprocess` importers shrinks with each; capture `run_parallel` / `parallel_plan` stay (capture
  kernel).
- Done: kernel `procrun.py` (`run`, `start`: argument list of strings only, `shell=False`, stdin closed, optional own session /
  child setup). On it: `launcher.py` (job start, `95_processes.sh`, data-source probe), `ext/update.py`, `hardware/detect.py` (and
  `hardware/live.py`, which only catches its errors), `diagnostics/checks.py`. **Left: `integ_ref/mf_bridge/runner.py`**: its isolation
  test pins exactly one `subprocess.Popen(` call and the argv shapes in that file, and it keeps its own process-tree kill, pid-file and
  Windows `tasklist` / `taskkill` handling; moving it would change an isolation assertion. `tests/backend/test_procrun.py` pins the
  importers of `subprocess` (stale entries fail).

### P6.3 MF bridge into `integ.ref` · Opus (zone 2) · ✅ done
- Move the package; the kernel's process runner and gates are reused, not copied.
- Done: package `integ_ref/mf_bridge/` and its route module `integ_ref/mf_bridge_ext.py` (was `ext/mf_bridge.py`); manifest `integ.mf_bridge`
  keeps its id, route, settings keys and tab, and now also offers `[provides.data] mf_discovery` for the Storage tab (no import any more).
  `ext/_origin.py` (shared guards) is classified kernel (imports `api.errors` only). The runner is not on `procrun` (see P6.4).

## Phase 7: packaging and the split (folders of this repository; no separate repository)

### P7.1 Installable packages · Copilot + review
- `gtwb` (kernel + domain plugins + frontend) and `gtwb-integ-ref` as uv workspace members with entry points; the
  workbench starts with only `gtwb` installed (synthetic data and a synthetic solution profile; the public demo
  solution follows in P8.1).
- Built (worktree phase7-packages, not committed): `integ_ref` is now `integrations/gtwb_integ_ref/` (absolute imports of
  `gtdebug_backend`; manifests `plugin.toml` = `integ.ref`, `plugin.d/integ.mf_bridge.toml` = `integ.mf_bridge`; ids, routes,
  settings keys, tabs unchanged). Discovery: `integrations/` (origin `workspace`) is read like `plugins/`, before it; the
  entry point `gtwb.plugins` -> `gtwb_integ_ref` finds the same package, which loads once. One function decides the workspace
  root (`workspace.py`: `GTWB_WORKSPACE` > checkout > current folder; the frontend also from the packaged copy).
  `backend/pyproject.toml` (`gtwb`) and `integrations/pyproject.toml` (`gtwb-integ-ref`), hatchling.
  `test_core_alone.py` starts the core from a copy without `integrations/`.
- `integ.ref` stays required and cannot be switched off: the core names it (`loader.CORE_REQUIRED`, id + package), no manifest key
  does; a workspace or installed plugin of that id from that package is required, and keeps its claimed names (routes, data
  `launch`, ...) even with problems. Its bundle namespace is read as the core's own for any `workspace` plugin
  (`Plugin.shipped`).
- Open: (0) done in P7.2 (preparation): the wheel ships the default `config/` and `solutions/` as package data; `knowledge/` is not
  shipped (see P7.2); build with `uv build --wheel` (the force-included folders lie outside `backend/`, so not from an sdist). (1) root `pyproject.toml` has no uv workspace and `uv.lock` is not refreshed (needs `uv` with network): add
  `[tool.uv.workspace] members = ["backend", "integrations"]` and run `uv lock`; wheels were never built (hatchling not
  available here), the `force-include` paths in `backend/pyproject.toml` are unverified. (2) done in P7.2 (preparation): an installed `gtwb-integ-ref` (id and package as in `CORE_REQUIRED`) is read with the
  namespace trust of a workspace copy; any other installed or local plugin never is. (3) `adapters/capture` and `adapters/loomy_direct` ship with the integration (they need the
  reference model); moving them in is part of P7.2. (4) The Model Forensic tab code stays in `frontend/js/tabs/ext/`.
### P7.2 Product folders and boundary check · owner + Opus
- Owner decision: NO separate product repository. The product stays in this repo, separated by folders with a clear interface;
  the card has no PR1 dependency. `tools/dev/product_export.py` is a boundary check (copy to a temp folder, supplier scan, run
  the product suites there), not a step before publishing: it proves the product folders work without `integ.ref` and hold no supplier names.
- Preparation built (worktree p72export, not committed):
  - **Export.** `python tools/dev/product_export.py DEST` copies the git-tracked files of the paths in `tools/dev/product_export.toml`
    (short list: backend without integrations, frontend, adapters/live + perfkit, schemas, config, solutions, tools/synth, the
    core's tests, `WRITE_A_PLUGIN.md`, features pages, root files to install and test) into a missing or empty folder outside every
    git checkout (a temp folder). It writes `PRODUCT_EXPORT.json` (source commit, every file with its sha256), refuses when included files differ from
    HEAD (`--allow-dirty` overrides), never deletes or overwrites, has no history, no `git init`, no network. It then runs the supplier
    scan over the copy (`supplier_scan.py --plain` scans a plain folder, terms unchanged): exit 1 lists every hit, 0 when clean.
    Test: `tests/backend/test_product_export.py`. The README, AGENTS.md, PROJECT_RULES.md and roadmap stay internal.
  - **Clean export (done).** The export scan is clean (exit 0, 0 hits) and the product suites run inside the copy (tests/backend,
    synth, perfkit, live). The type-checker settings moved from `pyproject.toml` to `pyrefly.toml` (not exported). Tests that name the
    integration moved to `tests/integration` (source kinds, adapter layering, package file, radar reference guard, launcher filter
    param) or `tests/capture`; product tests use `helpers.standin_source_kinds()` (neutral stand-in) and skip with a reason where
    `knowledge/`, `adapters/capture` or `integrations/` are absent. Excluded from the export: `tools/aeb/aeb_after_capture.py`,
    `aeb_overnight.py` (need `commands/`), and the tests of `test_parallel_merge_store`, `test_trainprobe`, `test_training_api` (need `gtdebug_capture`).
  - **Installed `gtwb`.** One function, `workspace.data_path(*parts)`: the workspace file or folder wins, else the copy in `gtwb_data/`
    next to the package (`backend/pyproject.toml` force-include: `config/{hardware,server,live,ai}.toml`, `config/layouts`,
    `config/aeb`, `solutions/`), else the workspace path. A folder is taken as a whole, not merged. `hardware/` and `aeb/` (loaded by
    file path, no import out of the package) use a path rule relative to `__file__`; the server tells `hardware` the workspace
    file (`hardware.use_policy_file`). Test: `tests/backend/test_installed_package.py` (simulated wheel layout, server started from an
    empty folder). Not shipped: `cache.toml` (its `[sources.loomy_test]` belongs to the integration; the core runs on the built-in defaults), `reference_project*.toml`, `validation*.toml` (per machine), `synth_profiles.toml` (tools/synth).
  - **Installed integration.** `integ.ref` installed from `gtwb_integ_ref` has the trust of a workspace copy (`Plugin.shipped`). A
    package in `integrations/` and also installed as a separate copy: the workspace copy wins and works, the installed one is left
    unused with a note (`notes` in `/api/plugins`), and the loader imports the workspace folder as that package (no `sys.path` change,
    nothing in front of the standard library); a copy imported earlier is reported as that plugin's error. Test:
    `tests/backend/test_plugins_installed.py`.
  - **Waits for the owner (no PR1 dependency, no separate repository):** moving
    `adapters/capture`, `adapters/loomy_direct`, `commands/`, `knowledge/` and the supplier docs into integration folders of this repo; deciding what
    the product does without `knowledge/`, `docs/` and `commands/` (several features read them and degrade); the product README; `adapters/live` imports `gtdebug_capture` (head replay, model engine), so it is only half a product
    until capture is split; real wheel builds and the `uv` workspace / lock change on the target host.

## Phase 8: public proof (BACKLOG PR3)

### P8.1 `integ.demo` with a public sparse-query detector on nuScenes mini · Opus design, Copilot implementation
- A public temporal sparse-query model (e.g. StreamPETR or a DETR3D-family model) wrapped by `ModelRuntime`,
  `DataSource`, `BatchAdapter`, `HookBinding`; passes the same contract test kit as `integ.ref`.
- Acceptance: a laptop runs capture → workbench end to end with no supplier package installed.

## Estimates and gates
| Phase | Size | Gate before the next phase |
|---|---|---|
| 0-1 | 1-2 sessions | suites green; P0.1 allowlist shrinks |
| 2-3 | 2-3 sessions | same UI on synthetic runs; Solution page usable |
| 4 | 1 session | schema compat test over all minors |
| 5 | 3-4 sessions + A6000 runs | bit-identity, A6000 sign-off |
| 6 | 2 sessions | supplier scan enforced on the backend |
| 7-8 | after phase 6 | product runs without `integ.ref` (boundary check) |
