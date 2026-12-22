# Product architecture: a plugin-based workbench, with the sparse-detection model as the reference solution

Status: **proposed** (decision [0013](../decisions/0013-plugin-architecture.md)). Owner request 2026-12-21: make the tool
independent of the employer's / supplier's code, reusable for other features and models, built from plugins at several
levels, with a configurator and default configs; SOLID and separation of concerns; keep sparse detection as the example.

Migration steps, each with an owner (Copilot or a stronger model): [roadmap/PLUGIN_MIGRATION_PLAN.md](../../roadmap/PLUGIN_MIGRATION_PLAN.md).

> **Not legal advice.** Whether the generic part may leave the company is decided by the employer (BACKLOG PR1), not by
> the code layout. This design makes a split *technically* clean; it does not make it *allowed*.

## 1. Where we are (measured 2026-12-21)

Two inventories of the code base (read-only, grep-based) found:

**Good news: the supplier code is already behind a process and a file format.**
- Every Python import of the supplier stack (`xtorch*`, `xcontract`, `loomy*`, Azure tooling) is in `adapters/capture`
  (about 105 lazy imports in 18 files), plus 2 files in `tools/validate` and 1 in `integration_package/`.
  The backend, `adapters/live` (except through `gtdebug_capture`), `adapters/loomy_direct` and `perfkit` import none.
- The backend only reads **bundles** (`schemas/README.md`: `manifest.json`, frame JSON, tensor blobs). That file format
  is the main seam and it already works across machines.
- Partial plugin seams exist: the extension registry (`ext/__init__.py`), per-module `SETTINGS`, the manifest
  **profile** (`task_id`, `head_type`, `slot_groups`, `capabilities`), the evidence `Protocol`s
  (`evidence/domain.py`), the studies registry with `requires` tokens, job kinds, the frontend tab contract
  (`mount(root, ctx) -> {unmount}`), gadgets, recorder `custom` triggers, and 9 packages pinned as isolated by AST tests.

**Bad news: supplier and model-family knowledge has leaked into the core as constants and literals.**

| Leak | Where | Kind |
|---|---|---|
| Supplier config registry parsed by AST, fallback config names | `integrations/gtwb_integ_ref/configs.py`, `integrations/gtwb_integ_ref/launch_commands.py`, `config/validation.toml` | supplier |
| Radar constants mirrored from the supplier (window, frames, gen7, latency table, column order) | `radar_scans/params.py:19-30`, `sensors/fields.py`, `sensors/health.py:49` | supplier |
| Camera model port (deformed cylinder), 1v5r camera names | `geometry.py:11,55`, `fov.py:4,68`, `core/geometry.js`, `cameraDock_logic.js` | supplier + sensor |
| Loss-weight profiles `gt` / `1v5r` | `integrations/gtwb_integ_ref/training_profiles.py` | supplier |
| Loomy / Azure source kinds | `resources/sources.py:182,208`, `resources/disk.py:564` | supplier |
| Class lists | `aeb/params.py:65-66`, `negative_effects/scan.py:25` | task / dataset |
| Sparse-query fields required by the store | `store.py:298-305` → `profile.py` | model family |
| Schema 1.5 carries 1v5r semantics (`LABEL_DYO`, radar-proposal parking) | `schemas/README.md:376-404` | supplier in the contract |
| Static central lists | routes, setting modules, job kinds and the `tabGate` switch: replaced by plugin manifests and data in Phase 2. Left: text and module of the built-in tabs (`tabs/registry.js TABS`), `gadgets/registry.js` | no discovery |

**Dependency-direction violations** at the time of the inventory (infra → domain; most were removed in Phase 1, the
current list is `ALLOWED` in `tests/backend/test_layers.py`): `analysis.py`/`summary.py` → `explain.common`;
`guard/__init__.py:70` and `resources/persist.py:862` → `sensors.warm`; `resources/api`, `settings/api`, `guard/*`,
`jobs/core` → `store` (only for error types); `sensors ↔ diagnostics` cycle; `sensors/track_history` → `analysis`;
`evidence` → `explain`; `explain` → `studies`; `launcher` → `radar_scans`; `server.py:450-453` hard-wires query routes.
Backend ↔ adapter: `backend/live` puts `adapters/live` on `sys.path`; `capture/radar_point_filter` puts `backend/` on
`sys.path`; `loomy_direct/cache_io` imports `resources.*`.

**Tightest supplier couplings** (hardest to separate, in order): `capture/hooks.py` (isinstance on supplier classes,
named submodules); `capture/explain/{dn,scoring}.py` (import a *private* supplier function); config / checkpoint /
inference-module lifecycle in `run_capture`; `scene_source.py` (subclasses the supplier's dataset at run time); batch
layout knowledge without imports (`cameras.py`, `egomotion.py`, `extract_gt`, `radar_frames`); `mirror.py` /
`data_source.py`; `launcher.py` + `commands/*.sh`; `gtdebug_live` (inherits all of capture's couplings).

## 2. Design goals and non-goals

Goals
1. **Supplier independence.** The product code imports nothing from, and names nothing of, any supplier stack. All of
   that lives in an *integration plugin* that can stay private.
2. **Reuse.** A new model family, task, sensor, dataset or analysis is a plugin; the kernel does not change.
3. **One configurator.** Every plugin ships typed defaults; a *solution profile* composes plugins and overrides;
   the effective configuration is visible and editable in the GUI and recorded in every run.
4. **Same safety as today.** Never crash or hang, loopback by default, security gates unchanged, reference read-only.
5. **Behaviour-preserving migration.** Every step keeps the suites green and, for capture, the bit-identity check.

Non-goals (now): a plugin marketplace; installing plugins from the network; hot-reloading plugins; a second UI
framework; rewriting working analyses. Plugins are trusted, locally installed Python packages (see §8).

## 3. Layers

Dependencies point **inward only**. A layer may import the layers inside it, never outside, never sideways except
through a declared `requires`.

```
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ L4  Solutions (data only): solution profiles = plugin set + config overrides │
 ├──────────────────────────────────────────────────────────────────────────────┤
 │ L3  Integration plugins (private, supplier-specific)                         │
 │     integ.<supplier>: model runtime, data sources (Loomy, sequence runner),  │
 │     hook bindings, batch adapters, launch commands, MF bridge, constants     │
 ├──────────────────────────────────────────────────────────────────────────────┤
 │ L2  Domain plugins (product, generic within their domain)                    │
 │     task.det3d · family.sparse_query · sensor.radar / lidar / camera ·       │
 │     cam.cylindrical · app.aeb · analysis plugins (studies, negative_effects) │
 ├──────────────────────────────────────────────────────────────────────────────┤
 │ L1  Kernel services (product, domain-free)                                   │
 │     plugin registry · configurator · settings · jobs · resources / caches ·  │
 │     guard · hardware · stages · storage · layouts · bundle store (format)    │
 │     · safe process runner (argv, gates) · HTTP shell · frontend shell        │
 ├──────────────────────────────────────────────────────────────────────────────┤
 │ L0  Contracts (product, no code dependencies): plugin API (Protocols),       │
 │     bundle schema core + namespaces, capability tokens, config schema        │
 └──────────────────────────────────────────────────────────────────────────────┘
```

Two runtimes share L0 and parts of L1/L2:
- **Workbench runtime** (analysis; stdlib + numpy; no torch): backend + frontend.
- **Capture runtime** (model machine; torch; imported lazily): capture kernel + family taps + integration runtime.

**Enforced today** (`tests/backend/test_layers.py`, P0.1) with the names of the current tree: `api` (L0) <
`kernel` (L1 infra) < `data` (L1 bundle store, storage, sessions) < `feature` (L2/L3, split into groups `camera`,
`sensors`, `det3d`, `aeb`, `diagnostics`, `integ` with declared `requires`) < `app` (server, extension and job wiring:
the composition root that becomes the plugin registry in Phase 2). Known violations are allowlisted with their card.

## 4. Plugin kinds and their contracts

A plugin is a Python package with a manifest. It *provides* contributions to named **extension points**, *requires*
capabilities and other plugins, and ships **defaults**. One plugin may contribute to both runtimes (e.g.
`family.sparse_query` has a capture tap and analysis views).

| Kind | Example (today's code that moves there) | Contributes |
|---|---|---|
| `task` | `task.det3d`: `matching.py`, `summary.py`, `compare.py`, `analysis.py`, generic `hypotheses`, evidence tables, `negative_effects`, BEV views, Overview/Detections/Investigation/Compare tabs | bundle namespace `det3d`, `MatchingEngine`, `EvaluationEngine`, metrics, hypothesis rules, tabs, studies |
| `model_family` | `family.sparse_query`: `profile.py` slot groups, `tracks`, `lineage`, `explain/`, `refpoints/`, `featuremaps`, queries / attention / microscope / internals tabs; capture: the generic part of `hooks.py`, `explain/attrib,contrib,runtime`, `head_inputs`, recorder query triggers | namespace `sq`, capability tokens (`temporal_memory`, `self_attention`, `dn`...), a **tap contract** (hook points it needs), tabs, studies, job kinds |
| `sensor` | `sensor.radar`: `sensors/fields.py` radar part, derived Doppler, `radar_attrs/`, `radar_scans/` kernel and the point-filter rule language; `sensor.lidar`, `sensor.camera` | field catalogue (names, units, dtypes, roles), derived quantities, health checks, player layers, schema namespace `s.<kind>` |
| `camera_model` | `cam.cylindrical` (today's deformed cylinder port), `cam.pinhole` | project / unproject in Python and JS, FOV edges |
| `application` | `app.aeb`: `aeb/` | its own jobs, tabs, settings, profiles (`config/aeb/*.toml`) |
| `dataset` (workbench side) | synthetic generator, public readers (nuScenes); the Loomy reader `loomy_direct` is supplier code and moves to `integ.ref` | `DatasetAdapter` (evidence), class-name map, sequence listing |
| `integration` | `integ.ref` (private): everything listed "supplier-stack specific" in §1 | `ModelRuntime`, `DataSource`s, `HookBinding`, `BatchAdapter`, launch commands, `ConfigCatalog`, bridges, constants |
| `kernel feature` | storage, layouts, gadgets, settings UI, update, resources | tabs and routes only; no domain |

### 4.1 Plugin manifest

`plugin.toml` inside the package, discovered through the Python entry-point group `gtwb.plugins` (installed packages)
and the fixed, git-ignored `plugins/` directory of the workspace (development, private plugins). No other discovery (no network, no arbitrary paths).

```toml
[plugin]
id = "family.sparse_query"          # unique, dotted, [a-z0-9_.]
kind = "model_family"
version = "1.0.0"
api = ">=1,<2"                      # plugin API major the plugin was written for
runtimes = ["workbench", "capture"]
description = "Sparse-query (DETR-like) detectors: slots, layers, memory, denoising"

[requires]
plugins = ["task.det3d"]
capabilities = []                   # tokens another plugin or the run must provide

[provides]
schema_namespaces = ["sq"]
capabilities = ["queries", "layers"]          # always; optional ones are declared by the run
routes = "gtwb_sq.http:ROUTES"                # backend extension (today's ext.handle contract)
settings = "gtwb_sq.settings:SETTINGS"
studies = "gtwb_sq.studies:STUDIES"
jobs = "gtwb_sq.jobs:JOB_KINDS"
tabs = "static/tabs.json"                     # frontend tab defs, each with `needs = [capabilities]`
capture_tap = "gtwb_sq.capture:SparseQueryTap"
defaults = "defaults.toml"
```

The loader validates the manifest (schema, id pattern, API range, reference targets exist), builds the dependency
graph, rejects cycles and unknown requirements, and imports plugin modules lazily with today's fault isolation (a
broken plugin is listed with its error and its routes answer 404; the rest runs).

### 4.2 Workbench extension points (L0 Protocols)

All are `typing.Protocol`s in `gtwb.api` (L0), versioned with the plugin API. Most exist today in some form.

| Extension point | Contract | Today |
|---|---|---|
| `RouteProvider` | `handle(app, method, parts, query, body) -> ExtResponse` under `/api/x/<plugin>` | `ext/*.py` |
| `RunProvider` | `run_keys()`, `get(run_key) -> Run \| None`: runs that are no folder (data module `runs`); listed after the bundles, `run.virtual` is true, nothing derived from them goes to disk | `sensor_state_view/runs.py` with `store_virtual.VirtualRun` |
| `RecordingSource` (a `SceneSource`) | original data of a dataset: recordings with frame times, sensor model, labels, calibration, images, points, `version()`; read-only, addressed by keys (data module `scene_source`) | `integ.ref` |
| `SettingsProvider` | `SETTINGS: list[SettingDecl]` | per-module `SETTINGS`, named by a manifest |
| `StudyProvider` | `STUDIES: list[Study]` with `requires` tokens | `studies/core.REGISTRY` |
| `JobKindProvider` | `JOB_KINDS: list[JobSpec]` (content key, runner, version) | `JOB_KINDS`, named by a manifest |
| `CacheProducer` | persistent-tier producer with a versioned key | `resources.persist.producer` |
| `DatasetAdapter`, `StateExtractor`, `MatchingEngine`, `EvaluationEngine` | as in `evidence/domain.py` | exists |
| `FieldCatalog` (sensor) | `fields() -> list[FieldSpec]`; `derived() -> list[DerivedSpec]` (needs, fn numpy/py) | `sensors/fields.py`, `radar_scans/point_filter.DERIVED` |
| `CameraModel` | `project`, `unproject`, `fov_edges` (+ JS module of the same contract) | `geometry.py`, `core/geometry.js` |
| `HypothesisRule` | `id, needs, evaluate(det, ctx) -> Finding \| None`, labelled hypothesis | `hypotheses.py` |
| `ProfileContributor` | adds slot groups / capabilities / notes to the run profile from manifest namespaces | `profile.py` |
| `DiagnosticCheck` | `id, run(ctx) -> Check` with an in-GUI `fix` action | `diagnostics/checks.py` |
| `TabDef` (frontend) | `{id, section, label, load, needs, probe}`; `mount(root, ctx) -> {unmount}` | `tabs/registry.js`, `profile.tabGate` |
| `GadgetDef` (frontend) | `mount(el, ctx, api)` | `gadgets/registry.js` |

Rule: **gating is data**. A tab or study declares `needs = ["temporal_memory"]`; the kernel compares with the run's
capability set. `profile.tabGate`'s switch disappears.

### 4.3 Capture extension points (the hard part)

Today `run_capture.py` (2.5k lines) mixes orchestration, supplier lifecycle and sparse-query taps. Target split:

```python
# gtwb.capture.api (L0, no torch import at module level)
class ModelRuntime(Protocol):                    # integration plugin
    def build(self, cfg: RunConfig) -> BuiltModel: ...          # config compose + model build
    def load_weights(self, model: BuiltModel, ckpt: CheckpointRef) -> LoadReport: ...
    def inference_module(self, model: BuiltModel) -> InferenceStep: ...   # .forward(batch, idx) -> preds
    def describe(self, model: BuiltModel) -> ModelDescription: ...        # classes, bev range, sensors, cameras

class DataSource(Protocol):                      # integration (Loomy, sequence runner, mirror) or dataset plugin
    id: str
    def plan(self, cfg: RunConfig) -> SourcePlan: ...                     # validate before the model loads
    def batches(self, plan: SourcePlan) -> Iterator[Batch]: ...
    def provenance(self, plan: SourcePlan) -> dict: ...

class BatchAdapter(Protocol):                    # integration: supplier batch layout -> neutral types
    def frame_key(self, batch: Batch) -> FrameKey: ...                   # sequence id, index, timestamp
    def ground_truth(self, batch: Batch) -> list[Box3D] | None: ...
    def cameras(self, batch: Batch) -> list[CameraFrame]: ...
    def ego(self, batch: Batch) -> EgoMotion | None: ...
    def points(self, batch: Batch, sensor: str) -> PointCloud | None: ...

class HookBinding(Protocol):                     # integration: family hook points -> concrete submodules
    def bind(self, model: BuiltModel, points: Sequence[HookPoint]) -> dict[HookPoint, Module]: ...

class Tap(Protocol):                             # model family (sparse_query) or task
    hook_points: Sequence[HookPoint]             # e.g. DECODER_LAYER, FUSION_HEAD, MEMORY, RADAR_HEAD
    def attach(self, bound: Mapping[HookPoint, Module], sink: BundleSink) -> None: ...
    def end_frame(self, preds: Any) -> None: ...
    def detach(self) -> None: ...                # removes every hook it added; idempotent

class Intervention(Protocol):                    # what-if knobs: radar frames, point filter, drop sensor...
    id: str
    def install(self, model: BuiltModel, bound: Mapping[HookPoint, Module]) -> InstallReport: ...
    def assert_effective(self, first_batch: Batch) -> None: ...          # today's first-frame checks
    def record(self) -> dict: ...                                        # manifest entry
    def uninstall(self) -> None: ...             # restores the model exactly; idempotent
```

The live / What-if server keeps one model for many requests, so attach/detach and install/uninstall are mandatory:
the contract kit checks that after `detach` / `uninstall` the outputs are bit-identical to a run that never had them.

- The **capture kernel** (`gtwb.capture`) owns `main`, argument parsing from the configurator, frame scheduling,
  safety (`safety.py`), the bundle writer, the recorder, perf, parallel plans and the first-frame guards. It never
  imports torch at module level and never names a supplier.
- `family.sparse_query` owns the *meaning* of hook points (what tensor shapes it reads) and the taps. Its hook points
  are abstract names; `integ.ref`'s `HookBinding` maps them to `SparseDetectionHead`, `TransformerDecoder`,
  `MemoryManager`... That is where today's `isinstance` checks go.
- Private supplier calls (`_compute_scores_indices_labels_keep_slot`) are wrapped in `integ.ref` behind a
  family-level function (`ScoreDecoder.decode(preds) -> Detections`), so the family plugin never sees them.
- Today's radar point filter becomes `Intervention` from `sensor.radar` (rule language, generic) + a `HookBinding`
  point `RADAR_VALID_MASK` bound by `integ.ref` to the voxelizer's `_create_valid_points_mask`; the column map comes
  from `integ.ref` (`RadarPointFeatureIndex`).
- `gtdebug_live` (What-if server, head replay) uses the same `ModelRuntime`, `DataSource`, `HookBinding` and taps;
  it stops importing `run_capture` internals.

### 4.4 Frontend plugins
- A plugin's browser code lives in its package under `static/` (build-free ES modules, as today). The HTTP shell
  serves it at `/plugins/<id>/static/<path>`: `<id>` must be an enabled plugin, the path is resolved inside that
  plugin's `static/` root (containment check, no symlinks out), only `.js .css .json .svg .png` with fixed MIME types
  and `X-Content-Type-Options: nosniff`, same-origin and loopback rules of the shell; revalidated on every
  load (`no-cache` + ETag, like the shell's own files), so no version is needed in the URL. No path ever comes from a manifest field that names something outside the package.
- Tab and gadget definitions come from `/api/plugins` (manifest data), loaded with `import()` from that route.
- The `ctx` handed to `mount(root, ctx)` is a versioned API (`ctx.api_version`); additions are minor, removals major.

### 4.5 API versions
- Three versioned contracts: workbench plugin API (Python Protocols), capture plugin API (§4.3), frontend ctx API.
  Each has `MAJOR.MINOR`; a plugin declares the ranges it supports; a minor adds, a major removes or changes.
- Deprecation: anything removed in a major is marked deprecated (warning in the Solution page) for one minor first.

### 4.6 Bundle schema: core + namespaces

> Built (P4.1, P4.2): `schemas/README.md` "Core and namespaces". `legacy_paths` is called `owns`; the sensors share one namespace `s`;
> `fov_metric_ranges_deg` stays with `integ.ref` until a second integration needs sectors.

- **Core** (kernel, L0): layout, tensor blob format, `manifest.schema_version`, `source` (run id, data source id,
  plugin set and versions, effective-config hash), `sequences`, frame index, timing, recorder, perf. Domain-free.
- **Namespaces** owned by plugins, each with its own semver: `det3d` (classes, `gt[]`, `detections[]`, boxes, BEV
  range, matching conventions), `sq` (`num_learned_queries`, layers, slot groups, `q.*`, `q.layer.*`, memory, DN,
  explain tensors), `s.radar` / `s.lidar` / `s.camera` (points, fields, devices, debug fields), `integ.ref` (1v5r-only
  fields: `label_stream`, radar proposals' parking rule). Metric sectors become a generic `det3d.sectors` field; the
  integration supplies the values (today `fov_metric_ranges_deg`, used by Overview's per-sector card).
- **No byte change for existing bundles.** Today's fields are *declared* as belonging to a namespace by a mapping
  table in each plugin (`legacy_paths`), so 1.0-1.5 bundles load unchanged. Schema v1 is frozen as "core 1.0 +
  det3d 1.0 + sq 1.0 + s.* 1.0" with a compatibility test over the synthetic fixtures and one captured old bundle.
- The store validates core fields only; each namespace validates its own (today `store.py:298-305` moves to `sq`).

## 5. Configurator

> Built in Phase 3 (`features/solutions.md`). Differences from the design below: no `defaults.toml` layer (a plugin's declared
> `default` already is its default; two places for one value would only drift), `[config]` is one flat table of setting keys (each
> key has exactly one plugin), and `locked` is a yes / no flag.

### 5.1 Model

The settings registry already resolves `default < hardware < repo < user < env < run` with typed declarations. It is
extended, not replaced:

```
plugin defaults  <  solution profile  <  hardware tier  <  site (repo config/*.toml)  <  user  <  env  <  run
```

- **Plugin defaults:** each plugin's `defaults.toml`, validated against its `SETTINGS` declarations. Every key is
  namespaced by plugin id (`sensor.radar.point_filter.max_rules`). A plugin cannot set another plugin's keys here.
- **Solution profile:** a TOML file that *composes* a product configuration. It may set any plugin's keys. Example
  (the reference solution, private, shipped by `integ.ref`):

```toml
# solutions/sparse_detection_1v5r.toml (in the private integ.ref package)
[solution]
id = "sparse_detection_1v5r"
title = "Sparse detection, 1 camera + 5 radars (reference)"
plugins = ["task.det3d", "family.sparse_query", "sensor.radar", "sensor.camera", "cam.cylindrical",
           "app.aeb", "integ.ref"]

[config."integ.ref"]
config_name = "sparse_detection_temporal_1v5r_loomy_trifocal"
data_source = "loomy"                 # or "scene" (sequence runner), "mirror"

[config."app.aeb"]
vehicle_classes = ["..."]             # default = today's aeb/params.py:65 tuple, unchanged
[config."task.det3d"]
negative_effects_vehicle_classes = ["..."]   # default = today's negative_effects/scan.py:25 set (a different list)
match_dist_m = 2.0

[config."sensor.radar"]
scans_per_sensor_max = 12             # the loader window, owned by the integration, not the core
```

  A public `solutions/demo_nuscenes_streampetr.toml` composes the same domain plugins with a public integration.
- **How capture gets it:** the capture runtime never imports the backend's settings registry. Run Control resolves the
  effective configuration, writes a snapshot file (JSON + hash) into the run's work directory and passes its path to
  capture as one argument; capture validates the hash and records it.
- **Effective configuration:** the configurator returns the resolved values with their *source layer* per key (the
  Settings page already shows layers). Its hash and the full snapshot go into `manifest.source.config` of every run,
  so a run is reproducible and Compare can warn on config differences (generalising today's radar-filter warning).

- **Locked keys:** settings that affect security or the host (bind host and port policy, update source, launcher and
  guard limits, bridge switches, paths outside the workspace) are declared `locked = "site|user"`: only the site, user
  and GUI layers may set them. A plugin default or a solution file that sets one is a validation problem.

### 5.2 Validation (fail before work starts)
1. Manifests valid; API ranges compatible; dependency graph acyclic; every `requires` satisfied.
2. Every config key known to some enabled plugin (typos are errors, with "did you mean").
3. Each plugin's `validate(effective) -> list[Problem]` hook (cross-field rules, e.g. scans per sensor ≤ the
   integration's maximum).
4. Capabilities: tabs/studies whose `needs` are not met are hidden with a reason, not broken.

Every `Problem` carries an in-GUI fix (`set key`, `enable plugin`, `choose file`) — the "everything fixable from the
GUI" rule becomes a type: `Problem(message, fix: FixAction | None)`; a problem without a fix fails review.

### 5.3 GUI
- **Solution page** (kernel feature): active solution, plugin list (enabled, version, status, error), dependency
  view, the effective configuration grouped by plugin with source layer, validation problems with fix buttons,
  "save as solution" (writes a user solution file; never edits a shipped one).
- Run Control forms are generated from the integration plugin's launch-command declarations (today's `Param` table in
  `launcher.py` becomes data owned by `integ.ref`), with the kernel's gates.

## 6. SOLID and separation of concerns, applied

| Principle | Concretely |
|---|---|
| Single responsibility | `run_capture` splits into kernel orchestration, runtime (integration), taps (family), interventions (sensor); `launcher.py` splits into the kernel's safe process runner + gates and the integration's command catalogue; `store.py` reads bundles, nothing more |
| Open/closed | New model family / sensor / dataset = new plugin; no edit in the kernel. Static lists become discovery |
| Liskov | Each Protocol has a contract test kit (`gtwb.api.testing`) that every implementation runs (e.g. `DataSourceContract`, `TapContract`); the synthetic integration passes the same kit as `integ.ref` |
| Interface segregation | Small Protocols per concern (`BatchAdapter` separate from `ModelRuntime`; `FieldCatalog` separate from health checks); plugins implement only what they provide |
| Dependency inversion | Kernel and domain plugins depend on L0 Protocols; integration plugins implement them. Error types live in L0 (`gtwb.api.errors`), so infra stops importing `store` for exceptions |

Concern boundaries enforced by tests (stdlib AST, like today's `test_*_isolation.py`, generalised): a layer contract
table (`L1 may import L0`; `L2 may import L0, L1, and its declared requires`; …) and a **supplier denylist scan**
(import names, config names, internal path fragments) that must be empty for every package outside `integ.*`.

## 7. Repository layout (owner decision 2026-12-21: one repository, separated by folders)

There is no separate product repository. The product, the supplier integration and the self-contained modules live in
this repository, each in its own folders, and meet only at the interfaces named below. Tests keep the borders.

| Part | Folders | Talks to the others through | Kept apart by |
|---|---|---|---|
| **Product (core)** | `backend/` (`gtwb`), `frontend/`, `schemas/`, `solutions/`, `config/` (defaults), `adapters/live`, `adapters/perfkit`, `tools/synth`, `tools/aeb` | defines the interfaces: plugin manifests (`plugin.toml`, §4.1), data modules (`registry().data_module(name)`), `plugins/source_props.py`, the bundle schema (§4.6), HTTP API | `test_layers.py` (core imports neither the integration nor modules), `test_supplier_names.py`, `test_core_alone.py`, `tools/dev/product_export.py` (copies the product folders alone, scans them, runs their tests) |
| **Supplier integration** | `integrations/gtwb_integ_ref/` (`gtwb-integ-ref`), `adapters/capture/`, `commands/`, the four supplier config files (`config/cache.toml`, `reference_project.toml`, `validation*.toml`) | is a plugin: provides commands, source kinds, configs, MF bridge by manifest | `test_plugins_integrations.py`, `test_packages.py` |
| **Self-contained modules** | `modules/<name>/` (e.g. `sensor_state`, `sensor_state_loomy`) | files and command line only (`modules/README.md`); shown in the workbench by a plugin that is off by default | `test_layers.py` (no imports across the border either way); own `pyproject.toml` and tests |

Rules: the product never depends on the integration or a module; the integration depends on the product's plugin API
only; a module depends on neither. Both Python packages (`backend/pyproject.toml` = `gtwb`, `integrations/pyproject.toml`
= `gtwb-integ-ref`) build as wheels from this repository (checked on Linux 2026-12-21). Folders are not moved for this:
the borders are enforced where they are.

## 8. Security model (today's guarantees kept; one new rule)
- Plugins are trusted code: discovery only from installed distributions and the configured local directory; the
  Solution page shows each plugin's origin (distribution name, path); no network install, no paths from requests.
- **New rule:** the kernel provides one shared process runner with today's launcher gates: argv list, never a shell,
  user text after `--`, program identity confirmed (`_require_confirmed`), single job slot, `is_special` screen, path
  containment. Integration plugins declare commands as data and use that runner. Plugins are trusted code, so this is
  a **review and lint rule** (AST test: no `subprocess` import outside an allowlist), not a sandbox; `os.system`,
  `ctypes` and the like are caught in review. Built (P6.4): `procrun.py`; `tests/backend/test_procrun.py` lists the files
  that may still import `subprocess` (the runner and `integrations/gtwb_integ_ref/mf_bridge/runner.py`; capture `run_parallel.py` /
  `parallel_plan.py` are capture kernel, outside the backend).
- Same-origin and loopback defaults stay in the HTTP shell; plugin routes cannot opt out.
- Config files are data (TOML), never executed; plugin references in manifests are `module:attr` resolved only inside
  the plugin's own package.

## 9. The reference solution as the worked example

| Concern | Plugin | Today's code |
|---|---|---|
| Boxes, matching, metrics, FP/FN, Compare | `task.det3d` | `matching`, `summary`, `analysis`, `compare`, `negative_effects`, evidence tables |
| Queries, slots, memory, DN, explain | `family.sparse_query` | `profile`, `tracks`, `lineage`, `explain/`, `refpoints/`, `featuremaps`, capture `hooks.py` (generic part), `explain/*` |
| Radar fields, Doppler, attributes, scans, point filter | `sensor.radar` | `sensors/fields.py` (radar), `radar_attrs/`, `radar_scans/`, `point_filter.py` |
| Cylindrical camera | `cam.cylindrical` | `geometry.py` camera part, `core/geometry.js`, `rectify.js` |
| AEB | `app.aeb` | `aeb/` |
| Model build, checkpoint, Loomy, sequence runner, mirror, MF, commands, 1v5r constants | `integ.ref` (private) | `run_capture` lifecycle, `scene_source`, `mirror`, `data_source`, `surround`, `cameras.py`, `egomotion.py`, `radar_frames`, `launcher` command table, `configs.py`, `mf_bridge/`, `training_logs/profiles.py`, `commands/*.sh`, `adapters/capture/profiles.toml` |

A second, public composition (`integ.demo` + the same domain plugins) proves the split: if it runs end to end with no
`integ.ref` installed, the product is independent.

## 10. Risks
- **Capture regressions** (danger zone 1): the runtime/tap split moves the most sensitive code. Mitigation: move
  behind interfaces *without* changing call order; bit-identity check per step on synthetic captures and on the A6000.
- **Over-abstraction**: Protocols for things with one implementation. Mitigation: a Protocol is added only where a
  second implementation exists or is planned in this plan (synthetic/demo integration counts), card by card, not
  all at once. Per-namespace schema semver stays dormant (all at 1.0) until a second task or model family exists.
- **Long migration**: mitigated by the strangler order in the plan; every phase is shippable on its own.
- **Legal**: the code split does not settle ownership (PR1).
