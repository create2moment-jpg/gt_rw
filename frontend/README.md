# GT Observability Workbench: frontend

A build-free web UI (native ES modules, HTML, CSS, Canvas 2D) for investigating captured runs of any Loomy sparse-detection config (GT is one of them, see "Config-agnostic" below). There is no npm and no CDN: everything here runs offline. All files start with `// @ts-check` and carry JSDoc types, so they can later be checked with `tsc --checkJs` (see the upgrade path).

## Run

From the workspace root:

```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --help
```

```bash
# Linux (target platform): the workspace environment (uv sync -> .venv, includes numpy)
.venv/bin/python -I -B backend/run_backend.py --port 8765
```

```powershell
# Windows (dev box)
.venv\Scripts\python.exe -I -B backend\run_backend.py --port 8765
```

Without the workspace environment the backend still runs on the plain standard library
(`python3 -I -B backend/run_backend.py`, Windows `py -3.13 -I -B backend\run_backend.py`): the sensor player then
uses its stdlib fallback (same results, real 380k-point lidar frames are several times slower to switch).
RAM budget for all backend caches: `config/cache.toml` `[ram] max_mb` (default 4096) or env `GTWB_RAM_MAX_MB`.

Then open `http://127.0.0.1:8765/`. The backend serves this folder at `/` and `/static/`. Generate the synthetic runs first if `artifacts/runs/` is empty (see `backend/README.md`).

Mock mode, which works without the backend: `http://127.0.0.1:8765/?mock=1`, or any static server with `?mock=1`. Add `&profile=` to pick the simulated model:

| `profile` | Runs | Model |
|---|---|---|
| `gt` (default) | `mock_baseline`, `mock_variant_prio` | 896 learned + 256 memory, 4 layers, P = 1, no cross-attention weights, notes F-10/F-12/F-13/F-32 (schema 1.1) |
| `legacy` | `mock_legacy_v10` | same model as a schema 1.0 manifest; `/profile` answers 404 |
| `release` | `mock_release_a`, `mock_release_b` | 512 learned + 64 radar + 192 memory, 3 layers, P = 4, `xattn_w`, `aux_detections` |
| `nontemporal` | `mock_nontemporal_a`, `mock_nontemporal_b` | 600 learned, no memory, no self-attention, tracks route returns `{unavailable}` |
| `all` | every run above | for cross-config Compare |

## Module map

| Path | Role |
|---|---|
| `index.html` | App skeleton, keyboard help dialog. Assets resolve under `/static/` via `<base>` |
| `css/tokens.css` | Design tokens (colours, spacing, fonts) for dark (default) and light themes |
| `css/base.css`, `layout.css`, `components.css`, `tabs.css` | Base styles, app grid, reusable components, per-tab layouts |
| `js/main.js` | Boot: run discovery, top bar, navigation, lazy tab mounting, inspector, timeline, URL sync |
| `js/core/store.js` | Single linked-selection store (`run`, `runB`, `seq`, `frame`, `layer`, `selectedDet/Query/Track/Gt`, `filters`, `session`) with slice subscriptions |
| `js/core/router.js` | Hash routes `#/<tab>?run=...&frame=...`, preserving state across tabs and reloads |
| `js/core/selection.js` | Linking rules: detection → query slot → track; following a selection across frames |
| `js/core/frameIndex.js` | Per-frame lookups (det, gt, slot ↔ detection) and frame stepping; `modelInfo` (model facts + resolved profile) |
| `js/core/profile.js` | Config-agnostic profile: `resolveProfile` (schema 1.0 defaults / 1.1 fields), slot helpers, tensor rank rules, capability gating, view → note mapping |
| `js/core/tensors.js`, `f16.js` | Typed-array views over the frame blob by tensor name; manual f16 decode |
| `js/core/geometry.js` | Box corners, rotated BEV IoU, cylindrical camera projection (mirrors the model) |
| `js/core/filters.js`, `keyboard.js`, `colors.js`, `events.js`, `util.js` | Filtering and search, shortcuts, palettes, event bus, LRU/debounce/format helpers |
| `js/api/client.js` | HTTP client: caching, in-flight de-duplication, AbortController channels, error envelope |
| `js/api/data.js` | Typed data layer over the client (frames + tensors per frame, summaries, tracks) |
| `js/api/mock.js` | Contract-shaped mock backend for standalone development (`?mock=1`) |
| `js/components/BevCanvas.js` | BEV view: zoom/pan, spatial-grid hit testing, rotated boxes and points |
| `js/components/CameraView.js` | Camera image with projected 3D boxes and sampling points |
| `js/components/Timeline.js` | Frame timeline and track lanes |
| `js/components/DataTable.js` | Sortable, searchable, virtual-scrolling table |
| `js/components/Inspector.js` | Right panel: the selected detection/query/track everywhere |
| `js/components/evidence.js` | Evidence cards shared by Investigation and other tabs |
| `js/components/charts.js`, `scene.js`, `ui.js` | Canvas charts, BEV scene assembly, DOM helpers (`h`, badges, loading/error boxes) |
| `js/tabs/registry.js` | Tab list (id, label, key, lazy `import()`) |
| `js/tabs/*.js` | One module per tab, each exporting `mount(host, ctx) → { unmount }` |

## Tabs

| Key | Tab | What it answers |
|---|---|---|
| 1 | Overview | Run metadata, totals with deltas against run B, per-class table, calibration (correlation) |
| 2 | Detections | BEV + camera views, TP/FP/FN filters, detection table with slot type and track |
| 3 | FP / FN Investigation | Ranked errors → evidence: nearest GT/IoU, hypothesis badges, decoder-layer evolution, query origin and lineage, sensor contributions, sampling points per layer, self-attention partners, similar errors |
| 4 | Queries | All slots by slot group, learned reference-point coverage vs GT, per-slot history |
| 5 | Slot groups (id `learned-vs-tracked`) | Two slot groups side by side (default learned vs memory; label from the profile, e.g. "Learned vs Memory") |
| 6 | Sampling Microscope | One query: all P sampling points per layer in BEV and in all cameras, per-point camera validity, contribution bars |
| 7 | Self-attention | Top-K attention partners per layer (head-averaged), duplicate-pair mutual attention |
| 8 | Tracking | Track lanes with births, explicit deaths, evictions, ID switches; per-track history |
| 9 | Compare | Run A vs B on the same frame: improved / regressed / appeared / disappeared; works across configs (detections only, with a warning) |
| 0 | Sessions | Save/load investigations (server), export JSON and Markdown, bookmarks, hypothesis verdicts |

Labels on every card: **observation** (computed value), **correlation** (statistic over many objects), **hypothesis** (suggested explanation). Only observations are facts.

## Config-agnostic (schema 1.1, decision 0002)
Nothing config-specific is hard-coded: slot counts and ranges, memory size, sampling points, embed dim and model knowledge come from the run.

- **One resolver.** `resolveProfile(manifest, {server, hasAttention, numSlots})` in `js/core/profile.js` returns slot groups, capabilities, notes, `configName`, `taskId`, `headType`. 1.0 manifests get the spec defaults: `learned [0, num_learned_queries)` + `memory [num_learned, +num_memory_tokens)`, `temporal_memory = num_memory_tokens > 0`, `self_attention` from the first frame's tensors. `GET /api/runs/{run}/profile` is optional: `DataService.serverProfile` caches it per run and treats any error as absent; it only fills fields the manifest lacks.
- **Slot kinds.** `q.slot_type` codes 0 learned, 1 memory, 2 radar, 3 other, each with its own colour token (`--learned`, `--memory`, `--radar`, `--slot-other`). Memory slot j of the next frame is `memory.start + j` (radar groups may sit between learned and memory).
- **Rank rules.** `pointAxis` / `perPoint` / `reducePoints`: `sample_point`, `cam_uv`, `cam_valid`, `sensor_norm`, `xattn_w` have a point axis at dim 2 when their rank is base + 1. Views draw every point (`s<layer>.<point>`) and show per-point validity (`k/P`).
- **Top bar.** `config_name · task_id` chip for run A (⚠ when run B is another config); run selector entries show the config from `/api/runs`.
- **Aux heads.** `aux_detections` are drawn as a toggleable overlay ("aux heads") in the Detections BEV (boxes with a centre) and cameras (`box2d` rectangles); display only.

### Capability gating

| Capability | Missing → |
|---|---|
| `temporal_memory` | Tracking tab dimmed and shows an explanatory empty state; no lineage, track ids or "kept in memory" rows in evidence cards; no previous-frame memory hints |
| `self_attention` (false) | Self-attention tab dimmed with an explanation (unknown on 1.0 bundles: the tab checks the tensors) |
| `cross_attn_weights` (+ `q.layer.xattn_w` captured) | present: sensor card shows "weights (model)" (summed over points); absent: norm share with the note that the model has no cross-attention weights |
| ≥ 2 slot groups | Slot-groups tab dimmed with an explanation |
| `num_sampling_points` | read from tensor ranks; falls back to the capability |

Gated tabs stay reachable (URL compatibility); the nav dims them and the tooltip gives the reason. Pure gating logic: `tabGate`, `tabLabel`, `sensorView`, `hasLineage`.

### Model notes
Notes (`manifest.model.notes`, from the capture profile) are data, not code. The Overview "Model notes" card lists them; views show a contextual badge (hover = note text) only when a note with the mapped id exists, via `noteFor(profile, viewKey)` and `VIEW_NOTES`:

| View key | Note id |
|---|---|
| `tracking.eviction`, `investigation.eviction` | F-32 |
| `sampling.points`, `sensor.contributions` | F-12 |
| `sensor.out_of_view`, `microscope.validity` | F-10 |
| `decoder.refinement` | F-13 |

Without notes every view stays neutral. To relate a new note to a view, add an entry to `VIEW_NOTES`.

### Backend response assumptions
- `/api/runs` entries may carry `config_name`, `task_id`, `head_type` (optional).
- `/api/runs/{run}/tracks/{seq}`: a plain list, or `{unavailable: true, reason, tracks?}` (`normalizeTracks` in `tabs/tracking.js`).
- Queries route: P > 1 arrays and `xattn_w` are accepted; the UI reads per-query data from tensors and uses the route for lineage.

## Keyboard
`←`/`→` frame (Shift: 10), `Home`/`End`, `Space` play, `[`/`]` layer, `/` search, `Esc` clear, `1`…`0` tabs, `b` bookmark, `t` theme, `?` help. BEV views zoom with the wheel only once clicked (focused) or with Ctrl held, so page scrolling is never trapped.

## Adding a tab
1. Create `js/tabs/<name>.js` exporting `mount(host, ctx)` that returns `{ unmount() }`. Subscribe to store slices with `ctx.store.subscribe(fn, selector)` and unsubscribe in `unmount`.
2. Register it in `js/tabs/registry.js` (id, label, key, `load: () => import('./<name>.js')`).
3. Add styles to `css/tabs.css` and pure-logic tests to `tests/frontend/`.

## Tests
Open `http://127.0.0.1:8765/tests/frontend/index.html?base=/static/` with the backend running. The page title shows `PASS n/n`. See `tests/frontend/README.md`.

## Upgrade path (needs approval to install Node.js: roadmap blocker B3)
Vite + React + TypeScript, keeping the store, the data layer and the module boundaries. Tabs map one-to-one to route components, and the canvas components wrap unchanged. Run `tsc --checkJs` first to turn JSDoc into type errors, then migrate module by module.

## Verified, config-agnostic (2026-11-29)
- Frontend tests: 85/85 pass (new suite `test_profile.js`).
- Mock mode `?mock=1&profile=all`: all 10 tabs load without console errors for `mock_release_a`, `mock_nontemporal_a`, `mock_legacy_v10` and `mock_baseline` (B = `mock_release_a`, cross-config warning shown). Not yet checked against the real backend's 1.1 routes.

## Verified (2026-11-29)
- **All tabs:** all 10 tabs load without errors in the in-app browser on `synthetic_baseline`/`synthetic_improved`.
- **Linking:** linked selection updates the inspector, query, track and microscope views.
- **Themes:** dark and light themes both work.
- **Fixes made during verification:**
  - boot crash when the URL started on a non-default frame (`main.js` temporal dead zone)
  - BEV wheel trapping page scroll
  - truncated investigation error list
  - asset 404s on first load
