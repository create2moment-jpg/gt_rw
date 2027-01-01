# Settings

## What it answers
Where do I change a parameter of the workbench, which layer set the value I see, and how do I reset, share or
export it? Every tunable parameter is declared once (next to the code that uses it) and edited in one **Settings**
tab (W25, `docs/architecture/SETTINGS_DIAGNOSTICS_TRAINING_PROBE_DESIGN.md`).

## How to use (redesigned 2026-12-05, like System Settings)
1. Open **Settings** (left navigation). The sidebar lists the categories (Appearance, Player & Points, Cameras,
   Evaluation, Model Configs, Local AI, Memory & Disk, GPU, Protection, Server & Jobs, Developer); a number next to a
   category counts the values you changed. **Changed by you** (top) lists all of them. **Search** finds a setting in
   any category by its name, description, key or value (`changed` and `auto` are filters).
2. Each category shows its everyday settings in one card; the rest is folded under **Advanced**, sub-grouped
   (Filters, Sensor health, Read-ahead, Disk, Background jobs, ...). Small categories show everything.
3. Every row: name and a line of explanation on the left, the control on the right: a switch, segmented buttons,
   a menu, a number with its unit, tags (lists such as My configs: type and press Enter, × removes) or a text field.
   A value is checked and saved at once. A changed value gets a blue dot and **Reset**; "Takes effect after the
   workbench restarts / after reloading the page" appears only when it does not apply immediately. **Auto** marks a
   value chosen for this machine (hardware).
4. **ⓘ** (on hover) shows the technical details: the key, which layer set the value (default, auto, config file,
   user file, env, this run), the running value and the hardware recommendation with **Use it**.
5. **All runs / This run** (top right of Evaluation): per-run overrides of the open run.
6. Bottom of the sidebar: **Export… / Import…** (JSON, no data), **Re-detect hardware**, **Reset all…** (asks twice).

**Software Update** (top of the sidebar): the version this workbench runs and its branch, the new commits on the
upstream branch (checked every 30 min in the background, **Check now** at once), your local changes (kept; "Put my
edits aside" pulls with `--autostash`), **Update now** (`commands/05_update.sh` as a Run Control job, log on the page)
and **Restart workbench**. With **Restart and reload the workbench after an update** ticked (the default, remembered in
the browser) the button is **Update and restart** and does all of it: update, restart, reload. Before a restart the
version on disk is started once as a check; when it does not start, the running workbench stays and the page says why.
The page reloads only when the new server answers and sends its files; until then it says what it waits for, and so does the start screen of
every page (`frontend/index.html`), which opens the workbench by itself when it is back. A server that shows no sign of life for 60 s writes what it was doing to its terminal.
The restart stops the helper processes of the server and keeps its port; runs in Run Control keep going. An **Update · N** badge (or **Restart**) in the top bar of every tab leads here. Backend: `ext/update.py`
(`/api/x/update/status|run|restart`); starting needs Linux and a loopback-bound workbench, like Run Control.

**My configs** (Model Configs, `configs.favorites`): configs you use often appear first in every Config picker of
Run Control. Add one with the ☆ next to the picker, or type it here (suggestions from config_collection.py).

Precedence (later wins): `default < solution ([solutions.md](solutions.md)) < hardware (auto) < config/*.toml (repo) < user file < env GTWB_<KEY> < per-run`.

User file: `$XDG_CONFIG_HOME/gt_workbench/settings.toml` (Linux, else `~/.config/...`), `%APPDATA%\gt_workbench\settings.toml`
(Windows), or `GTWB_SETTINGS_FILE`. Plain TOML; editing by hand is fine, unknown keys are kept. The per-cache limits
(`resources.disk.*`, `resources.ram.*`, `resources.browser.max_mb`, `resources.prefetch.*` counts) stay in
`<cache_root>/settings.json` next to the cache they govern (same store as the Resources tab; one store, two views).

API: `GET /api/settings[?run=]`, `PUT /api/settings {values, run?}`, `POST /api/settings/reset {keys|group|all, run?}`,
`POST /api/settings/auto {keys}`, `GET /api/settings/export`, `POST /api/settings/import`, `POST /api/settings/schema`
(frontend declarations), `POST /api/settings/hardware/refresh`.

## Catalogue (where each key is applied)
| Group | Keys | Applied in |
|---|---|---|
| Appearance | `appearance.theme` (dark / light / auto), `.density`, `.emoji`, `.nav_order` (tabs in a section: usual / name), `.nav_icons` (sidebar: emoji / letters), `.progress_bar` | main.js, css/tokens + components.css, core/labels.js, components/ProgressBar.js |
| Plot and performance | `player.lidar.max_points`, `player.radar.max_points`, `player.decimation` (uniform / range-stratified / keep-in-boxes), `player.point_size`, `player.color_field.lidar/radar`, `player.filter.max_range_m / min_height_m / max_height_m / min_intensity / roi`, `player.sensors.disabled`, `player.bev_range_m`, `player.prefetch.frames_ahead/behind`, `player.play_speed` | tabs/ext/player.js, core/decimate.js, core/frameBuffer.js, main.js |
| Camera | `camera.view` (native / rectified), `camera.virtual_fov_deg`, `camera.virtual_width_px`, `camera.overlay.points/boxes` | core/rectify.js, components/ext/SensorCamera.js, glRectify.js, glPoints.js |
| Evaluation | `eval.score_thr`, `eval.match_dist` (URL `score=`, `dist=` override), `eval.dup_dist`, `eval.loc_max`, `eval.bg_dist`, `eval.fov_max_valid`, `eval.classes`, `eval.ignore_handling` | backend analysis.params_from_query (request defaults, per run), core/filters.js defaults |
| Local AI | `ai.base_url` (loopback only unless `ai.allow_remote`), `ai.model`, `ai.timeout_s`, `ai.health_timeout_s`, `ai.max_context_chars`, `ai.temperature`, `ai.max_tokens`, `ai.retrieval.*` | ext/insights.py (config/ai.toml is the repo layer) |
| Resources | `resources.cache_root` (restart), `resources.disk.*`, `resources.ram.*`, `resources.browser.max_mb`, `resources.prefetch.*` | resources/config.py, resources/api.py (live), core/frameBuffer.js |
| GPU | `gpu.vram_budget_mb`, `gpu.replay_batch`, `gpu.precision`, `gpu.torch_compile` | targets of the hardware layer; consumers: live replay / probes |
| Guard | `guard.mode` (advise / auto / auto_aggressive), `guard.pinned` | backend guard; the browser's own auto-adjustments (components/AdvisoryTray.js) |
| Server | `server.port` (restart; `--port` and `GTWB_PORT` win), `server.workers` | startup.py |
| Model configs | `configs.collection_path` (the `config_collection.py` read for every Config picker; empty = the reference's), `configs.show_deprecated` | configs.py (Run Control catalog, `/api/x/launcher/configs`) |
| Advanced | `advanced.debug_logging`, `advanced.diagnostics_window`, `advanced.perf_overlay`, `advanced.request_timeout_s`, `advanced.health_poll_s` | server.py, diagnostics/timing.py, main.js, api/client.js, core/health.js |

Rectified camera: each virtual pixel is a ray of a pinhole camera with the same pose; its colour is the native
image at the cylinder / deformed-cylinder projection of that ray (WebGL2 fragment shader, CPU map without WebGL2).
Projected points and boxes use the same virtual intrinsics, so straight lines (poles, lane edges, lidar rings on
walls) are straight.

## What it needs
The backend for persistence (mock mode keeps frontend keys in localStorage).

## Safety of writes
Every settings write (`PUT /api/settings`, `POST reset | auto | import | schema | hardware/refresh`) must send
`Content-Type: application/json`: a JSON body forces a browser preflight, so a cross-site form cannot send it. On a
loopback-bound workbench (the default, SSH tunnel) the loopback Host and Origin rules of Run Control apply too. On a
workbench bound to another address only the JSON rule applies, so saving keeps working. Reading is unchanged.
Settings matter for safety because `model.checkpoint_roots` decides which folders the Run Control file browser may show.

## Limits
- `server.workers` and the GPU keys are declared for the hardware layer; their consumers live outside this tab's
  code (guard / live replay).
- The rectified view adds ~90 ms per frame switch with five cameras (texture upload; native ~100 ms, rectified
  ~200 ms warm on real_dyo_gt_tiny_test); it is off by default. The vertical extent follows the native image
  (up to ±80°), so wide-angle TV cameras give tall virtual images.
- Keys in `config/cache.toml` mask the hardware layer until "use auto" is chosen per key.

## Related
`features/diagnostics.md`, `features/resource_management.md`, `features/remote_access.md`,
`backend/gtdebug_backend/settings/`, `frontend/js/core/settings.js`, `frontend/js/core/settingsSchema.js`.
