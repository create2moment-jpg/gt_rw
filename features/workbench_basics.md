# Workbench basics ✅

## What it answers
How to start the workbench, choose runs, sequences and frames, and move around quickly.

## How to use
1. From the workspace root, start the backend:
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
2. Open `http://127.0.0.1:8765/`.
3. Top bar:
   - **Run** (A) and **B**, the comparison run used by Overview deltas and Compare
   - **Sequence**, numbered; ‹ › previous / next sequence, 🎲 a random other one
   - **Frame** (slider, play, step)
   - **Layer** L0…L3, the decoder layer shown in layer-aware views
   - On the right, a small chip summarises the last frame: time, size, a stacked bar of where the time went
     (storage, CPU, GPU, network, render) and the bottleneck; hover lists each request. While a frame loads it shows
     MB/s and the ETA, and a thin line under the bar fills when the size is known. A narrow window puts the bar on two
     rows instead of hiding controls.
4. **Left sidebar:** the tabs are grouped by what you do. Each section header collapses its group, and the
   choice is remembered in this browser; the section holding the open tab always stays open.
   - **Run:** Run Control
   - **Results:** Scorecard, Weak spots & queries, Scenarios, Capture overview, Detections, Compare, Tracking, Flight Recorder
   - **Debug & explain:** FP / FN Investigation, FP Backtrace, Sparse Internals, What-if, Insights & AI
   - **Model internals:** Queries, Slot groups, Sampling Microscope, Self-attention, Feature maps
   - **Data:** Sensor Player, Query & Cohorts
   - **Training:** Training & Loss, Training timeline
   - **Workbench**, at the bottom: Sessions, Resources, Settings, Diagnostics

   Number keys 1-0 still open their tabs; the key is shown on the right of the tab. The icons are emoji, or two-letter
   tiles with `appearance.nav_icons = letters`. Below 1280 px width only the icons show.
5. **Linked selection:** click any detection, GT box, query or track. The right-hand **Inspector** and every tab follow that selection.
6. **The URL holds the full state** (`#/<tab>?run=…&frame=…&det=…`), so a link reproduces exactly what you see.

| Key | Action |
|---|---|
| `←` / `→` (Shift: ×10), `Home` / `End` | Frame |
| `Space` | Play |
| `[` / `]` | Decoder layer |
| `1`…`9`, `0` | Tabs |
| `/` | Search in the current tab |
| `Esc` | Clear selection |
| `b` | Bookmark |
| `t` | Dark/light theme |
| `?` | Help |

BEV views zoom with the wheel only after you click them, or while holding Ctrl.

The ego vehicle is drawn in every BEV view as a stylised premium coupé-SUV silhouette (Q8-like proportions, about 4.99 x 2.00 x 1.71 m, champagne metallic body, dark glass, octagonal grille shape, headlights and a tail light bar), built in code. The ego origin is the rear axle, so the car reaches about 1 m behind and 4 m ahead of the ring centre. It changes with the zoom: a small chevron when zoomed far out, a plan outline with glass and a heading tick at medium zoom, wheels, mirrors, grille and lights when zoomed in. Settings (Appearance): `appearance.ego_style` (Car, or Simple marker for the old triangle / dot), `appearance.ego_dims` (length, width, height, wheelbase in metres; empty = 4.99, 2.00, 1.71, 3.00) and `appearance.ego_origin` (Rear axle, or Box centre). The shape is drawn by `frontend/js/components/egoModel.js`; it is visual only (the backend ego footprint used for self-return masking is unchanged).

## What it needs
At least one bundle in `artifacts/runs/`: a captured run ([model_capture.md](model_capture.md)) or a synthetic run ([synthetic_runs.md](synthetic_runs.md)). Without a backend, `?mock=1` serves built-in mock data.

## Limits
- Single user, localhost only.
- No authentication.

## Related
- `frontend/README.md` (modules, how to add a tab)
- `backend/README.md` (API)
- `schemas/README.md` (bundle format)

## Run menu (top bar)

The button behind **run** opens every run you can look at: nights, rehearsals, captures and the original data, newest first and grouped by day.

- **Search:** a day (`today`, `31 dec`, `2026-12-31`), part of a name or a config. The chips choose one kind; **Newest first** turns the order round.
- **A row** shows time, config, kind and size: sequences and frames of a capture, recordings with results of a night.
- **Details** (`›`, or the → key): id and output folder with *Copy*, *Delete…* and, for a night, *Scorecard*.
- **A click on a night (or Play)** opens the Sensor Player on the original data with *Sensor state* on and only the boxes of that night in *Models*. The sequence list at the top then holds only the sequences that night has results for, and the top bar names the night. Choose *Original data* in the menu to see every sequence again.
- **Select** ticks several captures (*Select all* takes what the search and the chosen kind leave) and moves them to the trash together. Nights are left out on purpose: they go one by one. A capture that is pinned, used by a saved session or looks live cannot be ticked; the reason is on hover, and the Storage page can force it.
- **Delete…** moves to a trash, with *Undo*; later it can be restored on the Storage page. The space is free once the trash is emptied ([storage.md](storage.md)). Original data, a running night and the capture on screen cannot be deleted. A rehearsal goes with its work folder; rehearsals with the same name and results folder share one folder, so they are one row.

Code: `frontend/js/tabs/ext/run_menu.js`, `run_menu_logic.js`, `night_menu.js`; `backend/gtdebug_backend/night_results.py`.
