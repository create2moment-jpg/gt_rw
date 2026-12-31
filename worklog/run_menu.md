# Run menu: find, play, open and delete a run (register)

Started 2026-12-31. State of the code before: v5.410. Goal: the owner finds a run by day or name, sees what it is, and plays last night's results in one click.

## What the owner said
- "I don't see anything to play from the last night run, I'm confused" (the menu lists the night, choosing it opens the Scorecard; its boxes play on "Original data" with **Models** on).
- Search bar on top: list the runs of a given day, sort by date, other filters.
- More metadata: number of sequences or something useful; the output folder too. "Slight redesign with fable might be needed not to make it cluttered".
- An option to delete the data.
- General taste: calm, Apple-like, 80-20, short plain words, nothing cluttered, everything fixable from the GUI.

## Decisions
1. The native `<select>` for run A becomes a button that opens a popover with a search field, filter chips and a list. Run B and the sequence stay native selects.
2. Kinds: night, rehearsal, capture (with a model), sensor data only (`capture_level` "sensors"), original data. Newest first by default.
3. A night has **Play** (primary: Sensor Player, original data of its split, Sensor state on, Models on with this run only) and **Scorecard**. A click on the row plays when the Sensor Player is open, else it opens the Scorecard.
4. Delete = move to a trash, restorable. A capture: the existing routes of Storage (`storage_api.js`: trash / restore). A night: the new routes below. Never: original data, scene facts, a run that is live, pinned or on screen now.
5. The full output folder is in the details of the chosen row (with Copy), not in every row.

## Contracts
Existing: `GET /api/runs` rows (run_id, created, source_kind, capture_level, config_name, task_id, num_sequences, num_frames, storage, error). `LauncherApi.runs()` rows (name, command, status, exit_code, started, facts).
New (backend, main session), all in `/api/x/launcher/`; the gate of the file browser for reading, that of `delete` for changing:
- `GET nights` -> `{"nights": {"<run name>": {"folder", "recordings", "evaluated", "left_out", "frames", "boxes", "models": [names], "can_delete": bool, "why": ""}}}`. Unknown = null. Cheap: only `night/state.json`.
- `POST night_trash {"run", "dry_run": true}` -> `{"run", "folder", "bytes", "complete", "dry_run"}`; `dry_run: false` moves the folder to `<its parent>/_trash/` and adds `"trash_id"`.
- `POST night_restore {"run", "trash_id"}` -> `{"folder"}`.
- `GET night_trash` -> `{"items": [{"trash_id", "run", "folder", "bytes", "trashed"}], "count", "bytes"}`; `POST night_trash_empty {}` = preview with `"token"`; `{"confirm": token}` deletes exactly these for good.

## Status
- [x] Frontend (Fable): `frontend/js/tabs/ext/run_menu.js` + `run_menu_logic.js`, `night_menu.js`, `overnight_open.js` (playResults), `main.js` (button, toast with Undo), `css/mac.css`, `tests/frontend/test_run_menu.js`, `test_night_menu.js`, `tests/frontend/main.js`. Browser on a test server (8843): 85 suites 1421/1421 without `test_docs.js` (its `docs.figure` test did not end in a background tab; not looked into); the two menu suites 50/50. Not committed. Open: the Scorecard hides the run field (`[data-store-subject]`, layout.css), so the menu is not reachable there; a night that is shown in the player now can still be deleted; Play was only checked against stand-ins, not real results.
- [x] Backend (main session; 7 new tests, launcher tests pass) and the trash card on the Storage page (64 browser tests pass): `backend/gtdebug_backend/night_results.py`, `ext/launcher.py`, `launcher_api.js`, `tests/backend/test_night_results.py`
- [x] Looked at on a demo night with real matched boxes: Play, Scorecard, Delete, Undo, Storage card. The Scorecard keeps the menu ("Choose a run"). 154 browser tests. Docs: `features/workbench_basics.md`

Next action: none here; the owner tries it on the A6000 with the real nights.

Not looked into: the full browser page stopped in `test_docs.js` (`docs.figure`) in a background tab. Known limit: nights come from the newest 60 rows of Run Control.
