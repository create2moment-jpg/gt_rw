# Storage

**What it answers:** What uses the disk (runs, caches, checkpoints), and how do I remove old evaluations without losing something I still need?

**Status:** 🟡 built and tested on temporary folders and in the browser test page (2026-12-20). Not yet run against the real runs folder on the target (see "First run on the target").

Tab **Storage** (Workbench section), setting `storage.enabled` (default on; off = the routes answer 404). The workbench works the same without it.

## The results store
The card **Results store** shows the one folder with the scene facts, the boxes of the models and their matching ([STORAGE.md](../docs/architecture/STORAGE.md)): original data → scene facts → matching ← model boxes, with counts and sizes, then one block per model with a line per import. *not ready* means that the boxes are not connected with the labels yet; **Prepare** does that (it asks first; do not start it while a night run adds sequences). **Show sequences** opens the list of the player with this model ticked, **Scores** opens Query & Cohorts, the pencil keeps name, role and a note of up to 300 characters on this computer. **?** explains the store in one minute, **ⓘ** shows the folder. Nothing is deleted from here.

**Own folder …** beside an import copies that run into a results folder of its own (the form in Run Control opens, nothing starts yet). When the results folder of one model is open, the card shows that folder, with the scene facts of the store it is linked to.

**A new version of the dataset:** build the scene facts again with the new version number into the same store; only sequences that changed are computed (keep the old version of the dataset in its folder for that first build). When the store then holds versions with different data, one line says so, **What changed** tells the new, gone and changed sequences and the labels per class, and an import whose scores belong to older data says it. **Prepare** connects its boxes with the new labels; when sensor data changed too, the model has to run again. Two models are compared on one version only.

How **What changed** counts:
- **Which is older:** the number of the dataset decides; the build time only where a number is missing or the same. Version 13 built after 14 is still "before". The workbench itself keeps using the last complete build; when that is not the newest version, the card says *In use here: ..., not the newest* and offers **Use version N**. Player, GT quality, matching and scores then all work on that version; models matched with the other one need **Prepare** once (no GPU). One small entry is written, nothing is changed or deleted. Not possible while a run writes to the store, and not in the results folder of one model, which belongs to one version.
- **Frames are counted apart:** labels of a frame that only one version has are no "new" or "gone" labels. A sequence whose frame times all differ is *not compared, other frame times*.
- **Sensor data not compared:** when the labels come from another label processor, or the sensor facts were calculated in another way, a change of radar, camera or lidar data cannot be seen. Sequences with equal labels are then not called "the same".
- The results folder of one model shows the versions of the store it belongs to. A comparison that takes longer than *Time limit of the metrics* (settings) is stopped and says so.

The numbers come from the descriptions in the store (`GET /api/x/result_layers/catalogue`, one request). Only the size on disk and the line *Also here* (fast copy, export, night work folders beside the store, older versions and unused files) come from the scan, which gives the store a fifth of its time limit; a store inside `artifacts/` is not counted there a second time. Without a store, without scene facts or with the plug-in off, the card says what is missing and opens the place to fix it.

## What uses space
A **capture** is a deep recording of one model on a few sequences, made with this tool (a run bundle; the routes and settings still say *run*).

The tab measures the runs folder of the workbench (the folder it lists, `--runs-dir`, default `artifacts/runs`) with a **background scan** (button *Scan now*; the first visit starts one). A scan is bounded (`storage.scan_timeout_s`, default 120 s): runs it did not reach show "not measured". The result is kept, so the tab opens at once.

Per run: size split into **tensors**, **sensor points** and **patches** (both live inside the tensor blobs, so they are *estimated* from a sample of the tensor indexes), **camera images**, **frames** (detections, GT, calibration), **manifest**, **recorder** files and **other**; created time; last opened (see limits); checkpoint, config, capture level, frames and sequences; pinned / protected. Totals per part and **per checkpoint**.

Read-only information (never deleted from here): the data cache folders (the persistent results tier and the jobs cache are the folder `objects`), the other `artifacts/` folders of the workspace, the folders of `model.checkpoint_roots` (weight files only) and the Model Forensic download folder (shown only when that add-on is found; Storage works without it). The one exception is the button **Clear cache** on the `objects` data cache: it calls the data cache's own clear (`namespace:derived`); everything in it is recomputed on demand.

Free space of the runs drive is shown at the top, with a warning below `storage.warn_free_gb` (default 20 GB).

## Cleaning up
- **Pin** keeps a run from removal. Pins are stored in `artifacts/storage/state.json` in the workspace, never in a bundle.
- **Protected** runs cannot be moved to the trash or slimmed: pinned ones, runs whose id appears in a saved session, and **live** runs. A run is live when `progress.json` says "running" (at any age: a crashed capture leaves it), or `manifest.json` or the frame folders changed in the last 10 minutes (the capture flushes the manifest every 10 frames; a default capture writes no `progress.json`). A finished capture therefore counts as live for 10 minutes, and so does a run you just slimmed. For a stalled capture you know has stopped, the row offers **Force trash…** (explicit warning); force never overrides a pin or a session. Unpin (needs the launch gate too) or delete the session to free a run.
- Limits of the session check: the run id must appear as a whole JSON string in the first 6 MB of a session file; an id stored in another form (inside a path, escaped) is not seen. Pin what you want to keep.
- A folder is only moved or slimmed when it is a valid bundle: the manifest passes the Store's validation and its `run_id` is the folder name. The runs folder itself must not be a drive root, the home folder, the workspace, the reference project or a git checkout.
- Pins are saved atomically (temp file, fsync, rename). If `state.json` cannot be read the routes answer 409 and leave it alone: fix or delete it by hand.
- **Move to trash** is one atomic rename to `<runs folder>/_trash/<run id>__<UTC time>/` plus a small `trash.json` (original path, time, size). Nothing is copied: if the trash would be on another drive the move is refused. Other tabs stop listing the run at once. **Restore** moves it back and refuses when a run of that name exists again.
- **Empty trash** is the only permanent delete. The dialog lists the run ids, the count and the bytes and says it cannot be undone. The sizes are measured fresh (a completed walk; an incomplete one blocks the delete and is named). The request carries the preview's entry ids and a token, a sha256 over the sorted `trash_id:bytes` of exactly those entries: a changed entry, a new entry, another selection or a replay deletes nothing, and `ids: []` means nothing. It deletes only those entries, only inside `_trash`. `_trash` must be a plain folder: a link or junction there (or as an entry or run folder) is refused, and links are never followed or counted.
- **Results of nights** have a trash of their own: `_trash` beside the results folder of the night (one rename, nothing is copied). Only a folder that an overnight run says it wrote, named by date and time and with `night/state.json`, can go there, never a running one; so scene facts, original data and folders you chose yourself cannot be deleted this way. A rehearsal has no date in its name: the folder made for it (`<results>…_rehearsal` with `store.json`) goes together with its work folder, and both come back together. The card *Trash: results of nights* appears when something is in it: *Restore*, or *Delete for good* after a confirmation with names and size (`backend/gtdebug_backend/night_results.py`).
- **Slim** removes `tensors/` and `images/` of a run and keeps frames (detections, GT), the manifest and the recorder files. It shows what it frees first (an incomplete size walk refuses) and asks for confirmation, and it **cannot be undone**. `manifest.source.slimmed` is written (atomically, fsync) first as `{state: "pending", removing, bytes}` and at the end as `{state: "done" | "partial", removed, bytes, time}`; `manifest.json.preslim` is kept until the slim has finished. Leftovers of an interrupted slim (`tensors.__slim_*`) are counted and a second slim finishes them. Slimmed runs still load; what needs tensors (Queries, attention, feature maps, explain, studies on tensors, sensor point clouds) or images (camera views) shows its usual "no tensors / no image" state. Use the trash when unsure.

## What is never touched
Anything outside the runs folder: checkpoints, Model Forensic downloads, caches (except the one *Clear cache* above), sessions, the reference project. Run ids are checked with the Store's rule, every path is resolved and must be a direct child of the runs folder (or of `_trash`), and symbolic links are never followed.

## Safety rules of the routes
All POSTs: same-origin and `Content-Type: application/json`. Trash, restore, empty trash, slim and clear cache also need the **launch gate** (loopback bind, or `GTWB_ALLOW_LAUNCH=1`): on a LAN-bound backend they answer 403. Pin and scan are open to the same-origin guard only.

## Limits
- "Last opened" is *seen loaded at a scan* (the Store does not record opens); empty until the run was loaded at a scan.
- Runs of the data cache's attached bundle folder are not managed here; the launcher's command logs (`COMMAND_RUNS_ROOT`) appear only as folder sizes under `artifacts/`.
- A trash move can fail on Windows while a file of the run is open (the tab says so; close the run's tabs and retry).
- Trash, restore, empty trash and slim run one at a time (one lock) and re-check protection right before acting. The lock covers **one backend process only**: do not run two backends on the same runs folder at once (a second process, or a command line tool moving runs, is not serialised with it).
- The runs folder must not be, contain or lie inside the places that matter: it is refused when it is a drive root, home or a folder above it (for example `C:\Users`), the workspace or a folder above it, the reference project, or anything inside the reference project. A folder inside the workspace (the default `artifacts/runs`) is fine; a `.git` directly in the runs folder refuses it unless it is inside the workspace.
- A slim does not lock itself out: the manifest it just wrote is not counted as 'live' (its `source.slimmed.finished` time matches the file). Slim of a run that looks live can be forced like the trash (warning dialog first); the original `manifest.json.preslim` of the first attempt is never overwritten by a retry.
- The tab hides itself when `storage.enabled` is off (a probe at start; reload the page after changing it).
- The capture writer has no "finished" marker in the manifest and no `.writing` pid file; BACKLOG W44 asks for one (a precise live check).
- Not built: "free: N GB" in Run Control's disk estimate (the files are being changed by the capture fix; BACKLOG W44).

## First run on the target
Scan the real runs folder; move a throw-away run to the trash and back; slim a copy of a real run and open it in Overview / Detections.

## Related
Decision [0011](../docs/decisions/0011-storage-cleanup.md); Model Forensic bridge [mf_bridge.md](mf_bridge.md); data cache [resource_management.md](resource_management.md).
