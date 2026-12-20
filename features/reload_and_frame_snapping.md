# Reload data and frame snapping

## What it answers
- A new eval or bundle was written while the workbench is open: how do I see it without restarting the backend or losing my place?
- The URL (or a bookmark, or another run) names a frame that the sequence does not have: why does it not fail?

## How to use
- **Reload data** (the ⟳ button in the top bar, or `Shift+R`): scans the runs folder again, reads the current run's manifest again, drops the browser's caches (manifests, frames, tensors, profiles, the frame buffer) and rebuilds the open tab. The selected run, sequence, frame and selection stay where they are still valid; a run that vanished falls back to the first valid one. The backend is not restarted and needs no call of its own: `GET /api/runs` lists the runs folder on every request, and a run whose `manifest.json` changed is re-opened by the store. Code updates are Settings > Software Update; this button is for data only.
- **Frame snapping**: whenever run, sequence or frame change (a URL, `#/...?frame=0`, the run or sequence selector, a bookmark, a session) the state is corrected to a frame that exists, in the same update, before any view loads: before the range gives the first frame (a capture that starts at frame 37 turns `frame=0` into 37), after it the last, in a gap the nearest. Applied centrally in the store (`setNormalizer`, `core/frameIndex.js normalizeNav`) from the manifest the data service already loaded; a run whose manifest is not loaded yet is corrected right after it arrives (`ensureValid`), and choosing a run in the selector loads its manifest first.
- A view that still hits "sequence ... has no frame N" (404) shows **Go to first frame** next to Retry.

## What it needs
Nothing special. Works on any run.

## Limits
- Frames written into a run while it is open (a live capture) appear after Reload data, not on their own.
- Snapping picks the nearest frame; it does not tell you that it moved (the frame box in the top bar shows the real one).

## Related
`frontend/js/core/reload.js`, `frontend/js/core/frameIndex.js`, tests `tests/frontend/test_nav_reload.js`.
