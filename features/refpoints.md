# Ref points (reference-point distribution)

**What it answers:** Where do the queries sit in the ego frame, and where do the confident ones sit? The tab shows the distribution of the
metric reference point of every query (`q.ref_point`, ego frame, metres, used by all decoder layers) per slot group, for the whole run and for
each sequence, so a sequence with an unusual spread (a different scene, a broken capture, radar queries piling up in one place) stands out.

**Status:** built and tested on crafted tensors and on synthetic runs (`tools/synth/make_synthetic_run.py`). Not yet run on real recordings.

## How to use
1. Choose the run in the header and open **Ref points** (section "Inside the model", after Slot groups). The tab first asks the backend what the
   run can show (cheap), then starts the background job; progress is shown, the result is cached, **Recompute** ignores the cache.
2. **Scope:** *Whole run*, or *One sequence* (the sequence of the header; the select next to it changes it). A sequence is overlaid on the whole run
   in the histograms (each as a share of its own points) with one number for how different the two distributions are.
3. **Score:** *all queries* (default: where the queries are), *>= run threshold* (the header's score threshold) or *custom*. The filter is the
   **final decoder layer** score `q.layer.score[-1]`: the confident queries only.
4. **Group:** all / learned / tracked / memory without an active track / radar. **include parked radar slots** is only offered when the run has a radar group.
5. Read: bird's-eye heatmap of the group (ego car at the origin, x forward = up, y left = left, as the Detections BEV; dashed rings every 50 m;
   dashed amber lines = the metric FOV sector edges), stats table, FOV shares, the four groups side by side (own colour scale or one shared
   scale in "share of the group's points per cell"), histograms of range, azimuth, x, y and z, and the per-sequence overview. *log* colour keeps
   rare cells visible next to the fixed anchors that every frame hits; *fit to data* crops the view to the occupied area.

## Definitions
Slot kind = `Run.slot_kind`: `q.slot_type` when captured (0 learned, 1 memory, 2 radar), else the slot groups of the profile.

| Group | Points |
|---|---|
| all | every slot after the filters (parked radar slots excluded by default) |
| learned | kind learned |
| tracked | kind memory with `q.track_id >= 0` |
| memory, no active track | kind memory with `q.track_id < 0` |
| radar | kind radar (only in runs with a radar slot group; none otherwise) |

Parked radar slots (`r.prop.parked`, indices relative to the radar slot group) sit at the origin and are left out of *all* and *radar* unless
switched on. Non-finite reference points are dropped.

- **Histograms:** bird's-eye cells of `refpoints.bin_m` (1 m) over the head's `radar_detection_range` (else the manifest `bev_range`, else a default); range
  `sqrt(x^2+y^2)`, azimuth `atan2(y, x)` in degrees (2 degree bins), x, y, z. Points outside the grid are counted in the 1D under- / overflow bins
  and in "outside the grid", not in the heatmap.
- **Stats:** count, mean and std (exact) and p5 / p50 / p95 of x, y, range and z (interpolated inside a histogram bin: error below the bin width).
- **FOV share:** share of the points whose azimuth lies in each sector of `fov_metric_ranges_deg` (fc1, radar-only; counter-clockwise from..to, as `fov.py`).
- **Per sequence:** p5 .. p95 strip and median of range / x / y / z with the FOV shares; **outlier** = the sequence median is more than 3.5 robust
  deviations (MAD, spread at least 1 % of the median) from the median of the sequences; needs at least 4 sequences.

## Cost and limits
- A background job (`/api/x/refpoints/data`, kind `refpoints`): one chunk per `jobs.chunk_frames` frames of a sequence, serial in the job thread,
  cancellable at every frame (`POST /api/x/jobs/{id}/cancel`), chunks persisted so a restart resumes. About 10 ms per frame cold (1184 queries) on the synthetic
  1v5r run; the result is keyed by the run signature (bundle files and manifest), the grid, the score filter, the parked switch, the frame cap and the code.
- **Frame cap** `refpoints.max_frames` (4000): a bigger run is sampled with a fixed stride per sequence; the tab and the result say so (0 = no cap).
- A run needs tensors: a slimmed run (Storage add-on removed `tensors/`) shows "No tensors in this run" at once, without a job. Frames without
  `q.ref_point` count for nothing; without `q.layer.score` they are skipped by the score filter; without `q.track_id` their memory slots are only in *all*; a radar group without
  `r.prop.parked` cannot be checked for parking. Every case is named in the notes under the title.
- The route answers one scope per request (the run or one sequence, plus the run's 1D histograms as reference); the whole document is in the cache.

## Switch, settings, isolation
`refpoints.enabled` (off: routes 404, the tab says so), `refpoints.bin_m`, `refpoints.max_frames`. Package `backend/gtdebug_backend/refpoints/`, extension
`ext/refpoints.py`, tab `frontend/js/tabs/ext/refpoints*.js`. One-way imports are enforced by `tests/backend/test_refpoints_isolation.py`; a failing or
removed module breaks nothing else. Tests: `tests/backend/test_refpoints.py`, `tests/frontend/test_refpoints.js`.
