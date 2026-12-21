# Where do these two runs differ most?

An optional panel in the Compare tab. It ranks the frames that run A and run B share by how much their detections differ, **without ground truth** (recordings have none). Click a row and Compare shows that frame.

It shows **difference, not which run is better**: a high score means the two runs disagree there, nothing more. Open the frame and look.

## Switch it on
Setting `run_diff.enabled` (Settings, advanced; default **off**, not locked). Off: the route `/api/x/run_diff` says it is off, nothing is computed and the Compare tab shows nothing extra. Plugin: `task.run_diff`.

## Use
1. Pick run A and run B in the header (the thresholds in the header are used).
2. Compare tab, open the panel *Where do these two runs differ most?*, press **Find the frames that differ most**. It runs as a background job (progress, Cancel); the result is cached by both runs' content and the two thresholds.
3. Read the line with the totals, the small timeline per sequence (one bar per stretch of frames, the tallest score in it; click a bar to open that frame) and the table of the 50 highest frames. Click a row to go to that frame.

## What is counted
Per frame, only detections with score >= the score threshold. They are paired one-to-one by centre distance with the workbench matcher (`matching.match_frame`, A's detections in the role of the ground truth: highest score first, nearest free object, distance strictly below the distance threshold), same class first, then the objects left over with any class.

| Column | Meaning |
|---|---|
| only A / only B | detection without a partner in the other run |
| moved | partners of the same class whose centres are more than 5 cm apart |
| class change | partners of different classes (counted in the score, shown in the totals) |
| score | only A + only B + class changes + sum over same-class pairs of distance / distance threshold |

Every object adds between 0 and 1 to the score (a class change counts 1); 0 means identical detections. The pairing is greedy by score, so swapping A and B can differ slightly.

## Limits
Top 50 frames over the run and at most 100 timeline points per sequence. Runs must share sequence ids and frame indices. Different class lists are compared by class index (a note says so). No sorting options, export or other metrics.

Code: `backend/gtdebug_backend/run_diff/`, `ext/run_diff.py`, `frontend/js/tabs/ext/run_diff*.js`. Tests: `tests/backend/test_run_diff.py`, `tests/frontend/test_run_diff.js`.
