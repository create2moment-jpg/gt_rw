# Camera dock ✅ (frontend only; verified on synthetic runs)

## What it answers
What is the car seeing in the frame I am looking at, whichever tab is open? A small panel in a corner of the workspace shows the FC1 camera image of the **current run / sequence / frame** on BEV, tensor, feature-map, label, AEB and all other frame tabs. It is one app-wide panel, not a copy per tab.

## How to use
- Toggle: key `c` (a toast says on / off and, if the current tab hides the dock, where it will show), the camera button in the top bar, or the setting `ui.camera_dock.enabled` (the dock's own x hides it too).
- Header buttons: camera selector, size S / M / L (200 / 320 / 480 px), corner (cycles bottom-right, bottom-left, top-right, top-left), collapse to the title bar.
- Click the image: opens the Sensor Player at the same frame.
- Follows the frame, also during playback (while playing at most one load runs at a time and, when it ends, one more for the latest frame, so slow links such as an SSH tunnel keep updating; the previous image stays until the next one is decoded).

## Which camera
1. The remembered choice (`ui.camera_dock.camera`, set by the selector) when this frame has it.
2. `fc1`.
3. The wide crop of a trifocal run (`fc1_trifocal_cnn_wide`).
4. Any other fc1 crop, then the first camera with an image.

The selector lists every camera of the frame that has an image (FC1 family first). Images come from the existing artifact route (`/artifacts/<run>/images/<seq>/<index>/<camera>`); no backend change.

## When it is hidden
| Situation | Why |
|---|---|
| Detections, Sensor Player | they show the camera images themselves; showing it twice adds nothing. Hidden there, no requests |
| Settings, Run Control, Resources, Storage, Diagnostics, Sessions, Model Forensic, Training, Training timeline, Query & Cohorts, Insights & AI | not frame tabs, or inputs / editors (AI chat, SQL) the dock would cover |
| AEB simulator | review mode has its own key bindings (`c` = clear verdict) and cannot be told apart from outside; a per-tab flag in the tab registry is planned with the Layouts work |
| a view is maximised (Esc leaves) | the maximised view owns the screen |
| no run / sequence selected, or setting off | nothing to show |

A run without images shows "no camera images in this run"; a frame without one in a run that has images shows "no camera image for this frame"; a failed load shows a small message. None of these affect the tab.

## Settings (group Camera)
`ui.camera_dock.enabled` (default on; while hidden it does nothing; while shown it costs one frame-JSON fetch per frame change, usually a cache hit, plus the image), `.size` (m), `.corner` (br), `.collapsed` (off), `.camera` (empty = automatic).

## Code
`frontend/js/components/cameraDock.js` (DOM, mounted once in `main.js`; a failure at start is logged and the app runs on), `cameraDock_logic.js` (pure rules, tests `tests/frontend/test_camera_dock.js`), CSS at the end of `components.css`.

## Not done (follow-ups)
- GT / detection box overlay: the box projection lives in `components/ext/SensorCamera.js` and `CameraView.js` and is tied to the cameras' calibration and per-tab state; reusing it in the dock was not cheap, so the dock shows the plain image.
- The dock may cover part of a tab (bottom-right by default); move or collapse it.
