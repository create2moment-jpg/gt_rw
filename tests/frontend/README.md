# Frontend unit tests

Dependency-free browser tests for the pure frontend modules: store, router, filters, f16, keyboard, util, geometry, tensors, frame index and selection, API client and mock contract shape, charts, colours, sessions export, compare and tracking helpers.

## Run
1. From the workspace root, start the backend:
   ```powershell
   py -3.13 -I -B backend\run_backend.py --port 8765
   ```
2. Open `http://127.0.0.1:8765/tests/frontend/index.html?base=/static/`.

The backend serves this folder read-only at `/tests/frontend/`. The page title shows `PASS n/n` or `FAIL k/n`, and failures list the assertion and stack.

`?base=` sets where the app modules are imported from (default `/static/`).

## Files
| File | Content |
|---|---|
| `runner.js` | Minimal `describe` / `it` / `expect` runner |
| `main.js` | Imports the suites and renders results |
| `test_core.js` | store, router, filters, f16, keyboard, util |
| `test_geometry.js` | boxes, IoU, cylindrical projection |
| `test_data.js` | tensors, frame index, selection, API client, mock contract |
| `test_ui_logic.js` | charts, colours, evidence text, sessions, compare, tracking filters |
| `test_chart_lifecycle.js` | chart `destroy()`, disconnected-root safety net and Overview re-renders keeping at most 3 live ResizeObservers (counting fake) |
| `test_chart_lifecycle_tabs.js` | chart observers of the Attention, Queries, Microscope, Learned-vs-tracked, Investigation and Tracking tabs on the mock backend: no live ResizeObserver for a chart that left the page after re-renders, 0 after unmount (counting fake) |
| `test_chart_lifecycle_ext.js` | the same for Training & Loss, Radar attributes (error view, repeated track loads), Reference points and the Tracking error path |
| `test_ego_model.js` | ego car model: dimensions, rear-axle reference, proportions, winding, levels of detail, depth occluder (incl. the splat pre-pass), drawers, settings keys |
| `test_docs.js` | Docs tab: Markdown to DOM (no HTML runs, odd input never hangs), links between documents, tree, the open document in the URL, start before the list arrived |
| `test_camera_dock.js` | camera dock: camera choice (fc1 / trifocal wide / none), visibility per tab, throttle, stale-load gate, settings |
| `test_surround.js` | Detections surround camera layout (tabs/surround_logic.js): normal list unless tv_* cameras and a surround layout, ring / 360 strip cells, trifocal crops and extras, missing views, TV deformed-cylinder projection |
| `test_camera_layout.js` | Shared camera layout (components/cameraLayout.js): one saved choice for every view, failed save, restored session, availability; the switch and the grid in Detections, the sampling card, Feature maps, the camera gadget, the camera dock and the Sensor Player (large, dragged and focused cameras); box projection unchanged by the layout |
| `test_layouts.js` | layouts add-on: tab visibility / order / start tab, panels and splits, copy-on-write fork, re-base, SplitPane (keyboard, pointer drag, bounds, reset), nav hiding, banner, debounced save with a stubbed backend, settings overlay |
| `test_plugins.js` | plugins and the tab table: switched-off built-ins, plugin tabs, refused rows, card of a switched-off tab |
| `test_profile.js` | config-agnostic profile: 1.0 defaults / 1.1 resolution, radar slot groups, rank rules (P points), capability gating, note mapping, mock profiles (gt / legacy / release / nontemporal), cross-config compare |

Last run: 85/85 passed (2026-11-29, mock mode via a static server).
