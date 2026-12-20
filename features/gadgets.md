# Gadgets (small views on any tab)

**What it answers:** How do I keep the camera image (or a mini BEV, or the frame numbers) next to a tab that has none, for example the camera
next to the reference points, without a new tab or a code change in that tab? A **gadget** is a small view on a right-hand rail of a tab. It
follows the global run / sequence / frame, the filters and the selection. Where gadgets sit is part of the active **layout**.

**Status:** built; pure rules, host (fake gadgets) and the three gadget modules tested in the browser suite. **Off by default.**

## Switch on
Settings > Advanced > **Gadgets** (`ui.gadgets.enabled`, needs a page reload) **and Layouts** (`layouts.enabled`). If Gadgets is on and Layouts is
off, Settings > Gadgets offers "Turn on Layouts too". Off: no rail, no top-bar button, every tab mounted as before (`.tab-host` is a direct
child of the workspace).

## How to use
- **Add:** the top-bar **▤+** button (menu of the gadgets that fit the open tab), or **+ gadget** on the rail, or Settings > Gadgets.
- **Each gadget:** header with title, **S / M / L** (height 180 / 280 / 420 px), up / down and **×**; all real buttons, so Tab and Enter work.
- **Rail:** drag the divider to resize (saved as `splits.gadgets`); **»** collapses it to a thin strip "gadgets (N)" (saved as `panels.gadgets`).
  Collapsed, or while a view is maximised, gadgets make no requests.
- At most 4 per tab. Settings and tabs that show the gadget's content already (Detections and Sensor Player for Camera and mini BEV) do not offer it.

## Gadgets
| Id | Shows | Click |
|---|---|---|
| `camera` | camera image (FC1, selector; shares `ui.camera_dock.camera`) with the boxes the filters allow, selection highlighted | box = linked selection; title = Sensor Player |
| `bev_mini` | bird's-eye view of the frame (same items as Detections) | object = linked selection |
| `frame` | run, sequence, frame, TP / FP / FN, the selected object | **Open in Detections** |

While a camera gadget is on screen the **camera dock** steps aside on that tab (bus event `gadgets-shown`); key `c` and the top-bar camera button still
switch the dock setting.

## Behaviour and safety
- **Same pacing as the camera dock:** 25 ms debounce when idle, at least 150 ms between updates while playing, one update in flight per gadget plus one
  trailing, a newer frame aborts the older update. Frames come from `DataService.bundle` (the shared ApiClient cache; no new cache, no new route).
  Gadgets never emit `frame-rendered`, so play mode does not wait for them.
- **Isolation:** every mount, update and unmount is in its own try / catch and its own `<section>`. A failing gadget shows "Gadget X failed: ... [Retry]
  [Remove]" (one `console.error` and one toast for the first failure); after 3 failures in a row it stops until Retry. If the host fails the tab mounts as
  without it.
- **Security:** a layout only names an id; the module is found in a static table (`js/gadgets/registry.js`), never by `import()` of a string from a layout.
  Ids match `^[a-z][a-z0-9_]{0,31}$`. No `innerHTML` / `eval`. Checked by `tests/backend/test_gadgets_isolation.py` (also: only `main.js` loads the host, lazily).

## Placement in a layout
`[tab.refpoints] gadgets = ["camera:m", "frame:s"]` (see [layouts.md](layouts.md)). Reorder and resize from the rail or Settings > Gadgets; the first edit on a
repo layout forks your own copy, as for panel sizes.

## Adding a gadget
Write `frontend/js/gadgets/g_<name>.js` with `export function mount(el, ctx, api)` returning `{update(snap, signal), unmount(), resize?()}`, add a row to
`registry.js` (id, title, icon, `needs`, `defaultSize`, optional `compatible(tabId)`, `load: () => import('./g_<name>.js')`), and a test.

## Not done
No drag and drop of gadgets between tabs, no per-gadget settings, no gadgets on Settings, a fixed right-hand rail only.
