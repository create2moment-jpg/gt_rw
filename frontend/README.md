# GT Observability Workbench: frontend

A build-free web UI (native ES modules, HTML, CSS, Canvas 2D) for investigating the GT model's captured runs. There is no npm and no CDN: everything here runs offline. All files start with `// @ts-check` and carry JSDoc types, so they can later be checked with `tsc --checkJs` (see the upgrade path).

## Run

From the workspace root:

```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --help
```

```powershell
py -3.13 -I -B backend\run_backend.py --port 8765
```

Then open `http://127.0.0.1:8765/`. The backend serves this folder at `/` and `/static/`. Generate the synthetic runs first if `artifacts/runs/` is empty (see `backend/README.md`).

Mock mode, which works without the backend: `http://127.0.0.1:8765/?mock=1`, or any static server with `?mock=1`.

## Module map

| Path | Role |
|---|---|
| `index.html` | App skeleton, keyboard help dialog. Assets resolve under `/static/` via `<base>` |
| `css/tokens.css` | Design tokens (colours, spacing, fonts) for dark (default) and light themes |
| `css/base.css`, `layout.css`, `components.css`, `tabs.css` | Base styles, app grid, reusable components, per-tab layouts |
| `js/main.js` | Boot: run discovery, top bar, navigation, lazy tab mounting, inspector, timeline, URL sync |
| `js/core/store.js` | Single linked-selection store (`run`, `runB`, `seq`, `frame`, `layer`, `selectedDet/Query/Track/Gt`, `filters`, `session`) with slice subscriptions |
| `js/core/router.js` | Hash routes `#/<tab>?run=...&frame=...`, preserving state across tabs and reloads |
| `js/core/selection.js` | Linking rules: detection → query slot → track; following a selection across frames |
| `js/core/frameIndex.js` | Per-frame lookups (det, gt, slot ↔ detection) and frame stepping |
| `js/core/tensors.js`, `f16.js` | Typed-array views over the frame blob by tensor name; manual f16 decode |
| `js/core/geometry.js` | Box corners, rotated BEV IoU, cylindrical camera projection (mirrors the model) |
| `js/core/filters.js`, `keyboard.js`, `colors.js`, `events.js`, `util.js` | Filtering and search, shortcuts, palettes, event bus, LRU/debounce/format helpers |
| `js/api/client.js` | HTTP client: caching, in-flight de-duplication, AbortController channels, error envelope |
| `js/api/data.js` | Typed data layer over the client (frames + tensors per frame, summaries, tracks) |
| `js/api/mock.js` | Contract-shaped mock backend for standalone development (`?mock=1`) |
| `js/components/BevCanvas.js` | BEV view: zoom/pan, spatial-grid hit testing, rotated boxes and points |
| `js/components/CameraView.js` | Camera image with projected 3D boxes and sampling points |
| `js/components/Timeline.js` | Frame timeline and track lanes |
| `js/components/DataTable.js` | Sortable, searchable, virtual-scrolling table |
| `js/components/Inspector.js` | Right panel: the selected detection/query/track everywhere |
| `js/components/evidence.js` | Evidence cards shared by Investigation and other tabs |
| `js/components/charts.js`, `scene.js`, `ui.js` | Canvas charts, BEV scene assembly, DOM helpers (`h`, badges, loading/error boxes) |
| `js/tabs/registry.js` | Tab list (id, label, key, lazy `import()`) |
| `js/tabs/*.js` | One module per tab, each exporting `mount(host, ctx) → { unmount }` |

## Tabs

| Key | Tab | What it answers |
|---|---|---|
| 1 | Overview | Run metadata, totals with deltas against run B, per-class table, calibration (correlation) |
| 2 | Detections | BEV + camera views, TP/FP/FN filters, detection table with slot type and track |
| 3 | FP / FN Investigation | Ranked errors → evidence: nearest GT/IoU, hypothesis badges, decoder-layer evolution, query origin and lineage, sensor contributions, sampling points per layer, self-attention partners, similar errors |
| 4 | Queries | All 1152 slots, learned reference-point coverage vs GT, per-slot history |
| 5 | Learned vs Tracked | Slots [0, 896) vs [896, 1152): synchronised statistics |
| 6 | Sampling Microscope | One query: sampling point per layer in BEV and in all cameras, per-camera validity (F-10), contribution bars |
| 7 | Self-attention | Top-K attention partners per layer (head-averaged), duplicate-pair mutual attention |
| 8 | Tracking | Track lanes with births, explicit deaths, evictions (F-32), ID switches; per-track history |
| 9 | Compare | Run A vs B on the same frame: improved / regressed / appeared / disappeared |
| 0 | Sessions | Save/load investigations (server), export JSON and Markdown, bookmarks, hypothesis verdicts |

Labels on every card: **observation** (computed value), **correlation** (statistic over many objects), **hypothesis** (suggested explanation). Only observations are facts.

## Keyboard
`←`/`→` frame (Shift: 10), `Home`/`End`, `Space` play, `[`/`]` layer, `/` search, `Esc` clear, `1`…`0` tabs, `b` bookmark, `t` theme, `?` help. BEV views zoom with the wheel only once clicked (focused) or with Ctrl held, so page scrolling is never trapped.

## Adding a tab
1. Create `js/tabs/<name>.js` exporting `mount(host, ctx)` that returns `{ unmount() }`. Subscribe to store slices with `ctx.store.subscribe(fn, selector)` and unsubscribe in `unmount`.
2. Register it in `js/tabs/registry.js` (id, label, key, `load: () => import('./<name>.js')`).
3. Add styles to `css/tabs.css` and pure-logic tests to `tests/frontend/`.

## Tests
Open `http://127.0.0.1:8765/tests/frontend/index.html?base=/static/` with the backend running. The page title shows `PASS n/n`. See `tests/frontend/README.md`.

## Upgrade path (needs approval to install Node.js: roadmap blocker B3)
Vite + React + TypeScript, keeping the store, the data layer and the module boundaries. Tabs map one-to-one to route components, and the canvas components wrap unchanged. Run `tsc --checkJs` first to turn JSDoc into type errors, then migrate module by module.

## Verified (2026-11-29)
- **All tabs:** all 10 tabs load without errors in the in-app browser on `synthetic_baseline`/`synthetic_improved`.
- **Linking:** linked selection updates the inspector, query, track and microscope views.
- **Themes:** dark and light themes both work.
- **Fixes made during verification:**
  - boot crash when the URL started on a non-default frame (`main.js` temporal dead zone)
  - BEV wheel trapping page scroll
  - truncated investigation error list
  - asset 404s on first load
