# Layouts (named views of the workbench)

**What it answers:** How do I get a focused view (Run Control, a checkpoint recompute and a few plots) to test or to share, and the full
view to test everything, without losing my own sizes when I pull? A **layout** says which tabs the sidebar shows and in what order, where the
workbench starts, a few display settings, and the size of the panels and dividers inside some tabs.

**Status:** built; frontend logic, SplitPane, manager and backend tested (pytest, browser suite). Checked in the browser on a second port
(switch, hide a tab, drag a divider, reload, backend restart). **Off by default.** Not yet tried on the target machine.

## Switch on
Settings > Developer > **Layouts** (`layouts.enabled`, needs a page reload). Off: no routes (404), no switcher, no Settings section, every
tab shown, the tabs draw exactly what they drew before. On: a small **layout** select in the top bar and **Settings > Layouts**.

## Layouts you get
| Id | Source | Shows |
|---|---|---|
| `full` | `config/layouts/full.toml` | every tab, the usual order (start: Scorecard) |
| `focused` | `config/layouts/focused.toml` | Run Control, Model Forensic, Scorecard, Capture overview, Detections, Ref points, Settings (start: Run Control; it sets no display values) |

The repo files are read-only in the tool. Your own layouts are one TOML each in the `layouts` folder **next to the user settings file**
(`%APPDATA%\gt_workbench\layouts` on Windows, `~/.config/gt_workbench/layouts` elsewhere; env `GTWB_LAYOUTS_DIR` overrides). They are not in
the repo, so a pull never touches them.

## How to use
- **Switch:** the top-bar select, or Settings > Layouts > *Active layout*. The choice is remembered (`ui.layout.active`).
- **Hide, show, reorder tabs:** Settings > Layouts > *Tabs*: tick the tabs, drag the rows or use the arrows, choose the *start tab*. Search the list, or sort it (name, section, shown first) and press *Use in the sidebar*; tabs stay in their sections.
- **Hide the side panel:** the button at the left end of the top bar, or Ctrl+B. It is remembered in this browser.
- **Find a tab:** *Find a tab* at the top of the sidebar, or Ctrl+K, from every page. It lists all tabs from A to Z, also hidden ones and those under *More tools*.
  Settings itself is always shown (pinned), so a layout can never lock you out.
- **Resize panels:** drag a divider (or focus it and use the arrow keys, Shift = bigger steps, Home / End = the limits, double-click or Enter =
  reset). Dividers: Sensor Player (views | inspector), Detections (BEV | cameras), Insights (list | detail in Studies, Prompts, Chat),
  Query & Cohorts (schema | editor in the SQL view). **Heights:** Detections has a stacked divider between the views (BEV + cameras) and the
  table (`splits.rows`; Up / Down keys). Overview has a *Panels* row to hide cards. Reset: Settings > Layouts > *Panels and splits*.
- **Panel sizes as numbers:** Settings > Layouts > *Panel sizes* lists every split (width or height) as a percentage of the first pane with a
  number input (clamped to the divider's limits) and a *Reset* (back to the tab's default). Same copy-on-write, same debounced save. The
  tab picks the size up the next time it is opened.
- **A value the layout overlays** (e.g. a display setting in `[values]`) shows "Set by layout X ..." with an *Open Layouts* link in its Settings row.
- **A local layout whose id a pulled repo layout now uses** is listed in Settings > Layouts with *Rename my copy* (saved under a free id,
  the old file removed).
- **Copy-on-write:** the first change on a repo layout makes your own copy "<title> (mine)" (you get a toast) and saves there; with no layout
  active a change creates "My layout". Saves are debounced (about half a second).
- **Save as, Rename, Delete** (your own layouts only), **Export** (a `.toml` download), **Import** (paste or choose a file; a taken id gets a
  suffix, nothing is overwritten).
- **Share:** Export your layout and commit the file to `config/layouts/` by hand. There is no publish button.
- **A tab the layout hides** is still reachable by link or URL: a banner says "<tab> is hidden in layout X" with *Show this tab* and
  *Switch to full*. The number shortcuts of hidden tabs do nothing.
- **Repo layout changed:** when the repo file differs from the one your copy was made from, a banner and the Layouts section offer
  **Re-base** (take the repo's tabs, start tab and settings, keep your panel sizes) or **Keep mine**.

## What a layout can and cannot do
It **only hides tabs** (class `nav-off-layout` on the sidebar entries; the optional add-on probe is untouched) and sets panel state. Features stay
switched on and off in Settings; a layout never turns a backend off. Its `[values]` may set only **appearance, camera and plot** settings that are
not per-run and not read-only (never `layouts.*` / `ui.layout.*`); anything else is dropped with a warning. The values are an **overlay**: they
win over your own value while the layout is active and are never written to your settings file. (A value edited in Settings while an
overlay for the same key is active shows the overlay value until you switch the layout; the row says so.) The shipped `focused` layout sets no values.

## File format (TOML)
```toml
schema = "gtwb.layout/1"
id = "focused"                 # = the file name without .toml; lower case, digits, - and _, at most 40
title = "Focused analysis"
description = "..."
tabs = ["launcher", "overview"]   # shown, in this order; omit = every tab; Settings always shown
start_tab = "launcher"
based_on = "focused"           # local copies of a repo layout only (copy-on-write)
based_on_sha = "<sha256 of the repo file when copied>"
[values]
"appearance.density" = "compact"
[tab.player]
panels = { side = false }      # panel name -> shown
splits = { main = 0.7 }        # divider name -> share of the first pane, 0.05 .. 0.95
gadgets = ["camera:m"]         # gadgets docked on the tab's right rail (see below)
```
Panel and split names in this release: Sensor Player `splits.main`; Detections `splits.main` (width) and `splits.rows` (height); Insights `splits.studies|prompts|chat`; Cohorts
`splits.sql`; Overview `panels.run|model|notes|totals|per_class|per_sector|reference|calibration|fp_hypotheses|worst_frames`. Unknown entries are
kept out with a warning; a bad id is an error.

### `gadgets` (per tab)

`[tab.<id>] gadgets = ["camera:m", "bev_mini:s"]` places small views on the tab's right-hand rail (package `frontend/js/gadgets/`, off until the
`ui.gadgets.enabled` switch is declared and on; Gadgets need Layouts). Each entry is `"<id>[:s|m|l]"`: the id matches `^[a-z][a-z0-9_]{0,31}$` and is looked up
in a fixed table in the frontend (an id the app does not know is not shown and not loaded), the optional size is the body height (s 180, m 280, l 420 px;
absent = the gadget's default). At most 4 per tab, no id twice; the backend (`layouts/model.py`) drops bad entries, repeats and the fifth with a warning, and a
`gadgets` value that is not a list is ignored. An empty list is not written. The rail width is `splits.gadgets` (default 0.7, shown in Settings > Layouts >
Panel sizes for tabs that have gadgets) and its collapse is `panels.gadgets`. *Re-base* keeps the gadgets you placed; *Reset* of a tab's sizes keeps them too.
The frontend edits the list through `ctx.layout(tabId).gadgets()` / `.setGadgets(list)` (copy-on-write fork on the first change, no edit when the list
is unchanged).

## Backend (`ext/layouts.py`, package `backend/gtdebug_backend/layouts/`)
`GET /api/x/layouts/` (state: layouts, problems, folders), `list`, `get?id=`, `PUT local` (validate, atomic save, 64 KiB cap, 50 local layouts),
`DELETE local?id=`, `POST import {text}`, `POST rename {id}` (a colliding local layout gets a free id), `GET export?id=` (TOML text). Ids are checked against a strict regex and files are named from the id
only: no client path ever reaches the disk. Reads need a loopback Host and no foreign Origin; writes the same-origin guard and a JSON body
(`ext/_origin.py`). Errors are JSON; a TOML nested so deeply that the parser fails is a 400 / a *problem*, never a 500. While the browser has not yet registered its own settings schema (after a backend restart) frontend-only keys (`appearance|camera|player|ui.*`) are kept as stored; saves report `schema_registered` and the browser re-registers and saves again; saves also report `repo_changed` / `repo_missing`. A broken file is listed under *problems* and skipped; it never breaks the others.

## Tests
`tests/backend/test_layouts.py` (schema, allowlist, traversal, atomic save, copy-on-write sha, import / export, routes, guards, off-by-default),
`tests/backend/test_layouts_isolation.py` (imports, stdlib declarations, lazy frontend, DOM-only), `tests/frontend/test_layouts.js` (logic,
SplitPane keyboard / pointer / bounds, nav hiding, banner, copy-on-write save, settings overlay).

## Not built (see the backlog)
Height splits in Sensor Player (its views are one fixed-height block, resized by the native bottom-edge drag and kept per tab, and the page below scrolls, so a share-of-height divider has no stable container), Insights and Cohorts (lists and editors flow with their content: no fixed-height stack). Drag-to-rearrange panels inside a tab and a "publish to the repo" button. Not split: Insights Findings / Label review, Cohorts metrics /
forensics / saved views, Overview as a grid with drag (panels only toggle), Investigation, Queries, Tracking, Compare (their DOM is a grid
sized by content or a virtualised table; a divider there needs a rewrite of the sizing, not a wrapper).
