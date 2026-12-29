# Docs tab, third version: figures and reading controls

**State 2026-12-29:** plan reviewed by Fable and corrected (section *After the review*). Built: figures, *Aa* panel, large view with "Save as PNG". Not tried on the A6000.
**Owner's words:** "Can we zoom images and are there nice features as in the documentation project?", then "Yes, plan and build it".
**Goal:** someone who opens a GT concern understands the mechanism from a picture in ten seconds, and can show it to the team.

## Today
- An image in a document shows as the text "Picture: ...". There are no image files in the repo.
- 79 diagrams, boxes and arrows, zoom in steps and drag (`frontend/js/components/diagram.js`, `openLarge`).
- The owner's other project has 356 hand-drawn figures from a Python kit with layout checks, a width slider and text size.

## Decisions
1. **A figure is one self-contained `.svg` file** in `docs/figures/`, used as `![what it shows](../figures/name.svg)`. It shows on GitHub, in an editor and in the tab. Colours are variables in the file: light by default, dark by `prefers-color-scheme` (GitHub), and `data-theme` on the root wins (the tab sets it).
   *Rejected:* SVG inside the Markdown (unreadable source, GitHub removes it); drawing in the browser with JavaScript (does not show on GitHub).
2. **Drawn by a script,** `tools/docs_figures/` (`kit.py` + one function per figure in `figures.py`). `python tools/docs_figures/build.py` writes the files; `--check` fails for a stale file or a layout problem (text wider than its box, overlap, outside the picture). Numbers in a picture are computed in the script from named constants with their source, not typed into the drawing. Kit: the part of the owner's kit that is needed, shapes and checks only.
3. **Shown as `<img>` from a blob,** never put into the page as SVG. An image cannot run scripts or load anything.
4. **Served by a new read-only route** `GET /api/x/docs/image?path=` -> `{path, type, data}` (base64). Same path rules as `page`: only below the document folders, no links, no dot names, 2 MB. Types: svg, png, jpg, webp, gif. JSON, because extensions answer JSON today.
5. **Caption:** a paragraph that is only italic, directly after the picture. Reads well on GitHub too. The tab numbers the figures of a page.
6. **Zoom:** the same large view as for diagrams; `openLarge` takes any element with a natural size. A click on the picture opens it too.
7. **Reading controls:** one button *Aa* with page width (slider, right end = full width, the default), text size (13 to 20 px, default 15.5) and Reset. Remembered per browser. Fonts are not offered: one typeface is part of the look.
8. **Missing picture:** a line with the path and the reason, not a broken icon.

## After the review
Changed: the theme is written into the fetched SVG text (an `<img>` cannot take it from the page), every figure has its own background; the large view takes a size instead of a `viewBox`; types only svg and png; the base64 answer is there because a raw SVG address would run its scripts as part of the workbench; text widths are checked with a 15 % margin; the build checks that every picture in the docs exists; "Save as PNG" in the large view.
Kept against the review: the width slider (the owner asked for it as in the other project). Later: one overview picture for the concerns page (it has a diagram).

## The figures
Same colours everywhere: label green, lidar points blue, ignore region amber, lost or wrong red, limits grey. To-scale parts carry a scale bar. What is an example or from the sample says so in the picture.

| File | Page | Idea | Corrected by the review |
|---|---|---|---|
| `lidar_point_time.svg` | DC-1 | The lidar points of a moving car are shifted against its label, by an amount that changes from frame to frame | Leads with the change (+1.0, -2.0 m at 30 m/s), not with the size; the shift is rigid, no smear; later in the turn up to 3 m more |
| `crowded_frames.svg` | DC-5 | A frame has 250 places. Objects go first, ignore regions last | Ignore regions are lost **before** any object, and all of them once objects fill the list; objects are lost in list order, not by distance |
| `parked_car_near_far.svg` | DESIGN 3.5, FP-04 | A parked car must keep its place in the world | The cause is **open**: pose, calibration or label. 0.02 to 0.89 m is drift within about 5 s, not near against far |
| `match_distance.svg` | topics/scores.md | The same box is right for one score and wrong for another | 1 m is only the limit of evil F1; workbench 2 m, project mAP 0.5, 1, 2, 4 m |
| `evidence_by_distance.svg` | DESIGN 2 | 1 m stays 1 m, the evidence does not | Own figure, geometry only |

## Steps
1. Kit, four figures, build and check. 2. Route and library function. 3. Picture card, caption, number, zoom. 4. *Aa* panel. 5. Put figures into the pages, `features/docs_viewer.md`. 6. Tests, look in the browser (dark, light, 1920, 2560), commit, push (approved by the owner).

## Tests
- Kit: every figure in the repo is up to date and has no layout problem; the numbers of the table above.
- Library: a picture is read; `..`, dot names, links, other types, too large -> refused.
- Browser: picture card with caption and number; script in an SVG does not run; missing picture; theme change; *Aa* sets, remembers and resets.

## Not now
A speed slider in the lidar figure, animation, result charts from `report.json` (no full-data results yet), formulas, more figures: first see whether these four help.
