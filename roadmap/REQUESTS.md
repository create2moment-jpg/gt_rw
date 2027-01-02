# Owner requests: tracker

> Kept until 2026-12-29. **The current state is in [docs/OVERVIEW.md](../docs/OVERVIEW.md).**

One line per owner request, newest last, with where it stands. Detail lives in BACKLOG.md and the linked docs;
this list only makes sure nothing asked for gets lost. Status: ✅ on main · 🔍 in review · 🔨 being built ·
📐 planned · ⏳ waiting for · 🎯 needs a check on the target (A6000).

| # | Date | Request | Status | Where / commit |
|---|---|---|---|---|
| 1 | 2026-12-20 | Profiling report per run (on/off by mode), 80/20 | ✅ 🎯 | c47f48d, `features/profiling.md` (`EVAL_PROFILE=L0`) |
| 2 | 2026-12-20 | Negative effects check (baseline vs variant) | ✅ 🎯 | 1421ff8, `features/negative_effects.md` |
| 3 | 2026-12-20 | Model Forensic as a plug-in tab (download a checkpoint for recompute) | ✅ 🎯 | b087208, `features/mf_bridge.md` |
| 4 | 2026-12-20 | Batched eval stuck at 292/300: fix + minimal diagnostics | ✅ 🎯 | cf17b8f (`[status]`, `[summary]`, idle stop) |
| 5 | 2026-12-20 | Bench: inference by batch size, delay per stage | ✅ 🎯 | cf17b8f, `29_target_bench.sh` |
| 6 | 2026-12-20 | Ready-made `sh` files, no arguments | ✅ | 09af43a (`29_target_eval.sh`, `29_target_bench.sh`) |
| 7 | 2026-12-20 | Storage: where evals / models live, remove unwanted evals | ✅ 🎯 | a6155d7, 27db347, `features/storage.md` |
| 8 | 2026-12-20 | 1v5r: all 4 TV cameras, 360° view | ✅ 🎯 | `--surround-cameras` / `EVAL_SURROUND=1`, Detections ring / strip |
| 9 | 2026-12-20 | FC1 image visible in every view | ✅ | d90748e, camera dock (`c`), `features/camera_dock.md`; box overlay = follow-up |
| 10 | 2026-12-20 | Distribution of query reference points (per sequence + run; all / tracked / radar) | ✅ 🎯 | 26e0355, Ref points tab, `features/refpoints.md` |
| 11 | 2026-12-20 | Layouts: tabs / features on-off, sizes, drag splitters, save locally, load configs (also from repo), focused vs full view | ✅ | plan ready (Layouts, `config/layouts/`); defaults: layout hides tabs only, focused without Queries, export + manual commit, off until switched on |
| 12 | 2026-12-20 | Reference lidar only when explicitly requested | ✅ 🎯 | `--with-lidar`, `SENSOR_LIDAR=1`, `STDLIB_LIDAR=1`, Run Control "Load reference lidar" |
| 13 | 2026-12-20 | `EVAL_FRAMES=-1` = no frame limit per sequence | ✅ 🎯 | stop rule: a selected recording is done once the loader has left it |
| 14 | 2026-12-20 | AEB on in a normal recompute | ✅ 🎯 | `EVAL_AEB_REPORT` (default on), Run Control checkbox |
| 15 | 2026-12-20 | Loomy shuffle / seed for what the player shows | ✅ 🎯 | `EVAL_SHUFFLE` / `SENSOR_SHUFFLE` = none or recording, `EVAL_SEED` / `SENSOR_SEED` |
| 16 | 2026-12-20 | Set up Model Forensic from the GUI (no env vars, no terminal) | ✅ 🎯 | f2b71ff, MF tab Setup card: folder picker + detected folders, command from detected candidates only, Test / doctor, env shown read-only |
| 17 | 2026-12-20 | Height dividers + "Panel sizes" in Settings → Layouts | ✅ | Detections views | table; Settings → Layouts → Panel sizes |
| 18 | 2026-12-20 | What is missing to sell it, in priority order; value in euros | 📐 | BACKLOG "Product readiness" PR1-PR11 (PR1 ownership first) |
| 19 | 2026-12-20 | MF: choose the uv / venv folder (MF installed in the monorepo root .venv); explain exit 127 | ✅ 🎯 | Setup "Python environment folder" |
| 20 | 2026-12-20 | Reload button (data) | ✅ | top bar "Reload data" |
| 21 | 2026-12-20 | Inspector 404 "has no frame 0" | ✅ | snap to the nearest existing frame |
| 22 | 2026-12-20 | Gadgets: add views (e.g. camera) to any tab | ✅ | right-side gadget rail stored in the layout; camera, mini BEV, frame card; built and wired (switch `ui.gadgets.enabled`), awaiting your check |
| 23 | 2026-12-21 | Diagnose first, then improve: evaluation that shows where and why the model loses quality (1v5r pilot, then GT); consolidate on Model Forensic + gt_rw | 📐 ⏳ restructuring, first 5 questions | BACKLOG W47 |
| 24 | 2026-12-29 | Overnight run: more logging; full checkpoint path on hover; own results folder per run with date and time that resumes; easier cancel | ⏳ logging ✅, rest open | BACKLOG W63 |

Open owner questions (defaults are used until answered):
- Decision 0009 (profiling hooks / CUDA events / torch.profiler, operating mode 3): not approved, not used.
- Layouts (#11): the four defaults above.
- GT-config sensor exports now skip reference lidar by default (#12): the frame set may differ; `SENSOR_LIDAR=1` restores it.
