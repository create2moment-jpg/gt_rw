# Handover plan: hardening before the move to the target (H1-H5)

Assessment and danger zones: [BACKLOG.md](BACKLOG.md), "Handover". This file is the step-by-step plan. Each step ends in its own
commit and keeps every suite green. Order matters: H3 last, so it documents the final state.

| Step | What | Effort | Risk if skipped |
|---|---|---|---|
| H1 | Overview ResizeObserver leak | small | slow UI after long sessions |
| H2 | Three flaky tests | small-medium | Copilot "fixes" them by loosening |
| H4 | Gate: add the frontend runner to `tools/dev/check.py` | small | frontend breaks unseen (no CI) |
| H5 | Split `run_capture.py` / `launcher.py` (optional) | medium | big-file edits by Copilot go wrong |
| H3 | Agent instructions for the target | small | Copilot misses rules and danger zones |

## H1. Overview ResizeObserver leak

**Cause**
- `frontend/js/components/charts.js:423` creates `new ResizeObserver(() => draw())` for every chart and never disconnects it.
- `frontend/js/tabs/overview.js:192/229/245` makes 3 charts per visit. Measured: live observers went 5 → 29 → 41 over about 40 tab switches.

**Fix**
- The returned chart object gets `destroy()`, which disconnects the observer and removes the canvas listeners.
- Overview keeps its charts and destroys them when the tab is left or re-rendered. Other tabs that use `charts.js` get the same treatment.
- Safety net: if a draw finds `!root.isConnected`, the observer disconnects itself. This also covers callers that never call `destroy()`.

**Acceptance**
- A frontend test renders Overview 50 times (with a counting stub for `ResizeObserver`), and the live count stays at most 3.
- The runner passes.

## H2. Flaky tests

**Tests**
- `tests/backend/test_hardware_guard.py`: the hang watchdog under load.
- `tests/backend/test_aeb_isolation.py`: a one-second argv race.
- `tests/backend/test_mf_bridge_setup.py::test_setup_posts_are_gated`: failed once in a full mf_bridge run on 2026-12-20 and passed alone.

**Method**
- Reproduce each in a loop (`pytest -x --count`, or a shell loop of 50 runs, under CPU load).
- Fix the cause in the test harness: an event or poll with a deadline instead of a fixed sleep; a free port per test; no shared global state.
- Never widen the product's own limits and never delete assertions.

**Acceptance**
- 50 runs in a row pass for each of the three tests, also with the full backend suite running in parallel.

## H4. One local quality gate

**State**
- `tools/dev/check.py` already runs ruff (ratchet), pyrefly and every pytest suite one by one.
- It does not run the frontend runner (`/tests/frontend/index.html`).

**Add `--frontend`**
- Start the backend on a free loopback port.
- Open the runner in headless Chrome or Chromium (`--headless=new --dump-dom`, or Playwright if it is already in the lock file; no new dependency without an entry in decision 0003).
- Read `PASS n/n` from the title, then stop the backend.
- Include `--frontend` in the default run when a browser is found; otherwise print "frontend suite skipped: no Chrome" and fail only with `--strict`.

**Acceptance**
- `uv run python tools/dev/check.py` runs everything on the A6000 (Linux), is green, and exits non-zero on any failure.
- Copilot's instructions say: run it before every commit.

## H5. Split the two largest files (optional)

**`adapters/capture/gtdebug_capture/run_capture.py`** (2.4k lines, 92 functions)
- Move argument parsing, the source setup (Loomy / scene / mirror), surround, and the summary / report writing into sibling modules.
- `run_capture.main` stays the entry point with the same CLI.
- Danger zone 1: the bit-identity check after the move. The same synthetic capture must give identical bundle bytes before and after.

**`backend/gtdebug_backend/launcher.py`** (1.9k lines)
- Split into command catalog, form memory, and job start / stop.
- Danger zone 2: the isolation tests (`test_launcher.py`, argv pinning) must pass unchanged.

**Rules**
- Move code only, with no behaviour change, in one commit per file.
- Skip this step if time is short. It makes future Copilot edits safer, but nothing breaks without it.

## H3. Agent instructions for the target

> 2026-12-21 (feature branch `feature/sensor-state-platform`): agents and skills for the whole workbench added ([docs/runbooks/AGENTS_AND_SKILLS.md](../docs/runbooks/AGENTS_AND_SKILLS.md)); the points below still apply to `AGENTS.md` itself.

**Update `AGENTS.md` and `.github/copilot-instructions.md`**
1. **Module map:** one line per feature package (backend package, frontend tab, `features/*.md` page, the setting that switches it on). This covers everything added since 2026-12-18: layouts, gadgets, storage, mf_bridge, negative_effects, profiling / bench, AEB overnight, surround.
2. **Linux commands:** start the backend (`run_backend.py --port 8765`), `tools/dev/check.py`, the frontend runner URL, the `commands/*.sh` used most.
3. **Danger zones (copied from BACKLOG "Handover")**, each with its rule:
   - capture hooks → bit-identity check;
   - bridges / launcher / storage → never loosen containment, `is_special`, confirmation or same-origin; add a test for every new path input;
   - jobs / caches → bounded waits and registered caches;
   - schema → version bump plus a compatibility test;
   - reference → change sets only.
4. **Product rules:**
   - a new feature is a switchable package, off by default;
   - every error gets an in-GUI fix, with no env vars or terminal steps for the user;
   - Windows CRLF files keep their line endings.
5. **Escalation:** a failing target check in zones 1-2, or a fix of more than about 50 lines across packages, goes to a stronger model or a line-by-line review.

**Acceptance**
- A fresh Copilot chat, asked "where is the Model Forensic export and what must I not break?", answers from these files correctly.

## Then: the move

1. On the A6000: pull `main`, `uv sync`, `tools/dev/check.py` green.
2. Work through the 🎯 items of REQUESTS.md (PR6). Record each result in REQUESTS.md / the backlog item.
