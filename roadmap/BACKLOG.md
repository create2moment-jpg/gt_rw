# Backlog: what is still to be implemented

Ordered by priority. Each item has acceptance criteria so "done" is unambiguous. Status marks match [README.md](README.md).

## Now (next work items)

### 1. Finish and verify the frontend MVP ✅ (done 2026-11-29 on synthetic runs; save/export to be exercised once in the browser)
- **Scope:** shell, Overview, Detections, FP/FN Investigation, Queries, Tracking, Compare, Sessions.
- **Acceptance:**
  - The workbench opens at `http://127.0.0.1:8765/` with `synthetic_baseline` and has no console errors.
  - Every tab renders, linked selection works (selecting an FP updates the inspector, query, microscope and track views), frame navigation and keyboard shortcuts work, and dark and light themes are both readable.
  - The FP investigation shows the evidence cards and hypothesis badges labelled "hypothesis".
  - Compare shows improved/regressed detections between `synthetic_baseline` and `synthetic_improved`.
  - `tests/frontend/` passes in the browser.
  - `frontend/README.md` is written.

### 2. Workbench user guide ⬜
- **Acceptance:** `docs/workbench/USER_GUIDE.md` covers setup, starting the backend, generating synthetic data, and a walkthrough of an FP investigation with screenshots.

### 3. Large-sequence performance check (V7) ⬜
- **Acceptance:**
  - A synthetic run of 1000 frames loads.
  - The summary completes in under 10 s.
  - Frame switching takes under 100 ms warm.
  - Backend memory stays bounded (LRU caches capped).

## Next (needs the model machine: blocker B1)

### 4. First real capture ⛔
- **Acceptance:**
  - `adapters/capture/.../run_capture.py` produces a schema-v1 bundle from the local `dyo_ground_truth_loomy` tiny_test split with a real checkpoint (B2).
  - The bundle opens in the workbench.

### 5. Validation V1, V2, V3, V5 ⛔
- **Acceptance:**
  - Equivalence (capture on/off) is bit-identical or within 1e-6.
  - Shapes match `08_tensor_reference.md`, which is updated where inferences were wrong.
  - Recomputed projections equal the captured sampling grid.
  - Workbench TP/FP equals the reference `_match_boxes` on the same frames.

### 6. Confirm the remaining findings ⬜
- **Acceptance:** each reported finding in `11_findings.md` is either hand-verified (status "Confirmed") or rejected with a reason. Measurable ones (F-01 saturation, F-10 leak magnitude, F-32 eviction rate) get numbers from real captures.

## Later

### 7. Feature-map explorer tab ⬜
- **Scope:** the `fm.*` norm maps per sensor with image and BEV overlays, channel selection (needs full-level capture with channel subsets), and a multiscale comparison.

### 8. Denoising explorer ⬜
- **Scope:** training-mode capture (DN groups, noisy boxes, DN predictions, matching), plus a tab comparing noisy input with predictions.
- **Note:** this needs the capture adapter extended to training-mode forward passes without optimizer steps.

### 9. Training diagnostics ⬜
- **Scope:** parse Lightning CSV logs / captured training steps for loss components, UW sigmas, gradient norms and LR schedule. It also visualises F-04 (warmup).

### 10. Dataset-level error discovery ⬜
- **Scope:** FP clustering by class, distance, hypothesis and location; calibration per class; error heatmaps in BEV; ranked "worst sequences".

### 11. Advanced Research Challenge pass ⬜
- **Scope:** the independent ideation exercise from the owner's second prompt: what is unobservable today, at least 15 new debugging techniques, the ultimate FP workflow, automation ideas, and a ranked top 20.
- **Output:** `docs/research/ADVANCED_RESEARCH.md`.

### 12. Offline track refinement prototype (ROADMAP P1-4A) ⬜
- **Scope:** post-process captured detections per track (size consistency, yaw smoothing, gap filling), entirely in `experiments/`, with no model change. Measure against manual labels.

### 13. Model-change proposals (ROADMAP P0) ⬜
- **Scope:** one decision record per fix in `docs/decisions/` with the diff in `integration_package/patches/`. Each awaits approval (PROJECT_RULES §4).

### 14. Frontend upgrade to Vite + React + TypeScript ⛔ (B3)
- **Acceptance:** the same features, with type-checked sources and a component test suite. It needs approval to install Node.js.

## Done

| Item | Commit |
|---|---|
| Isolated workspace, rules, integrity baseline and guard | `f6f1b9f`, `25625ed` |
| Phase 1 discovery notes and report | `bbaa4ce`, `0168acf` |
| Findings register, architecture overview | `ff14f7f` |
| Research roadmap P0-P4, workbench design | `6fc60e9` |
| Artifact schema v1 and API contract | `cfa5213` |
| GT documentation 02-08, 10 | `d2eb14c` |
| GT documentation 09, 12, prior-work survey | `7620c49` |
| Capture adapter (stdlib-tested) | `86bc646` |
| Backend and synthetic generator (72 tests) | `4f7303a` |
| Roadmap folder | `903e557` |
| Frontend verified in browser, 4 bugs fixed, 60 frontend tests, READMEs | this commit (see `git log -- frontend`) |
