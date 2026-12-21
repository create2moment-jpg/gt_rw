---
name: gtrw-gpu-fix-round
description: Work through a failed GPU validation report on the model machine - decide whether the check or the workbench is wrong, fix it in the workspace, add an off-GPU test, re-run the stage, record changed tolerances. Use after tools/validate/validate_gpu.py reports failures.
---
# GPU validation fix round

Follow `AGENTS.md` §6 and `docs/runbooks/GPU_VALIDATION.md` (§4 reading the report, §7 what blocks the pilot).

1. Open `report.md` (verdict, blockers, MANUAL items) and `probes/*.json` of the failing check.
2. Find the check in `tools/validate/gpuval/stages/*.py` and the code it exercises. Decide: is the **check** wrong (written from reading the reference, never run before) or the **workbench / adapter**? Ground it in the reference code with `path:line`.
3. Fix in the workspace only; add or adjust a unit test with fakes so the case stays covered without a GPU.
4. Re-run only that stage: `python tools/validate/validate_gpu.py --stages <S> ...` with the same arguments; then the full suites; then commit.
5. Record any changed tolerance or interpretation with its reason in the matching validation document.
