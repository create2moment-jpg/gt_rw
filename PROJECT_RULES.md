# Project Rules: Reference Isolation and Non-Modification Policy

These rules bind every person and every AI agent working in this workspace.
They override convenience. When in doubt, do not execute; investigate and propose a safe alternative.

## 0. Definitions

| Term | Path |
|---|---|
| **Reference project** (original GT codebase, READ-ONLY) | `C:\Users\aneesh\work\projects\collection\project` |
| **Workspace** (the only development environment) | `C:\Users\aneesh\work\projects\collection\GT_Research_Workspace` |

The reference path is configured once in `config/reference_project.toml`. Code must read it from there, never hard-code it.

## 1. The reference project is READ-ONLY

It must stay byte-for-byte unchanged.

**Allowed:** reading source, configs, docs, checkpoint metadata, datasets and evaluation code; tracing imports; static analysis whose outputs are written to the workspace.

**Forbidden inside the reference project:**
- creating, modifying, deleting or renaming any file or directory;
- installing dependencies into it or into its environment;
- writing caches, logs, reports, temp files, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.vscode`, `.idea`, notebooks checkpoints, lightning/hydra/wandb output dirs;
- running **any git command** with the reference as the working tree (`git status` alone can rewrite `.git/index`). The reference already contains a `.git` with no commits; it must not be touched;
- applying patches automatically;
- running scripts, tests or tools whose working directory is inside the reference.

## 2. All development happens in the workspace

Docs, reports, backend, frontend, visualization, scripts, tests, dependencies (own virtualenv), configs, logs, artifacts, experiment results: all live under the workspace.

## 3. Integration with the reference: operating modes

| Mode | What | Approval |
|---|---|---|
| 1. Offline analysis | Read source, configs, existing outputs, checkpoint metadata. No execution. | Allowed |
| 2. External execution | Run reference code in a **separate subprocess**, cwd in the workspace, with `PYTHONDONTWRITEBYTECODE=1`, `python -B -I`, and all output and cache paths (`TMP`, `TORCH_HOME`, `HF_HOME`, `MPLCONFIGDIR`, hydra/lightning dirs) redirected into `artifacts/`. Integrity check before and after each run. | Per-feature approval |
| 3. Enhanced instrumentation | External adapters, wrappers, forward hooks, monkeypatching **in the workspace process only**. Source changes to the reference only as a written proposal (section 4). | Explicit approval |

The current allowed mode is set in `config/reference_project.toml` (`execution.allowed_mode`). It starts at **1**.

Model variants for comparison (baseline vs. modified query generation, feature sampling, tracking, denoising, and so on) live in `experiments/`. The reference model is always the baseline.

## 4. Changes to the reference require explicit approval

No implicit permission exists. A proposal goes in `docs/decisions/` and must contain:
1. why it is needed;
2. the exact files affected;
3. the exact expected changes (diff, stored in `integration_package/patches/`);
4. benefits and risks;
5. a non-invasive alternative;
6. a recorded approval from the owner.

Even after approval, only the approved files may change, and the change is applied deliberately by the owner as a separate activity.

## 5. Change tracking

- Git exists **only** in the workspace. All work is committed there with clear messages.
- Debugging data schemas in `schemas/` are versioned.

## 6. Integrity verification

- Baseline manifest (path, size, mtime, SHA-256 of every file, plus every directory and link) lives in `integrity/manifests/`.
- Run `py -I -B tools/integrity/integrity.py verify` (from the workspace root) before development starts, after every major milestone, and before and after any mode-2/3 run.
- Any difference stops work until it is explained. Reports go to `integrity/reports/`.

## 7. Final integration package

`integration_package/` will hold: approved patches (if any), adapter instructions, config changes, dependency requirements, integration docs, validation procedures, rollback instructions. Integration is always a separately approved activity.

## Agent checklist (before every command)

- [ ] Is the working directory inside the workspace?
- [ ] Do all output paths resolve inside the workspace?
- [ ] Could this command write a cache or lock file anywhere in the reference?
- [ ] Is this git command scoped with `git -C <workspace>`?
- [ ] If unsure: do not run it; propose an alternative.
