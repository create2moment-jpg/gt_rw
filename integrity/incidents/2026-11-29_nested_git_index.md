# Integrity incident 2026-11-29: nested git index rewritten

**Detected by:** the pre-commit guard (`integrity.py verify --quick`), report `integrity/reports/verify_20261129T102848.json`, which blocked the commit of the verified frontend.

**What changed (the only difference among 94,377 files):**
- **File:** `tmp/scripts_collection/_tooling/_azure_tooling/model_forensic_pipeline_v2/.git/index`
- **Baseline:** size 77,409, mtime 2026-11-28T23:11:47, sha256 `f1d74867…6d332`.
- **Now:** size 77,409, mtime 2026-11-29T10:27:56, sha256 `105e852f…15770`.
- **Nature:** git's index file (stat cache and staging area) of a nested repository inside the owner's `tmp/` folder. It is not source code, config, data or a checkpoint. The working-tree files of that repository are unchanged (no other differences).

**Cause (assessment):**
- **Not this session's commands:** no git command and no write was run with the reference as working directory. All commands ran in the workspace or were read-only.
- **Most likely VS Code:** VS Code was running at the time. Its git extension auto-detects nested repositories and runs `git status`, which refreshes and rewrites `.git/index`. This is an inference, not proven.
- **Possible:** another tool that scans git repositories in the open folder.

**Actions taken:**
- No bypass of the guard.
- No attempt to restore the file, which would be a second modification.

**Owner decision needed (one of):**
1. **Accept** the change as external and benign: record it and re-baseline only this entry, so the guard stays strict for everything else.
2. **Investigate further** before accepting.

**Owner decision (2026-11-29):** "model_forensic_pipeline_v2 is another git you can ignore that". The whole folder `tmp/scripts_collection/_tooling/_azure_tooling/model_forensic_pipeline_v2/` is now in `config/reference_project.toml` `[integrity].ignore_globs`. Its changes are listed as "ignored" in every report but do not block. A later scan (10:33) also showed `docs/next-steps-prompts.md` there modified, consistent with active editing of that separate project.

**Follow-up (10:33 scan), top-level reference `.git` (not covered by the ignore):**
- **Added:** `.git/gk/config` (115 bytes), containing `gk-last-accessed` / `maintenanceLastRun = 2026-11-29T09:32:40Z`, so GitLens/GitKraken opened the repository.
- **Added:** `.git/objects/maintenance.lock`, from `git maintenance` started by that tool, still present.
- This `.git` has no commits; no working-tree file of the reference changed. Owner decided (2026-11-29) to also ignore the reference's own `.git/*` (reported, not blocking). Source, config, data and other nested repositories stay fully guarded.

**Prevention (recommended):**
- In VS Code, either do not open the reference folder, or set `"git.autoRepositoryDetection": false` (or add the reference to `"git.repositoryScanIgnoredFolders"`) for it.
- Move this Claude session's working folder to the workspace, so app-side git integrations operate on the workspace repo and not the reference.
- Optional hardening: extend the guard to report `.git/` changes separately from source changes, so metadata-only events are easy to classify.
