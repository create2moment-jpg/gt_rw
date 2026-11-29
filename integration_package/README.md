# Integration package

This folder holds everything needed to bring workspace work into the GT reference project. You apply it as a
patch, when you choose to.

## Philosophy

We build the workbench as an **independent product**, as if a third-party company had been given the job. It has
its own repository, environment, tests and docs, and it works without being inside the GT project. Because we
know the full reference code, each delivery is designed to be easy to integrate. It names exact target paths
and config entry points, keeps the change additive, and comes with validation and rollback steps. The full
principles are in [../roadmap/BACKLOG.md](../roadmap/BACKLOG.md#guiding-philosophy-build-it-like-an-independent-vendor-integrate-it-as-a-patch).

Nothing here is ever applied automatically. Applying a patch is a separate activity that the owner approves
and carries out (PROJECT_RULES.md section 4).

## Layout

| Path | What |
|---|---|
| `changesets/<name>/changeset.toml` | What to deliver: workspace sources mapped to target paths in the reference |
| `changesets/<name>/INTEGRATION.md` | Change-set-specific notes: purpose, touch points, config, validation |
| `changesets/_template/` | Copy this to start a new change set |
| `patches/<name>.patch` | Generated git-style patch, paths relative to the reference root |
| `patches/<name>.manifest.json` | Generated: files, kinds (add/modify), hashes before and after |
| `docs/INTEGRATION_GUIDE.md` | **For the owner:** review, check, apply, validate, roll back |
| `docs/AUTHORING_CHANGESETS.md` | **For developers:** how to write a change set and build its patch |

## The flow in one picture

```
workspace (develop + test standalone)
   │  changesets/<name>/changeset.toml
   ▼
tools/integration/make_patch.py build <name>     reads the reference, writes only in the workspace
   │  patches/<name>.patch + .manifest.json
   ▼
owner review  →  make_patch.py check <name>  →  git apply --check  →  git apply      (owner, in the reference)
   │
   ▼
validation steps (INTEGRATION.md)   ── problem? ──►  git apply -R   (rollback)
```

## Quick commands

From the workspace root:

```powershell
py -I -B tools\integration\make_patch.py list
```

```powershell
py -I -B tools\integration\make_patch.py build <name>
```

```powershell
py -I -B tools\integration\make_patch.py check <name>
```

Then follow [docs/INTEGRATION_GUIDE.md](docs/INTEGRATION_GUIDE.md).

## Status

| Change set | Kind | Status |
|---|---|---|
| [`capture_adapter`](changesets/capture_adapter/INTEGRATION.md) | additive: 10 new files in `gt_workbench/` | 🟡 Ready for your review. Patch built, checked and rehearsed; GPU validation pending (B1) |
