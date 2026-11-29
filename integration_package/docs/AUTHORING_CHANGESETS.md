# Writing a change set (for developers)

A change set is how a workspace feature is delivered to the reference project. Build and test the feature in
the workspace first. Write the change set last, once the feature is done.

## Steps

1. Copy `integration_package/changesets/_template/` to `integration_package/changesets/<name>/`.
2. Edit `changeset.toml`:
   - `[[files]]` entries map a workspace `source` (file or folder) to a `target` path relative to the
     reference root. Folders are copied recursively. `__pycache__`, `*.pyc` and the `exclude` globs are skipped.
   - Prefer **new files in a new folder**. To edit an existing reference file, put the complete new version
     of that file in the workspace (for example under `changesets/<name>/overrides/`) and map it to the
     existing target. The builder turns it into a diff. It refuses to build unless `decision_record`
     points to a proposal in `docs/decisions/` (PROJECT_RULES section 4).
3. Fill in `INTEGRATION.md`: purpose, touch points, config, dependencies, validation and rollback notes. Be
   specific to this codebase: name the exact module, config function or hook point.
4. Build and check:

   ```powershell
   py -I -B tools\integration\make_patch.py build <name>
   ```

   ```powershell
   py -I -B tools\integration\make_patch.py check <name>
   ```

5. Optionally rehearse on a scratch copy of only the affected folders, never on the reference itself:
   copy them to `artifacts\scratch\`, then run `git apply --check` there.
6. Commit the change set, the patch and the manifest together. Update `integration_package/README.md`
   (status table) and `roadmap/README.md`.

## Rules the builder enforces

| Rule | Why |
|---|---|
| Output only inside the workspace, never inside the reference | PROJECT_RULES section 1 |
| Targets are relative, with no `..` and no absolute paths | The patch cannot escape the reference root |
| Text (UTF-8) only, no binary files | Patches stay reviewable; models and data never go into the reference |
| Editing an existing file needs `decision_record` | PROJECT_RULES section 4 |
| No two sources for the same target | Clear ownership of every file |

## Design checklist (the independent-vendor test)

- [ ] Does the feature run and pass its tests in the workspace without the patch?
- [ ] Is the change additive? If not, is there a decision record and a non-invasive alternative?
- [ ] Is every touch point with the GT code listed in `INTEGRATION.md`?
- [ ] Can it be switched off by config alone, without removing files?
- [ ] Are the validation and rollback steps concrete and runnable?
