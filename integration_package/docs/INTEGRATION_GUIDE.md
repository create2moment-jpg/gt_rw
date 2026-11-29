# Integration guide (for the owner)

How to take a change set from the workspace and apply it to the GT reference project, check that it works,
and undo it if needed. Every step that changes the reference is run **by you**, by hand. No workspace tool
does it.

Paths used below:

- `<WS>` = `C:\Users\aneesh\work\projects\collection\GT_Research_Workspace`
- `<REF>` = the reference path in `<WS>\config\reference_project.toml`
- `<name>` = the change set, for example `capture_adapter`

## 1. Review

1. Read `<WS>\integration_package\changesets\<name>\INTEGRATION.md`. It covers the purpose, the touch
   points, config changes, dependencies and how to validate.
2. Read the patch: `<WS>\integration_package\patches\<name>.patch`.
3. Look at `<name>.manifest.json`. It lists every target as `add` (new file) or `modify` (edit to an
   existing file). A `modify` entry must come with an approved decision record in `<WS>\docs\decisions\`.
4. Record your approval in that decision record, or in `INTEGRATION.md` for purely additive change sets.

## 2. Pre-apply check (read-only)

From `<WS>`. This confirms that new targets do not exist yet and that edited files are unchanged since the
patch was built:

```powershell
py -I -B tools\integration\make_patch.py check <name>
```

It should print `OK`. If it reports drift, ask for the patch to be rebuilt. Do not force it.

Confirm the reference still matches the latest integrity baseline. After you apply the patch, the same check
should then list only the patched files:

```powershell
py -I -B tools\integrity\integrity.py verify
```

## 3. Apply (you, in the reference)

From `<REF>`:

```powershell
git apply --check --verbose <WS>\integration_package\patches\<name>.patch
```

```powershell
git apply --verbose <WS>\integration_package\patches\<name>.patch
```

Run it from the project **root**. In a subfolder, git resolves the patch paths from the repository root and
skips the files with "Skipped patch". `git apply` without `--index` changes only the working files, not
`.git\index`. If you would rather not run
git in the reference at all, apply the patch to a copy first and test there. Then copy the files listed in
the manifest across.

Confirm the result from `<WS>`. It should now say `already applied`:

```powershell
py -I -B tools\integration\make_patch.py check <name>
```

## 4. Validate

Run the validation steps in the change set's `INTEGRATION.md`. A typical change set lists:

- an import/smoke test of the new code from the reference environment;
- for adapters: the equivalence check (outputs identical with the tool on and off, V1 in
  `docs/architecture/DEBUGGER_DESIGN.md`);
- the expected new files and nothing else: `integrity.py verify` should list exactly the manifest targets
  as added or modified.

## 5. Accept the new state

When validation passes, the workspace treats the patched reference as the new baseline:

1. Create a new baseline manifest from `<WS>`: `py -I -B tools\integrity\integrity.py manifest`.
2. Change the change set's `status` to `applied` in `changeset.toml`, note the date and the baseline file
   name in `INTEGRATION.md`, and update `roadmap/README.md`.
3. Commit in the workspace.

## 6. Roll back

From `<REF>`, reverse the same patch:

```powershell
git apply -R --verbose <WS>\integration_package\patches\<name>.patch
```

Then `make_patch.py check <name>` should print `OK` again (not applied), and `integrity.py verify` against the
pre-apply baseline should show the reference unchanged. Folders that the patch created and that are now
empty can be deleted by hand.

## Notes

- **Line endings:** with `core.autocrlf=true`, git writes CRLF. Manifest hashes ignore CRLF vs LF, so
  `check` stays correct either way.
- **Binary files** are never part of a patch. Models, checkpoints and data stay outside the reference.
- **Dependencies:** if a change set needs a package, `INTEGRATION.md` names it and its version. Installing
  it is your decision and is never part of the patch.
