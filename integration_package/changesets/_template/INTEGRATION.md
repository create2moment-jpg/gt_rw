# <Change set title>

| | |
|---|---|
| Change set | `<name>` |
| Version | 0.1.0 |
| Kind | additive / edits existing files |
| Decision record | none (additive) / `docs/decisions/....md` |
| Approved by / date | |
| Applied on / baseline | |

## Purpose
What this delivers and why, in two or three sentences.

## What changes in the reference
| Target | Kind | Notes |
|---|---|---|
| `path/inside/reference/...` | add | |

## Touch points with the GT code
Name the exact modules, config functions (for example `get_run_config_loomy_temporal_gt`), hooks and
entry points used. Note anything this relies on that could change upstream.

## Config and switches
How to turn it on and off without removing files.

## Dependencies
Packages and versions, if any. Installing them is the owner's decision.

## Validation
1. Smoke test: command and expected output.
2. Equivalence or regression check: command and pass criterion.
3. `integrity.py verify` lists exactly the targets above.

## Rollback
`git apply -R <WS>\integration_package\patches\<name>.patch` from the reference root, plus any extra steps
(for example config entries to remove).
