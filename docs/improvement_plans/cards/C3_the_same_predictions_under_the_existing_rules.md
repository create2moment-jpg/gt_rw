# C3 The same predictions under the existing rules

Rules for every card and status: [README.md](README.md).

- Goal: F1, precision, recall and the project-style AP for distance 0.5 / 1 / 2 / 4 m, each class-aware and class-agnostic, split by FC1 sector /
  radar-only sector (+-55.8 deg, `S1/:400-403`), range band, manual / auto labels.
- Files: none to change. *(Corrected 2026-12-28: no new rules are needed, the command has the options.)*
- Steps: the module command `metrics` with `--distance 0.5|1|2|4`, with and without `--any-class`, and `--by` for the splits; export one long table (rule, split, metric, value, low, high).
- Acceptance: the 2 m class-aware row equals the number the Metrics view shows today.
- Must not: add ignore-region handling (that is a new matcher version, designed here).

## Result
