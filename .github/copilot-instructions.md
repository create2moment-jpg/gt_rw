# Copilot instructions

Follow `AGENTS.md` at the repository root. Key points:

- The model code lives in a separate, **read-only** reference project (path in `config/reference_project.toml`). Never suggest edits that are applied there directly; changes go through `integration_package/changesets/`.
- Answer from the docs first: `docs/ground_truth/` (what), `docs/design_study/` (why, options, verdicts), `docs/ground_truth/11_findings.md` (known issues), `docs/sensors/` (sensor physics, classical methods).
- Cite `path:line` in the reference and decision IDs (DC-xx, F-xx). Mark inferences.
- Every model recommendation must cover both consumers of the head: the offline DYO ground-truth model and the online 1v5r camera-radar model (QNN/latency).
- Workspace code is Python stdlib only and build-free ES modules; the workbench is config-agnostic (use the run manifest profile, never GT-specific constants).
