# Copilot instructions

**Agents and skills:** pick the agent for the role (`.github/agents/`: architect, implementer, reviewer, target validator, model expert, quality analyst) and follow the skill for the task (`.claude/skills/`). Overview: `docs/runbooks/AGENTS_AND_SKILLS.md`.

**Continuing the current work** (sensor state, model evaluation on the A6000): read `worklog/HANDOVER_TARGET.md` first and update it after each step.

Follow `AGENTS.md` at the repository root; read §5 and §6 before changing code. Key points:

- **Read-only reference.** The model code lives in a separate reference project; its path is set per machine in
  `config/reference_project.local.toml` or `$GTDEBUG_REFERENCE_PATH`. Never edit it; model changes go through
  `integration_package/changesets/`.
- **Linux first.** The target platform is Linux (Ubuntu). Never commit machine-specific paths or real data.
- **Never crash or hang.**
  - Register caches with `resources/registry.py`.
  - Route heavy work through the guard and the process pool (`parallel.py`), and keep waits bounded.
  - Wrap expensive steps in `stages.stage(...)`.
  - Declare tunables in the settings registry, not as constants.
- **Danger zones** (`AGENTS.md` §5 "Danger zones"): capture hooks, the security-gated bridges (Run Control launcher,
  Model Forensic bridge, storage, AEB jobs, Software Update), jobs / caches, schema, reference change sets. Ask before
  changing them; never loosen a security check; a capture change needs the bit-identity check.
- **Product rules.** A new feature is a switchable package (a manifest in `builtin_plugins/`, `docs/runbooks/WRITE_A_PLUGIN.md`; one `features/*.md` page).
  Every user-facing error names an in-GUI fix. Keep each file's line endings.
- **Flaky tests:** find the race. Never loosen a timeout or an assertion, never add a retry or a skip.
- **Tests and commits.** Run `tools/dev/check.py` green before every commit (it includes the frontend suite in a headless browser; there is no CI yet). The pre-commit hook
  (integrity, ruff, pyrefly ratchet) must pass; fix findings instead of suppressing them.
- **After a GPU validation run,** follow the fix-round procedure in `AGENTS.md` §6. Re-run single stages with
  `tools/validate/validate_gpu.py --stages …`.
- **Model questions.**
  - Answer from the docs first: `docs/ground_truth/`, `docs/online_1v5r/`, `docs/design_study/`,
    `docs/ground_truth/11_findings.md`, `docs/sensors/`.
  - Cite `path:line` and DC-xx / F-xx IDs, and mark inferences.
  - Cover both consumers of the head: offline GT and online 1v5r.
  - The workbench is config-agnostic: use the run's manifest profile, never GT-specific constants.
