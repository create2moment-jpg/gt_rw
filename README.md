# GT Research Workspace

The development workspace for researching and debugging the Ground Truth (GT) model.
The original GT codebase is a **read-only reference** at the path in `config/reference_project.toml`.
Read [PROJECT_RULES.md](PROJECT_RULES.md) before doing anything.

## Default setup

The default model setup is the **online 1v5r trifocal config** (`sparse_detection_temporal_1v5r_loomy_trifocal`: 1 camera +
5 radars, no lidar): `run_capture`, the GPU validation, Run Control and the `commands/` scripts use it when no config is
given ([decision 0006](docs/decisions/0006-1v5r-default-setup.md)). The lidar GT config
(`sparse_detection_temporal_ground_truth_loomy`) stays fully supported: select it explicitly.

## Layout

| Path | Purpose |
|---|---|
| `features/` | **Feature catalogue: what the tool does for you and how to use each feature** (start here) |
| `roadmap/` | **Project status: what is implemented and what is to do** |
| `AGENTS.md`, `.github/` | Guide for AI assistants (Copilot, Claude) |
| `docs/ground_truth/` (+ `deep_dives/`), `docs/online_1v5r/` | Model documentation for the GT model and the online 1v5r model |
| `docs/design_study/` (+ `SUMMARY.md`), `docs/sensors/` | Design-choice study with ranked opportunities; sensor and classical-methods study |
| `scenario_study/` | Driving scenarios and SAE levels: how GT and 1v5r cope, expectation matrix, improvement plan |
| `docs/KNOWLEDGE_INDEX.md` | Index by code file, concept and ID |
| `config/` | Workspace config, including the reference project path |
| `docs/architecture/` | Platform design, operating modes |
| `docs/research/` | Repository analysis and research reports |
| `docs/decisions/` | Decision records and proposals to change the reference (need approval); 0005: model runs on raw `.scene` recordings without Loomy (`features/model_capture.md`) |
| `tools/integrity/` | Baseline manifest and verification scripts (stdlib only) |
| `integrity/manifests/` | Baseline manifests of the reference project |
| `integrity/reports/` | Verification reports |
| `backend/` | Debugging backend |
| `frontend/` | Debugging frontend |
| `adapters/` | Isolated adapters that load or execute reference code (modes 2 and 3) |
| `experiments/` | Modified model variants, compared against the reference baseline |
| `schemas/` | Versioned debugging data-exchange schemas |
| `tests/` | Workspace tests |
| `integration_package/` | Change sets, generated patches, integration and rollback guide ([start here](integration_package/README.md)) |
| `tools/integration/` | `make_patch.py`: builds a reviewable patch for the reference from a change set (read-only towards the reference) |
| `artifacts/`, `logs/` | Generated outputs (git-ignored) |

## Development tools (decision 0003, T0)

```powershell
uv sync                                  # creates .venv from uv.lock (ruff, Pyrefly, pytest, hypothesis)
```

```powershell
uv run python tools/dev/check.py         # lint report + every test suite
```

The pre-commit hook blocks commits that add ruff findings or new Pyrefly type errors to a staged file (ratchet), once `.venv` exists.

Start the workbench backend with the environment's interpreter (numpy accelerates the sensor player; without it the
stdlib fallback gives the same results, slower): Linux `.venv/bin/python -I -B backend/run_backend.py --port 8765`,
Windows `.venv\Scripts\python.exe -I -B backend\run_backend.py --port 8765`. Details: `features/workbench_basics.md`.

## Integrity check

```powershell
py -I -B tools\integrity\integrity.py manifest         # create a baseline (done once)
py -I -B tools\integrity\integrity.py verify           # compare the reference with the latest baseline
py -I -B tools\integrity\integrity.py verify --quick   # size + mtime only, no hashing
```

Run these from the workspace root. They only read the reference and refuse to write inside it.
