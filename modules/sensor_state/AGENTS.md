# Instructions for coding assistants: sensor_state

Applies to `modules/sensor_state` and its plug-in packages `modules/sensor_state_*`. The repository rules (`AGENTS.md` at the root) apply as well.

| Read first | Why |
|---|---|
| `docs/DECISIONS.md` | binding decisions DR-01 to DR-25; a change needs a new record |
| `docs/DESIGN.md` | building blocks, plug-ins, config, storage |
| `../../feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md` | tables, keys, commands |
| `../../feature_development/sensor_state_evaluation_platform/IMPLEMENTATION_CARDS.md` | what to build next, who, acceptance |
| `README.md` | commands, store layout, plug-ins, versions |

**Use:** agent `gtrw-implementer` with skills `gtrw-implement-card`, `sensor-state-add-fact`, `sensor-state-add-reader`, `gtrw-verify`; `gtrw-reviewer` before merge.

**Danger zones (stop and ask):** `core/keys`, the fact contract and level registry (`core/spec`, `core/levels`), the store layout and manifests (`store/`), the plug-in API (`plugins.py`, `ports.py`), the CLI contract and `contract/schemas/`, `core/versions.py`.

**Never:** import gt_rw or the reference project; supplier names in this package (they belong in the dataset plug-in packages next to it); unknown written as 0 or "no"; location, street, city, vehicle number or recording names anywhere; machine paths in files; changing a fact without raising its version and running `python tests/fact_sources.py` on purpose.

**Check:** `python -m pytest -q -p no:cacheprovider tests` in both packages (real-sample tests: see the plug-in package README), `ruff check`.
