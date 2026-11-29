# Knowledge base

## Model documentation ✅
`docs/ground_truth/` covers the GT model in 13 documents:
- architecture overview
- configuration reference
- module reference
- query lifecycle
- feature extraction and sampling
- training and losses
- inference and tracking
- tensor reference
- code navigation
- glossary
- findings
- evaluation and visualisation infrastructure

Every claim cites `path:line` in the reference. **Start with** `01_architecture_overview.md`, and use `09_code_navigation.md` to jump from a concept to the code.

## Design study 🔵
`docs/design_study/` holds one record per design decision of the sparse-detection head and the encoders (IDs DC-Q/F/T/E/R-xx). Each record covers:
- what is implemented
- the options
- the likely motivation
- **separate verdicts** for the offline GT model and the online 1v5r model
- ranked improvements with experiments
- how to observe the decision in the workbench

Areas:
| Folder | Subject |
|---|---|
| `queries_temporal/` | Queries, memory, tracking |
| `fusion_decoder/` | Fusion, sampling, decoder |
| `training/` | Losses, matching, denoising |
| `encoders/` | Camera, lidar, radar encoders |
| `1v5r/` | The online camera-radar model |

## Sensors 🔵
`docs/sensors/` covers lidar, radar and camera properties and artefacts, plus classical fusion and tracking (KF/IMM, JPDA/MHT/PMBM, CFAR, ghosts, …). Each topic is mapped to this model's inputs, to debugger checks and to preprocessing or model ideas. `IDEAS.md` holds the ranked list.

## Findings 🟡
`docs/ground_truth/11_findings.md` is the register of known issues F-01…F-55, with category and status (confirmed, reported or hypothesis). The status says how sure we are.

## Research roadmap
`docs/research/ROADMAP.md` lists P0 (correctness) to P4 (foundation-model directions), with the evaluation protocol and experiment order.
