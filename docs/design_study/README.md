# Design study: sparse-detection and tracking head

**Subject:** `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/` (`SD/`) in the reference project.

**Consumers:**
- the **DYO ground-truth model** (`sparse_detection_temporal_ground_truth*`, offline, lidar + cameras)
- the **1v5r online model** (`*_1v5r*`, camera + 5 radars, deployed)

**Purpose:** for every significant design decision, record:
- what is implemented
- which options existed
- what probably motivated the choice
- whether it is right **for each consumer**
- what to try instead

Both consumers share code but not constraints: GT is offline, has no latency budget and can use future frames, while 1v5r is online, quantised (QNN) and latency-bound. A choice can therefore be right for one and wrong for the other.

These documents are written to be read by people **and by coding assistants** (Copilot, Claude). Every claim cites `path:line`, and every decision has a stable ID.

## Index

| Area | Folder | Decisions |
|---|---|---|
| Queries, temporal memory, tracking | `queries_temporal/` | DC-Q-xx |
| Feature fusion, sampling, decoder, prediction head | `fusion_decoder/` | DC-F-xx |
| Targets, matching, losses, denoising, loss weighting, decoding/export | `training/` | DC-T-xx |
| 1v5r online model (config, radar path, quantisation) | `1v5r/` | DC-R-xx |
| Cross-cutting summary and ranked opportunities | `SUMMARY.md` | links |

Related:
- `../ground_truth/` (descriptive reference docs 01-12)
- `../ground_truth/11_findings.md` (bugs/issues F-xx)
- `../research/ROADMAP.md` (P0-P4)
- `../sensors/` (classical sensor processing, fusion and tracking)

## Decision record template

Each decision is one section in its area file, using exactly these headings.

```markdown
## DC-<A>-<nn>: <short title>

**Code:** `SD/<file>.py:<lines>` (class/function names) · **Config:** `<key>` (GT value / 1v5r value / default)

### What is implemented
Precise description with equations where useful. Shapes with concrete GT and 1v5r values.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** … | | | |
| Alternative A | | | |
| Alternative B | | | |

### Likely motivation (inference)
Evidence-based reasoning: code comments, export/QNN constraints, config history, naming, tests. Clearly labelled as inference.

### Verdict
- **GT (offline):** keep / revisit / change, and why.
- **1v5r (online):** keep / revisit / change, and why.

### Improvement options
Ranked. Each with expected effect (hypothesis), cost (compute, latency, export), risk, and an experiment (metric, data, ablation).

### How to observe it in the workbench
Which tab/card/tensor shows this behaviour; which capture level is needed; what is not observable yet.

### Ask an assistant
One or two ready-to-use prompts that reference this record, e.g. "Using docs/design_study/…#dc-f-03 and SD/deformable_cross_attention.py, propose a QNN-friendly multi-point weighted sampling change and its test."
```

## Rules
1. **Code first:** read the actual implementation; cite `path:line` (relative to the reference root, `SD/` alias allowed).
2. **Label inferences:** "(inference)" for anything not directly verified, especially motivations.
3. **Separate the two consumers** in every verdict.
4. **No duplication:** link to `../ground_truth/*` for description and to F-xx findings for bugs; add the design reasoning.
5. **Scope:** `project/tmp/` is the owner's personal collection and **not** a source of truth.
