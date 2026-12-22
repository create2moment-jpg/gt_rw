# Sensor state & evaluation platform (production path)

**Status:** designed. The core exists and is verified on **synthetic** data only (`features/query_and_cohorts.md`, W13/W32).
This folder tracks what is needed to make it work on the **real Loomy test set**, serve the team, and feed the standard evaluation.

**Owner request (2026-12-12):**
> For a given Loomy test set, I create a sensor state data which I can query with Databricks. Once I do a normal evaluation
> it stores the predictions and GT. Using GT and predictions I can calculate custom metrics on the fly. I want to test it
> locally and, if it works, host it on a compute instance so anyone can use it: load the run, read the data, compute live
> performance metrics and compare two runs on these custom metrics. If it is useful, an easy way to integrate these
> metrics into our standard evaluation set.

Source brief: `docs/research/briefs/sensor_state_evaluation_platform_prompt.md` (transcription of the owner's PDF
"Prompt: Sensor State & Evaluation Intelligence Platform"). Principle from the brief: *not another metric calculator, an
evaluation data platform that answers why a model succeeds or fails.*

## The flow in one picture

```
Loomy test set ──(A) state materialisation, once per dataset version──▶ scene/frame/object/track state (Parquet)  ─┐
                                                                                                                  ├─▶ query (DuckDB locally, Databricks/Spark later)
normal evaluation ──(B) prediction + GT sink, once per model run─────▶ prediction (Parquet) ─(C) match once, versioned─▶ evaluation_record ┘
                                                                                                                  │
                                           (D) metric registry: custom metrics on the fly, same population for run A and B ◀┘
                                           (E) hosted read-only service for the team      (F) promote a metric into the standard evaluation
```

(A) exists for bundles. (B), (D)-registry, (E), (F) and the real-data path of (A) are the work tracked here.

## Concept (2026-12-21, start here)
The scope grew from an evaluation platform to a shared **situation library** for model, data, label and release work.

| File | Purpose |
|---|---|
| [MODULE_REQUIREMENTS.md](MODULE_REQUIREMENTS.md) | **Requirements** (agreed): self-contained module, three hosts |
| [Design](../../modules/sensor_state/docs/DESIGN.md) | **Design:** building blocks, config files, patterns, how to extend |
| [BIG_PICTURE.md](BIG_PICTURE.md) | **Start here:** all systems, the 19 interfaces, ideas and where they plug in, parked challenges |
| [Agents and skills](../../docs/runbooks/AGENTS_AND_SKILLS.md) | **Agents and skills** for all of gt_rw (Copilot and Claude Code), incl. the sensor_state skills |
| [TARGET_TRIAL.md](TARGET_TRIAL.md) | **Trial on the target:** chosen approach (DR-22), steps on an A6000 subset, what to bring back |
| [IMPLEMENTATION_CARDS.md](IMPLEMENTATION_CARDS.md) | **Cards for Copilot:** who does what (Opus / Copilot / review), phases S0-S5, acceptance per card |
| [W36_TO_W47.md](W36_TO_W47.md) | **W36 to W47, item by item:** nothing of W36 is lost |
| [MODULE_INTERFACE.md](MODULE_INTERFACE.md) | **Interface** (draft for review): tables, keys, questions, command line, readers |
| [concept/archive/FRAMEWORK.md](concept/archive/FRAMEWORK.md) | **Main design:** six slots, nine parts, stress test with 24 questions, order |
| [concept/archive/STATE_METADATA.md](concept/archive/STATE_METADATA.md) | **Foundation:** Loomy metadata joined with the sensor state |
| [concept/archive/METADATA_CATALOGUE.md](concept/archive/METADATA_CATALOGUE.md) | All metadata found in the code: map, weather, driver, scenarios, labels |
| [concept/archive/SENSOR_STATE_CATALOGUE.md](concept/archive/SENSOR_STATE_CATALOGUE.md) | All sensor state properties, with a trial on 237 real objects |
| [concept/ERROR_BUDGET.md](concept/ERROR_BUDGET.md) | First user of the framework: where 1v5r loses quality and why |
| [concept/archive/CONCEPT.md](concept/archive/CONCEPT.md) | The idea, block diagrams, traps, stages, open questions |
| [concept/archive/OPTIMIZER.md](concept/archive/OPTIMIZER.md) | Improvement finder: from a target to the few weak spots worth fixing |
| [concept/archive/VISION.md](concept/archive/VISION.md) | One page for other teams |
| [concept/PLAN_W47.md](concept/PLAN_W47.md) | Work items D0-D9; sets the order where it differs from ROADMAP.md |

## Navigate
| File | Purpose |
|---|---|
| [REQUIREMENTS.md](REQUIREMENTS.md) | Every requirement (brief §1-16 + the owner's 2026-12-12 request) with status and evidence |
| [GAP_ANALYSIS.md](GAP_ANALYSIS.md) | What exists, what is missing (G-xx), what is unknown (U-xx) |
| [ROADMAP.md](ROADMAP.md) | Phases SSP-0..5 with exit criteria and verification |
| [design/ARCHITECTURE.md](design/ARCHITECTURE.md) | Target architecture, interfaces, data flow, hosting, security |
| [design/CODE_LAYOUT.md](design/CODE_LAYOUT.md) | Where each piece of code and test lives (existing and planned) |
| [status/](status/) | Dated progress notes |

## Related
`docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §3 · `schemas/evidence_v1.md` · `features/query_and_cohorts.md` ·
`features/modelbench.md` (own evaluator, prediction exchange format) · `docs/decisions/0001-data-loading-via-loomy.md` ·
`integration_package/README.md`
