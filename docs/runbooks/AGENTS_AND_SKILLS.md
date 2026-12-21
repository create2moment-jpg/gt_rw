# Agents and skills for gt_rw

**Idea (owner, 2026-12-21):** the strong model designs; GitHub Copilot implements on the target and adapts to what it finds there; every team can ask quality
questions itself. **Agents** carry the roles, **skills** carry the procedures, and the existing rules and tests carry the truth (`AGENTS.md`, decision records,
contract tests). Each lives in one place and is read by GitHub Copilot (cloud agent, CLI, VS Code agent mode) and Claude Code alike.

```mermaid
flowchart LR
    subgraph ROLES["Agents: who"]
        A["architect"]
        I["implementer"]
        R["reviewer"]
        V["target validator"]
        M["model expert"]
        Q["quality analyst"]
    end
    subgraph HOW["Skills: how"]
        S1["decision-record<br/>sensor-state-design-decision<br/>reference-changeset"]
        S2["implement-card, write-plugin<br/>add-fact, add-reader, fix-flaky-test"]
        S3["verify, capture-change<br/>gpu-fix-round"]
        S4["answer-model-question"]
        S5["write-question, interpret-answer<br/>diagnose-weak-spots"]
    end
    subgraph TRUTH["What is true"]
        T["AGENTS.md, PROJECT_RULES.md,<br/>decisions, plans and cards,<br/>tests and contracts"]
    end
    A --> S1
    I --> S2
    I --> S3
    V --> S3
    M --> S4
    Q --> S5
    R --> T
    S1 --> T
    S2 --> T
    S3 --> T
    S4 --> T
    S5 --> T
```

## Agents

| Agent | For | Main skills | Never |
|---|---|---|---|
| `gtrw-architect` | decisions, plugin architecture, interfaces, cards, danger-zone design | decision-record, sensor-state-design-decision, write-plugin, reference-changeset | implements cards marked Copilot |
| `gtrw-implementer` | cards marked Copilot or Copilot + review, backlog items | implement-card, verify, write-plugin, fix-flaky-test, sensor-state-add-fact/-add-reader | changes a danger zone without asking |
| `gtrw-reviewer` | every change before merge, line by line for danger zones | reads `AGENTS.md` §5, decisions, contracts | edits code |
| `gtrw-target-validator` | GPU validation fix rounds, capture bit-identity | gpu-fix-round, capture-change, verify | loosens a check to pass |
| `gtrw-model-expert` | how the model works, why, what to try (GT and 1v5r) | answer-model-question, reference-changeset | answers without `path:line` or without both consumers |
| `quality-analyst` | any team: where and why the model loses quality, scorecards, comparisons | sensor-state-write-question, -interpret-answer, -diagnose-weak-spots | changes facts or code |

## Skills

| Skill | Makes repeatable | Source of truth |
|---|---|---|
| `gtrw-implement-card` | one card from spec to verified report | the plan's card |
| `gtrw-verify` | all checks with exact commands and results | `AGENTS.md` §5 "Run and test" |
| `gtrw-write-plugin` | a switchable feature package | `docs/runbooks/WRITE_A_PLUGIN.md`, decision 0013 |
| `gtrw-capture-change` | capture changes with the bit-identity check | `AGENTS.md` §5 zone 1 |
| `gtrw-gpu-fix-round` | fixing a failed GPU validation | `AGENTS.md` §6, `GPU_VALIDATION.md` |
| `gtrw-fix-flaky-test` | finding a race instead of loosening | `AGENTS.md` §5, `roadmap/HANDOVER_PLAN.md` H2 |
| `gtrw-reference-changeset` | a reference change as a change set | `PROJECT_RULES.md` §4 |
| `gtrw-answer-model-question` | grounded model answers for GT and 1v5r | `AGENTS.md` §2-4 |
| `gtrw-decision-record` | a decision record kept consistent with plans and tests | `docs/decisions/` |
| `sensor-state-design-decision` | binding decisions of the sensor_state module | `modules/sensor_state/docs/DECISIONS.md` |
| `sensor-state-add-fact`, `sensor-state-add-reader` | new properties and data sources for sensor_state | module design and interface |
| `sensor-state-write-question`, `-interpret-answer`, `-diagnose-weak-spots` | quality questions, honest answers, the weak-spot loop | sensor_state interface, `ERROR_BUDGET.md`, `PLAN_W47.md` |

## Rules for the set
- **Skills point, they do not copy.** A rule lives in `AGENTS.md`, `PROJECT_RULES.md`, a decision or a test; the skill names where. When they disagree, the rule
  and the test win and the skill is corrected in the same change.
- **One file per agent per tool:** `.github/agents/<name>.agent.md` (Copilot) and `.claude/agents/<name>.md` (Claude Code), same text. Skills once, in
  `.claude/skills/<name>/SKILL.md` (Copilot reads this folder too).
- **New danger zone, new plan or new runbook:** add or update the matching skill in the same change.
- **When a module leaves the repository,** its `sensor-state-*` skills go with it.
