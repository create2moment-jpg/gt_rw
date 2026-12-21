# Agents and skills for sensor_state

**Idea (owner, 2026-12-21):** the strong model designs, Copilot implements, and every team asks questions itself. Agents carry the **roles**, skills carry the
**procedures**, and the contracts (tests, schemas, decisions) carry the **truth**. Each lives in one place and is read by GitHub Copilot (cloud agent, CLI,
VS Code agent mode) and by Claude Code alike.

```mermaid
flowchart LR
    subgraph ROLES["Agents: who"]
        A["architect"]
        I["implementer"]
        R["contract reviewer"]
        N["analyst"]
    end
    subgraph HOW["Skills: how"]
        S1["design-decision"]
        S2["implement-card<br/>add-fact, add-reader"]
        S3["verify"]
        S4["write-question<br/>interpret-answer<br/>diagnose-weak-spots"]
    end
    subgraph TRUTH["Contracts: what is true"]
        D["DECISIONS.md, interface"]
        T["tests, JSON Schemas,<br/>architecture rules"]
        C["IMPLEMENTATION_CARDS.md"]
    end
    A --> S1 --> D
    I --> S2 --> C
    I --> S3 --> T
    R --> T
    R --> D
    N --> S4 --> D
```

| Agent | For | Uses skills | Never |
|---|---|---|---|
| `sensor-state-architect` | danger zones, new interfaces, Opus cards | design-decision, write-question | implements Copilot cards |
| `sensor-state-implementer` | Copilot cards | implement-card, add-fact, add-reader, verify | changes a danger zone without a decision |
| `sensor-state-contract-reviewer` | every change before merge | (reads the contracts) | edits code |
| `sensor-state-analyst` | any team: "where and why do we lose quality", scorecards, comparisons | write-question, interpret-answer, diagnose-weak-spots | changes facts or code |

| Skill | What it makes repeatable |
|---|---|
| `sensor-state-implement-card` | one card from spec to verified report |
| `sensor-state-add-fact` | a new property with units, unknown rule, version, hand-calculated test, eye check |
| `sensor-state-add-reader` | a new dataset or model-output source as a plug-in, without losing labels or leaking names |
| `sensor-state-verify` | all checks with exact commands and results |
| `sensor-state-design-decision` | a binding decision with record, documents, cards and an executable contract |
| `sensor-state-write-question` | a plain question as a six-slot question file, with the known traps |
| `sensor-state-interpret-answer` | honest reading: enough data, unknown share, ranges, chance findings, cause before fix |
| `sensor-state-diagnose-weak-spots` | the full loop from "where do we lose quality" to a checked fix plan |

**Where the files are** (repository root, because the tools look there): skills in `.claude/skills/<name>/SKILL.md` (read by Copilot and Claude Code), agents in
`.github/agents/<name>.agent.md` (Copilot) and `.claude/agents/<name>.md` (Claude Code, same text). They belong to the module: when it moves to its own
repository, they move with it.

**Why it gives more reach:** the analyst lets other teams ask without us; the implementer and reviewer keep Copilot inside the contracts on the target; the
architect skill makes every new decision executable. Rule for all: when a skill and a test disagree, the test wins, and the skill is corrected.

**Keep them current:** a changed command, file name or rule is updated in the skill in the same change (card S0.4 sets the final names after part 1b).
