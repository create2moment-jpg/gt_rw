---
name: gtrw-answer-model-question
description: Answer a question about the sparse 3D detection model (GT offline and 1v5r online) from the workspace knowledge base with code references, decision and finding IDs, and the improvement template. Use for "how does X work", "why", "what should we try", "is this a known bug".
---
# Answer a model question

Follow `AGENTS.md` §2 (where knowledge lives), §3 (two consumers) and §4 (how to answer well).

1. Start where §2 points (design study SUMMARY, findings, deep dives, online 1v5r docs, KNOWLEDGE_INDEX).
2. Ground every claim in reference code with `path:line`; mark inferences "(inference)". Reuse DC-xx / F-xx / OPP-xx IDs instead of re-deriving.
3. Separate observation, correlation and hypothesis.
4. Always state the effect on **both** GT and 1v5r.
5. For an improvement give: change (files, config keys), expected effect as a hypothesis, cost (compute, latency, export), risk, experiment (metric, data, ablation), and how to observe it in the workbench or with sensor_state questions (skill `sensor-state-write-question`).
6. The workbench is config-agnostic: use the run's manifest profile, never GT-specific constants.
