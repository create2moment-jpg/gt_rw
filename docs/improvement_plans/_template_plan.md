# Topic or config

Applies to: (config names). Status: **idea | planned | running | measured | adopted | rejected**. Origin: `brainstorms/...`.

## Overview
| ID | Plan | Training needed | Cost | Status | Result |
|---|---|---|---|---|---|

## ID: name
- **Problem and mechanism** (code: path:line)
- **Change** (files, config keys, off switch)
- **Effect on 1v5r and on GT**; export risk
- **Cheapest test that can kill it**
- **Prediction, written before the test**: what gets better, what must stay the same, what must not get worse
- **Result:** score, distance, range, config, checkpoint, sequences, interval, date
- **Decision and reason**

## Prompt for Copilot (Terra)
One prompt = one reviewable change, at most about half a day. Larger plans: P1, P2 ... in order. It must work without knowing any conversation.
Every path, class and config key was checked in the code; the rest is marked "check first". Review by Claude needed before merging: yes / no.

```text
ROLE AND GOAL: ...
READ FIRST: ...
FACTS: what the code does today (file, class, function, shapes, units, axis order)
TASK:
1. file, function, signature, sketch; config key, default OFF
TESTS TO WRITE FIRST: input -> expected value
ACCEPTANCE: commands; identical output when the switch is off; what to report
DO NOT: ...
STOP AND ASK WHEN: a named symbol is missing, a shape differs, a test fails twice, another file is needed
```
