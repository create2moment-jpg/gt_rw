# Scorecard ✅ (tab 1)

## What it answers
How good is an evaluated model, where is it weak and why, and is it better than another one? It shows the results of an overnight run or an import, one model at a time.

## How to use
1. After an overnight run press **Show results** at the end of its log, or *Scorecard* in the details (`›`) of the night in the **run** menu of the top bar, or open **Scorecard** and choose the model. The line under the choice names the model, the data and the rules.
2. Read the page from top to bottom: precision, recall, F1, false boxes and AP; the costliest weak spots; the classes; the reasons of the misses. A click leads to the objects in **Weak spots & queries**.
3. **compared with** puts a second model beside it.
4. **▶ Play all … sequences** shows the boxes of this model in the Sensor Player, with only its sequences in the list at the top. **Start at the worst sequence** does the same, beginning where the most objects are missed; finding it can take a moment.
5. **Report** makes one page about the model: **Open** or **Save** it for a colleague, **Save for AI agent** or **Copy for AI agent** for a local agent (the same page as Markdown, with rules for the reader).

An overnight run writes the same report into the `export` folder of its results: `report.html`, `report.md` (for an agent) and `report.json` (the data, for a program). They hold no recording names and no paths.

## What it needs
A results store with a matched model. Without one the page says what is missing and leads there.

## Limits
- Few sequences give a hint only; the page says so.
- Captures (a deep recording of a few sequences) are in **Capture overview**, see [run_overview.md](run_overview.md).

## Related
- `frontend/js/tabs/scorecard*.js`, `modules/sensor_state/src/sensor_state/report/`
- [How the runs work](../docs/runbooks/HOW_THE_RUNS_WORK.md), [Weak spots and queries](query_and_cohorts.md)
