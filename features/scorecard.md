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

## Error while we turn

Last card of the page, for every model shown there. Press **Check** (CPU only, nothing is written).

- **Question:** are the boxes and the labels from the same moment? Parked vehicles stand still, so a box that drifts sideways the faster our car turns belongs to another moment.
- **time error:** in ms with its 95 % range. **+** the boxes are late, **−** they are early. **by heading** is the same time read from the heading of the boxes, without their position.
- **off alone:** sequences that are off on their own, of those with enough turning. An error in some drives only disappears in the common time; click to play the worst one.
- **°/s columns:** how far a parked vehicle 25 m away is off sideways at that turn rate, and the share of parked vehicles that were found.
- **Who is wrong?** One model cannot tell. The same time for all models points to the labels or the lidar time; a time of one model only points to that model.
- Needs 20 sequences in which our car turns faster than 6°/s past at least 3 parked vehicles; with fewer it says so instead of giving a number.
- Our own driving is taken out, so parked vehicles on one side of the curve only do not change the time.
- "No common time error" is said only when everything above 20 ms is ruled out.
- When the error changes from frame to frame there is no time to give. Hold the mouse over a metre value: the size without the side then grows with the turn rate.
- An error that labels and boxes share cannot be seen here.

Command line: `python -m sensor_state turning --store <store> [--run NAME]`.
