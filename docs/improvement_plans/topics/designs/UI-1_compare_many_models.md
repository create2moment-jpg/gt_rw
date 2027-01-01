# UI-1: compare many models in the Sensor Player

Status: **adopted** (built 2027-01-01, with the changes below). Origin: the owner, 2027-01-01: "is it possible to scale with this set up ... when the number of candidates increases".

## Problem
Two models already fill the column beside the views (`frontend/js/tabs/ext/result_layers_panel.js`, `result_layers_combos.js`).

| Today | Grows with n models |
|---|---|
| a card of 4 lines per model, full run names | 4 n lines |
| the name again in "Who has the object?" and in "This sequence" | 3 n names |
| combination rows | up to 2 x 3^n |
| filter kept as a list of combinations (`st.picks`) | 2^n keys; lost when another model is switched on |
| every shown model takes part in the filter | a model with a short range removes far objects for all |
| one box per model above the views, with its name | second line from 5 models |

## Use
1. Which candidate is best here? 2. What does A find that B does not? 3. What does nobody find? 4. Show me that object.
Many candidates (more than 8) are ranked on the Scorecard over all recordings; the best few come into the player. The player stays at 8: more box colours cannot be told apart.

## Design
**One table, one line per model.** It replaces the cards, "Who has the object?" and "This sequence".

```
Models                                    Common|Own  Choose  Add
  show  #  name                filter     F1   missed  false   ...
  [x]   -  GT                  [has]
  [x]   1  ...loomy_lightweight [has]     0.96    7     25     ...
  [x]   2  full_run_gen7_model  [not]     0.79   34    143     ...
Labelled objects:  found by all 20 | by some 9 | by none 6
9 objects in 31 frames                                  Clear
  PassengerCar  from 12 m   14 frames, 3 to 16
```

1. **Filter: one wish per model, three states.** any (default, no mark) -> has -> has not -> any. An object fits when every wish holds. Nothing else is stored:
   `st.want: {[family | 'gt']: 'has' | 'not'}`. has = state `full`; not = `empty` or `other`; `none` (cannot judge) fits neither wish, but hurts only if that model has a wish.
   Wishes of models that are not shown are kept, not applied. Cost: n.
2. **Three groups for question 3**, always three whatever n is: labelled objects found by all / some / none of the shown models that can judge them (at least one can). Click = filter, `st.group`.
   It adds to the wishes. This replaces the combination rows.
3. **Above the views**: the same wishes as small marks. Up to 3 models: number and short name. From 4 on: number only, the name appears on those with a wish and in the tooltip. One line at 8.
4. **Short names**: the words all names share are left out at the front, then the middle is cut, never the end ("...loomy_lightweight"). Full name in tooltip and details.
   The number is the place in the list, the one Alt+1..8 already uses.
5. **Details on demand** (the "..." of a row): score limit, range, classes, checkpoint, precision, recall, wrong class, only, colour, line, role, Solo.
   A limit that was moved shows as a small value in the row, so a changed score is never hidden.
6. **Sort** by a click on F1, missed or false; numbers and colours stay with the model. Best value of a column is bold.
7. **Also computed for this sequence** becomes one closed line "4 more runs of this recording", opened on a click.
8. Notes under the table (common ground, out of range) become one line with the rest in "why these numbers".

## Changed after the review
- The filter is only above the views; the table keeps its width for names and numbers. Tick = has, a separate "not", instead of one button with three states.
- No sorting and no bold best value: lines would move while a slider is held, and the numbers are not always like for like.
- Groups and wishes replace each other; groups count labels per frame, as "missed" does. Without labels neither the GT wish nor the groups count.
- The card of an object leaves out the distances between every pair of models from 4 models on.
- Lost on purpose: the filter "every model names it wrong" and the rows "cannot judge".

## Logic (pure, tested)
- `objectsOf(set, ev, sel)` -> events, each with a state per layer (one pass; the code of `combosOf` without the rows).
- `fits(event, wants, group)` -> boolean; `pick(events, ...)` -> the `Picked` of today, so views, steps, strip and list need no change.
- `groupOf(event)` -> all | some | none | null. `shortNames(names, max)` -> string[], always different from each other.
- `combosOf`, `boxKeys`, `boxesOf`, `comboWords` go away.

## Rejected
- Keep the rows, fold them: still 3^n. An UpSet plot: made for sets, hard to read at first sight, same growth.
- A reference model with every other compared to it: good for the Scorecard; here has / has not says the same.
- More than 8 models drawn at once.

## Check
2, 5 and 8 models: one line above the views at 1700 px, the table under 320 px high with details closed; each filter against a count by hand; keyboard; dark and light.
