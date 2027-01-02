# Check checkpoints on unseen recordings

**For:** knowing whether a training gets better on recordings it has not seen, whether a fine-tune forgets, and how the saved checkpoints compare. A falling loss alone does not say that.

## Use

1. Record a training with checkpoints ([Training recorder](training_recorder.md)).
2. Run Control, **Check checkpoints on unseen recordings**: choose the training and the local dataset folder. Start the *Rehearsal* first (2 recordings, first and last checkpoint, about a minute).
3. Start *All*. It takes one capture per checkpoint and can run for hours. It can be stopped at any time; the next start goes on and repeats nothing.
4. Read the sentences and the table at the end of the log. Every capture is an ordinary run `<training>_step_<n>`: open two of them in **Compare** to see single objects.

## What is done

- A fixed list of validation recordings (30, with 40 frames each) is drawn once by hash and kept in `artifacts/training_records/_heldout/`. Only recordings that the capture would read are drawn: the config of the training is built and its own recording filter is applied to the index (the ground-truth config keeps manual labels only). The filter is part of the list's name, so trainings with the same filter share one list and can be compared. It is never drawn again by itself. Fewer than asked, or fewer than 20, is said before the GPU starts.
- An entry of the list is a split hash, which can hold several recordings: all of them run, and no others. A step that saw other frames than the rest is not compared.
- Each checkpoint goes through the normal capture with the config of its training. `started.json` in the training folder (for older trainings the log of their start) adds what it was given on top: settings that change the model go to every capture, and its dataset name and version replace the ones of the form. Settings that choose data are never taken over, except the few that change what the model gets as input; the others are named in the result. Settings a capture cannot take (`+key=`, `~key`) stop the check. Without both the result says so.
- The result is `artifacts/training_records/<training>/heldout/result.json`, written after every step.

## How to read it

**Share** is the share of labels with a box of the right class within 2 m. Each step gets the score limit at which it has as many false boxes per frame as the **reference**, the first step with enough boxes; otherwise a shift of the scores would look like a gain. **Change** is in percent points against the reference, with the range from drawing recordings again in pairs. A range that includes 0 is no clear difference.

| Group | Meaning |
|---|---|
| all, each class | every label, and per class |
| far | beyond 50 m |
| first 10 frames, later | by the place of the frame in the recording: the later ones have the memory of the earlier ones behind them |

- *Too few boxes*: the checkpoint barely detects anything (new weights, or a very short training). It gets no number.
- *Lower bound*: it has fewer false boxes than the reference even at the lowest score, so its share is a little too low.
- The page never says which checkpoint to take. That stays your decision.

## Limits

- Under 20 recordings with labels there is no conclusion. Recordings with the same split hash count as one.
- The range covers which recordings were drawn. It does not cover how much two trainings differ by chance (another seed), and with many groups one of them can differ by chance.
- Only validation data (`VALIDATION`). The test part (every version in the data folder) and recordings the training has seen are refused, with no switch. A test part that is there but cannot be listed stops the check. If the ledger is missing or stopped early, the check runs only when the training part and the validation part of the data folder share no recording. For a fine-tune it is not known which recordings the starting checkpoint has seen.
- Do not choose a final model on these recordings and then report the same numbers as its quality.
- At least 20 GB of free disk; each checkpoint adds one run. Delete the runs you no longer need.

## For developers

`tools/training_recorder/heldout.py` (selection, captures, result), `heldout_record.py` (what the training was started with), `heldout_list.py` (split hashes from the dataset index, filtered as the capture would), `heldout_pick.py` (the fixed list and the refusals), `heldout_measure.py` (on `gtdebug_live.choices_table`). Format `gtdebug.train_heldout` version 1, read by `backend/gtdebug_backend/headstats/heldout.py`, drawn by `frontend/js/tabs/ext/head_training_heldout.js`. Tests: `tests/backend/test_heldout.py`, `tests/frontend/test_head_training_heldout.js`.
