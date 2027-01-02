# Judge label suspicions

A rule on the page [GT quality](gt_quality.md) says "this label may be wrong". How often is it right? Look at 30 cases, one key each, and you know in which range the answer lies. The wrong ones go to the label team as a list.

## How to use it
1. Sidebar > Data > **GT quality**. Click a rule under *Tracks* or *Boxes*.
2. Press **Judge 30 random cases** (or **Continue, 12 of 30**). The Sensor Player opens the first case: the object is selected and in the middle of the camera, the 3D view and the bird's-eye view.
3. Answer with one key. The next case opens by itself. Stop when you like: every answer is saved at once. Going to another tab ends the judging; *Continue* on GT quality takes it up again.

| Key | What it does |
|---|---|
| `w` | **Label wrong** |
| `r` | **Label fine** |
| `u` | **Unsure**: you looked and cannot say. It counts both ways in the range |
| `s` | Skip. It comes back at the end of the block |
| `z` | Undo the last answer, then the one before it. A case that was skipped before is skipped again |
| `e` | Note for the label team, at most 500 characters, saved with your answer. `Enter` keeps it |
| `x` | Leave, back to GT quality |

The keys work only while the bar is there, never while you type, and only when the case is drawn. A held key counts once. The keys of the player still work: the arrow keys show the frames beside the case, and you can answer from there.

The bar says what made the rule fire, with its value, the class and the distance. For *Track has a hole* and *No lidar point in the box* it reminds you that a hidden object is right without a label or a point.

## The path beside the buttons
The small picture shows the object **from above, fixed in the world**, up to five frames before and after. It is turned so that the object drives to the right. Blue is this label and what made the rule fire, white are its other labels, grey are other objects. The bar at the top right is the scale.

| Rule | What is marked |
|---|---|
| Jumps beside its path | dotted: where it belongs between its two neighbours; blue line: the offset |
| Turns around | an arrow for every heading. The blue one is turned against most labels of the track |
| Class, length changes | this box, with what it usually is |
| Track has a hole | blue dots: the frames without a label |
| Track ends, a new one goes on | dashed: the new track; blue line: how far it starts from where the old one would be |
| Two boxes on one place | dashed: the second box |
| No lidar point in the box | the plain path |

The number in the picture is always the one of the rule. When the drawn labels do not give the same number, nothing is marked and the picture says *path only*. When our own position is missing, or the object has one label only, a sentence stands there instead.

## Is a label missing?
The line *Several models see it, no label* on [GT quality](gt_quality.md#missing-several-models-see-it-no-label) gives cases without a label. The keys are the same, the question is another one:

| Key | What it means here |
|---|---|
| `w` | **Label missing**: a real object, and it should have a label |
| `r` | **No label needed**: nothing is there, or your labelling rules leave it out |
| `u` | **Unsure** |

- **Look at camera and lidar first.** The dashed boxes are what the models think, one colour per model, with its name and score. They follow the arrow keys. No object is selected, because there is none.
- The small picture shows the boxes of each model in the same colours, and the labels around them in grey.
- The result reads *a label is really missing in x to y % of the sequences with such a suspicion*. It belongs to these models. Another night of the same configs keeps your answers. With another config the old answers are counted beside the result, and you are asked again.
- The table for the label team has the place and the size as a hint where to label, never as a finished label.
- Correct the test labels only together with a new score of **all** models. The places come from these models, so corrections favour them.

## Two orders
- **Random**: one case of each sequence, drawn by chance. Only these give a range. They are judged in blocks of 30, and the range appears at the end of a block: whoever stops when the number looks good would bend it.
- **Largest first**: the most striking cases. Good for finding errors, never a share.

## Read the result
> Judged 30: label wrong in 42 to 86 % of the sequences with this suspicion

- It is about **sequences with this suspicion**, not about all labels. Do not multiply it with the number of cases.
- Fewer than 10 judged cases give no range. When fewer than 30 sequences have the case, the page says that this is all there is.
- **Test sequences:** the rate may be used to correct labels, never to set a limit or to choose training data. The sentence stands beside the rate.
- **Training sequences:** the scene facts hold the first ones by time, so this is not yet a rate for all training data.
- "25 of 30 judged, 5 new cases before this point": new data came in between. *Continue* shows the new cases first. A label that was corrected after your answer is asked again, and the bar says so.

**Download for the label team** at the end of a block: a CSV file with every label judged wrong for these data (test or training), with your notes. The end of a block also shows the file with your answers and a button to copy its path: keep a copy of that file.

## When something is wrong
| The bar says | What to do |
|---|---|
| Not saved | The case stays open. Do what the message says, then *Try again* |
| No run here shows this recording | *Player settings*: set the original dataset folder, then *Open it again*. Or skip it |
| This object has no box in this frame | Skip it, or answer Unsure |
| The filters of the workbench hide this object | *Show every box* |
| The labels changed, so the cases were read again | Nothing. Your saved answers stay |
| Another sequence is on screen | *Back to the case* |
| The cases are not there yet | The workbench was started again since the search. *Back to GT quality*, then *Find them* |

## Limits
- The 8 rules about labels and the missing labels only. The 4 rules about time concern a whole frame, and one box does not show them.
- The next case is loaded while you look at this one. Answering faster than the disk reads means waiting for it.
- One person judges. There is no comparison of two reviewers.
- Needs the sensor state, scene facts and the original data. Plug-in `task.label_review`: off, GT quality and the player are as before.

## Try it with made-up data
`.venv/Scripts/python.exe -X utf8 -B tools/synth/label_review_demo.py` makes 44 short drives with planted label faults, results of two made-up models, cars without a label (also one in a row of parked ones) and ghosts that both models see, and starts a separate workbench on `127.0.0.1:8847` with its own settings and answers in the temp folder. `--points 380000 --read-s 1.2` imitates real frames on a slow disk, `--models 1` a folder with one model.

## Code
`frontend/js/tabs/ext/`: `label_review.js` (bar, keys, steps), `label_review_logic.js` (words), `label_review_api.js`, `label_review_style.js`, `label_review_line.js` (the line on GT quality), `label_path.js` and `label_path_view.js` (the path: geometry, drawing), `player_case.js` (`openCase`: one case on the screen). `sensor_state_layer.js` finds the frame, draws the boxes of the models and reads the next recording ahead.

`backend/gtdebug_backend/label_review/` (draw, range, file of the answers) and `ext/label_review.py` (`/api/x/label_review/`: `queue`, `judge`, `summary`, `export`; for missing labels also `start`, `cancel`). The answers are in `label_review/judgements.jsonl` beside your settings file, never in the repository.

Tests: `tests/frontend/test_label_review.js`, `tests/frontend/test_label_path.js`, `tests/frontend/test_missing_labels.js`, `tests/backend/test_label_review.py`.
