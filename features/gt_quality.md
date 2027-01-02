# GT quality

Is the ground truth itself right? Sidebar > Data > **GT quality**.

Everything in the lists is a **suspicion**, not a proven error. Open a case and look before you filter or report anything. Nothing has a red or green colour, because no limit has been agreed.

## Evaluated sequences
The labels of the results folder that is open in the Sensor Player. Calculated when the page opens: a few seconds, no model, no GPU, nothing is written. Manual and automatic labels are never mixed; switch at the top right.

Click a line: what the rule means, how often it fires by distance and by our turn rate, and its largest cases (at most 20, two per sequence). Click a case: the player opens at that frame with the object selected.

For the rules about labels (*Tracks* and *Boxes*) the opened line also says how far the judging is, with the buttons **Judge 30 random cases** and **Largest first**: [how many of these suspicions are right](label_review.md)?

| Rule | Fires when |
|---|---|
| Frames are missing in between | the step is more than 1.5 times the usual one |
| All tracks jump in one frame | at least half of the objects (and at least 3) are beside their path: our position or the time of the frame is wrong. They are not counted as single jumps |
| Lidar sample / our position from another moment | our turn rate times the time offset moves something 25 m away by more than 0.5 m |
| Jumps beside its path | farther from the line between its neighbour frames than 10 m/s2 allows, about 1.1 m |
| Turns around | heading changes by more than 120 degrees in one step. There and back counts once, at the label that is turned against most labels of the track |
| Class changes | not the class most frames of the track have |
| Length changes | more than 0.5 m and 10 % from the usual one of the track |
| Track has a hole | no label in frames between its first and last. Can be right: objects can be hidden |
| Track ends, a new one goes on | another track of the class starts where this one would be, within two frames |
| Two boxes on one place | centres closer than 0.5 m |
| No lidar point in the box | within 50 m and not hidden |

### Missing: several models see it, no label
No rule on the labels alone can find an object that nobody labelled. Two models can: when at least two of them see an object in three or more labelled frames and no label explains it, that is a suspicion.

Press **Find them**. Opening the page never starts the search. It can take long, and other numbers of the workbench wait while it runs. You may leave the page: the search goes on, and the line shows the seconds when you come back. **Cancel** stops it. After a restart of the workbench it has to be started again; your answers stay.

| The line says | What to do |
|---|---|
| Needs the results of two models | two nights of the same config are one opinion. Run another config, or take over an earlier run ([Run Control](run_control.md)) |
| was matched before ignore areas were left out, to older scene facts, not with 2 m | **Match again**, no GPU needed |
| does not name its config | it cannot count: nobody can tell whether it is another model |
| a number, *5 of 12 sequences* | open the line: which models, where was searched, and the buttons [to judge the cases](label_review.md#is-a-label-missing) |
| none | no suspicion. It does not prove that the labels are complete: the models can miss the same object |
| nothing searched | no labelled frame has results of two of these models |
| failed | the message names the fix, then **Try again** |

Only places where all these models are judged are searched, at most 100 m. At most the five newest configs are asked. An object that goes on where a label starts or ends is often only hidden: these are counted and not listed.

The limits come from physics and are never tuned on the data. `not measurable here` means: nothing could be checked. It does not mean fine.

**While we turn:** the time of the labels against our own position, from parked vehicles. 20 sequences with turning are needed. "Placed once in the world with this same position" means the labels fit by construction, so this cannot be measured.

## Training data
Checks over the original files. *Try* and *Run* open the form in Run Control with the check filled in; nothing starts before you press Start there. The result stands on this page afterwards, also for a run started in a terminal. A full run counts more than a later try. The names of the worst recordings are in `worst.csv` in the report folder: only on this machine, never in the report.

| Check | Question |
|---|---|
| [Lidar, labels and our position in turns](../docs/dataset_checks/DC-6_lidar_in_turns.md) | do lidar points fit parked cars while we turn, and who is late |
| [Labels that contradict themselves](../docs/dataset_checks/DC-4_label_quality.md) | the same track and box rules on the training labels |
| [Lidar point time of moving objects](../docs/dataset_checks/DC-1_lidar_point_time.md) | do points and labels of moving objects belong to one moment |
| [Counts](../docs/dataset_checks/DC-5_basic_counts.md) | what the training loses |

## What would we lose?
The block **Data quality: what would we lose?** answers: do the faults of *Labels that contradict themselves* pile up in a few splits (a split is one piece of a drive), and what would a limit leave out at night, in rain, by road type? It needs a finished **Run** of that check over both kinds of labels and all recordings; a Try or a selection is not offered. Then Run Control > *Data quality: what would we lose?*: CPU only, a few minutes, nothing is measured again.

| You see | It means |
|---|---|
| piles up | the worst splits hold clearly more faults than by chance. Leaving out splits can help, but look at 30 cases first: one bad track can fire many times |
| spread evenly | no clear difference: leaving out splits is the wrong tool |
| too few to tell | measure more |
| a click on a fault | what each limit would leave out, by group. *Unknown* is a group too |
| Partial | some splits are missing or could not be read. Start the label check again with the same result folder, it continues |
| No list written | the policy asked for a list and a reason speaks against it; the page names it |

Validation is only reported and test is never read. The list and everything with split ids stay in the folder of the run (`decision/`, `records/`); the page and the log have none. How to use a list: [USE_IN_XFLOW.md](../modules/split_quality/docs/USE_IN_XFLOW.md).

## Write a policy
Without a policy nothing is left out. To get a list, save this as `my_policy.toml` on the machine of the workbench, change the numbers, and choose the file in the form. The numbers only show the form; no limit has been agreed.

```toml
schema = "split_quality.policy/1"
name = "my_policy"
mode = "select"            # "report" = only show what would happen
cannot_judge = "keep"      # splits without a clear result stay
min_measured = 0.98        # no list when fewer train splits were measured

[[rule]]
check = "label_quality"
count = "jump"             # the names are in the table below
max_share = 0.05           # leave out above this share of faults
min_checked = 200          # with fewer cases the rule says nothing
action = "leave_out"

[[protect]]                # no list when more than 10 % of the night splits would go
group = "time_of_day"      # or precipitation, road_type, label_kind
value = "night"
max_left_out = 0.10
min_known = 0.80           # the time of day must be known for this share
```

| `count` | Rule |
|---|---|
| `jump` | Jumps beside its path |
| `turn_around` | Turns around |
| `class_change` | Class changes |
| `size_change` | Length changes |
| `hole` | Track has a hole |
| `broken` | Track ends, a new one goes on |
| `double` | Two boxes on one place |
| `frame_fault` | All tracks jump in one frame |
| `frame_gap` | Frames are missing in between |

All settings: [README of the library](../modules/split_quality/README.md#policy).

## Who is late in a turn?
| Points against labels | Labels against our position | So it is |
|---|---|---|
| off | fine | the lidar time |
| off | off by the same, other sign | the labels |
| fine | off | labels drawn on the lidar points share its error, or our position is late |
| fine | fine | the model, if its boxes are off: Scorecard > *Error while we turn* |

## Cannot be seen here
Objects that nobody labelled and no model sees, boxes wrong in the same way in all frames, labels calculated between two hand-made ones, and the doubts at the end of the page.

Code: `frontend/js/tabs/ext/gt_quality.js`, `missing_labels_group.js`, `missing_labels_logic.js`, `data_quality_block.js`, `backend/gtdebug_backend/sensor_state_view/metrics_gt_quality.py` and `metrics_missing.py`, `modules/sensor_state/src/sensor_state/metrics/` (`label_rules.py`, `label_time.py`, `gt_quality.py`, `missing_labels.py`), `tools/dataset_checks/`. In a terminal: `python -m sensor_state gt-quality --store <folder>`.
