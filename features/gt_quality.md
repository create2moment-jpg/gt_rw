# GT quality

Is the ground truth itself right? Sidebar > Data > **GT quality**.

Everything in the lists is a **suspicion**, not a proven error. Open a case and look before you filter or report anything. Nothing has a red or green colour, because no limit has been agreed.

## Evaluated sequences
The labels of the results folder that is open in the Sensor Player. Calculated when the page opens: a few seconds, no model, no GPU, nothing is written. Manual and automatic labels are never mixed; switch at the top right.

Click a line: what the rule means, how often it fires by distance and by our turn rate, and its largest cases (at most 20, two per sequence). Click a case: the player opens at that frame.

| Rule | Fires when |
|---|---|
| Frames are missing in between | the step is more than 1.5 times the usual one |
| All tracks jump in one frame | at least half of the objects (and at least 3) are beside their path: our position or the time of the frame is wrong. They are not counted as single jumps |
| Lidar sample / our position from another moment | our turn rate times the time offset moves something 25 m away by more than 0.5 m |
| Jumps beside its path | farther from the line between its neighbour frames than 10 m/s2 allows, about 1.1 m |
| Turns around | heading changes by more than 120 degrees in one step |
| Class changes | not the class most frames of the track have |
| Length changes | more than 0.5 m and 10 % from the usual one of the track |
| Track has a hole | no label in frames between its first and last. Can be right: objects can be hidden |
| Track ends, a new one goes on | another track of the class starts where this one would be, within two frames |
| Two boxes on one place | centres closer than 0.5 m |
| No lidar point in the box | within 50 m and not hidden |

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

## Who is late in a turn?
| Points against labels | Labels against our position | So it is |
|---|---|---|
| off | fine | the lidar time |
| off | off by the same, other sign | the labels |
| fine | off | labels drawn on the lidar points share its error, or our position is late |
| fine | fine | the model, if its boxes are off: Scorecard > *Error while we turn* |

## Cannot be seen here
Objects nobody labelled, boxes wrong in the same way in all frames, labels calculated between two hand-made ones, and the doubts at the end of the page.

Code: `frontend/js/tabs/ext/gt_quality.js`, `backend/gtdebug_backend/sensor_state_view/metrics_gt_quality.py`, `modules/sensor_state/src/sensor_state/metrics/` (`label_rules.py`, `label_time.py`, `gt_quality.py`), `tools/dataset_checks/`. In a terminal: `python -m sensor_state gt-quality --store <folder>`.
