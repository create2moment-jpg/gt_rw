# Overview: what is happening

The only page that says what is being done, what waits and what comes next. Details stand in the linked pages. Updated 2027-01-02.

## Now
| Topic | State | Then |
|---|---|---|
| **[Head report](improvement_plans/topics/designs/HR-1_head_report.md):** reference points, denoising, loss weights, tracked and new queries, attention, over the checkpoints | plan reviewed and pushed (v5.495) | build steps 1 and 2, then one run on a real checkpoint |
| **[Training recorder](improvement_plans/topics/designs/HR-2_training_recorder.md):** what the head does during a short training, tab *Head in training* | built, tested on a CPU with made-up data | you: smoke test on the A6000 |
| **[Are our choices for the head right?](improvement_plans/topics/designs/HR-3_right_choices.md):** tracked queries, own motion, start points | the series for tracking and own motion is built, tested without a real checkpoint | you: run it on one checkpoint; start points after step 1 of the Head report |
| **[Training section](improvement_plans/topics/designs/HR-4_training_section.md):** can I trust the run, what did it see, from whom does it learn, which recording caused a jump | step 1 built, tested on a CPU with made-up data | you: smoke test on the A6000, then a short fine-tune |
| **[Training, the blind spots](improvement_plans/topics/designs/HR-5_training_blind_spots.md):** check on unseen recordings per checkpoint, hits by class and distance, time and own motion, sensor signal, fair pair | built, tested on a CPU with made-up data | you: after the first short fine-tune, *Check checkpoints on unseen recordings* (rehearsal first) |

## Waiting for you
Most useful first. None of it blocks the work above.

| What | Why | Where |
|---|---|---|
| Run *Is the tracking worth it?* on one checkpoint | shows whether tracked queries help, whether there are enough, and what our own motion brings | Run Control; first *Evaluate a checkpoint* with *Save head inputs*, validation |
| Count the connected buses | tells whether that topic is worth more work | Weak spots & queries, Query: `source_class LIKE '%Bus%Bus%'` |
| Judge 30 cases of one rule | no rule may be used before we know how often it is right | GT quality, open a rule |
| Full run of "Labels that contradict themselves" | needed for "what would we lose?" | GT quality, Training data |
| Score limit that feeds the tracker; does it take the heading? | our 0.3 is a placeholder | answer in chat |
| Lightweight model without the yaw change? | without the pair we cannot tell what yaw brings | answer in chat |
| Are the checkpoints of every epoch of a large training still stored? | shows the whole development without training again | Model Forensic |

## Next
| # | Topic | State |
|---|---|---|
| 1 | **Heading in turns:** is the label, the moment or the memory wrong? | idea written, plan open |
| 2 | **Connected vehicles:** one box or two | steps written, starts after the count |

## Later
- Fine-tune on the manual labels: how many passes before it overfits
- Fast experiments on one GPU: short runs that rank ideas like the large training; after the Head report
- [Compare two dataset versions](improvement_plans/topics/designs/DQ-4_compare_dataset_versions.md), steps 2 to 6
- A fixed list of scenarios as a check before a new model is taken over
- One click "only one model found it"; open a found sequence at its fullest frame
- Choose the branch of the model project for a night
- Scores by label quality; content map of the training data

## Built, to be seen on real data
| Topic | Since |
|---|---|
| [Scenarios tab](improvement_plans/topics/designs/SC-1_scenarios.md): oncoming cars, turning, slow targets ([guide](../features/scenarios.md)) | 2027-01-02 |
| [Three or four models in one table](improvement_plans/topics/designs/UI-2_analyse_many_models.md) | 2027-01-02 |
| Night runs note the branch and commit of the model project | 2027-01-02 |
| [Probably missing labels](improvement_plans/topics/designs/DQ-3_missing_labels.md) | 2027-01-02 |
| [Review queue for labels](improvement_plans/topics/designs/DQ-2_review_queue.md) | 2027-01-01 |
| [Quality check for splits](improvement_plans/topics/designs/DQ-1_split_quality_module.md) | 2027-01-01 |

## Where is what
| I look for | Page |
|---|---|
| a doubt about data, model or evaluation | [Concerns](improvement_plans/CONCERNS.md) |
| how to make the GT model better, in order | [GT route](improvement_plans/GT_ROUTE.md) |
| a plan for a model or a topic | [Improvement plans](improvement_plans/README.md) |
| a check over the full dataset | [Dataset checks](dataset_checks/README.md) |
| what a tab can do | [Features](../features/README.md) |
| older work items with their conditions | [Backlog archive](../roadmap/BACKLOG.md), [requests until 2026-12-29](../roadmap/REQUESTS.md) |

**Rules of this page:** one line per topic, at most ten in a table. A topic moves between the tables, it is never in two. A new idea goes to *Later* or is dropped with a reason in its brainstorm.
