# Framework design: strong enough for questions we do not know yet

**Status:** concept (2026-12-21), no code. This is the main design document. [CONCEPT.md](CONCEPT.md) says why, [ERROR_BUDGET.md](../ERROR_BUDGET.md) and
[OPTIMIZER.md](OPTIMIZER.md) are two *users* of the framework.

## 1. The promise, and its limit
> **Any question about what was recorded, labelled and predicted can be asked without changing the core.**

Outside the promise: objects nobody labelled and no model predicted, how the car would have reacted (needs simulation), and proof of a cause without a new model run.

## 2. One question, six slots
Every question so far fits the same form. This is the heart of the framework: we build six slots, not a thousand metrics.

```mermaid
flowchart LR
    W["1 Who<br/>which objects"] --> C["2 Change<br/>what if"] --> R["3 Rule<br/>what is correct"] --> M["4 Measure<br/>which number"] --> B["5 Split<br/>by what"] --> A["6 Against<br/>compared with"]
    A --> O["Answer<br/>value, range, count,<br/>unknown share, scenes"]
```

| Slot | Examples |
|---|---|
| **Who** | cars in the next lane; tracks after hiding; cut-in events; false objects |
| **Change** | nothing; drop boxes under 0.4; perfect yaw; a run without radar |
| **Rule** | 2 m, same class, score 0.3; relaxed to 4 m; overlap of boxes |
| **Measure** | recall, false objects per hour, speed error, time until found |
| **Split** | range, night, radar points, ego turning |
| **Against** | another run, a similar group, last release, a fixed limit |

Relaxing is slot 3, removing is slot 1, a hypothesis check is slot 6, a release gate is slot 6 with a limit, and the improvement finder tries many values of slot 1.

## 3. Stress test: 24 very different questions
Checked by reading today's tables and code in gt_rw; only 1, 2, 3 and 5 were actually run (synthetic data).
**Yes** = possible today · **Column** = needs one more fact · **Part** = the framework itself lacks something.

| # | Question | Today | Missing |
|---|---|---|---|
| 1 | Misses that a larger distance would fix | Yes | |
| 2 | Hidden against open objects at the same range | Yes | |
| 3 | Model A against B on the same objects | Yes | |
| 4 | False objects by category and place | Yes | |
| 5 | Oncoming cars, next lane, 40 m | Column | lane and direction |
| 6 | At night in rain, at junctions | Column | recording facts from Loomy |
| 7 | Objects that turn | Column | turn rate per object |
| 8 | Error by age of the radar data | Column | time offset per sensor |
| 9 | Far range of a longer-range model | Column | labels beyond the current range |
| 10 | Objects with brake lights on | Column | is in the labels, not read |
| 11 | Quality of cut-ins | **Part** | events |
| 12 | Pedestrian next to a parked car | **Part** | relations between two objects |
| 13 | Average precision, precision-recall curve | **Part** | rule over all scores |
| 14 | Score if all yaw errors were fixed | **Part** | changed predictions as a run |
| 15 | Score with a threshold per class | **Part** | same |
| 16 | Which misses come back without radar? | **Part** | link from a run to its parent run |
| 17 | Is turning worse, everything else equal? | **Part** | like-for-like comparison |
| 18 | Can I trust this difference? | **Part** | statistics by recording |
| 19 | Trend over the last ten models | **Part** | run family and time line |
| 20 | How many such cases are in the training data? | **Part** | facts without a model run, at large scale |
| 21 | What share of objects has no radar information at all? | **Part** | "unknown" as its own answer |
| 22 | Same question for lanes or occupancy | **Part** | shapes other than boxes |
| 23 | Do two models disagree where there is no label? | **Part** | matching prediction to prediction |
| 24 | Why did the model miss it? | **Part** | link to a new run on selected scenes |

**Result: 4 yes, 6 need a column, 14 need a part.** Columns are easy. The parts are the framework, and many questions share the same one.

## 4. The parts that make it strong

| Part | What it is | Questions |
|---|---|---|
| **P1 Honest unknown** | "No data" is never counted as "no". Every answer shows its share of unknown | 21, all |
| **P2 Stable keys** | recording + time + track, the same in every dataset and run. Today `obj_key` is a running number | all, 19, 20 |
| **P3 Add-on facts** ([STATE_METADATA.md](STATE_METADATA.md)) | a new fact is an extra table with version and source, nothing else is rebuilt | 5-10 |
| **P4 Rule sets** | many rules in one pass, including all scores for curves; other shapes bring their own distance | 13, 22, 23 |
| **P5 Derived runs** | a run knows its parent and what was changed: edited predictions, no radar, new training | 14-16, 19, 24 |
| **P6 Things over time and in pairs** | events and relations as further tables; first reuse the scenarios of the behaviour team ([METADATA_CATALOGUE.md](METADATA_CATALOGUE.md), section 6) | 11, 12 |
| **P7 Fair comparison** | like for like, and uncertainty by recording, built in and not optional | 17, 18 |
| **P8 Questions as files** | the six slots, versioned; run live, saved, or as a gate | all |
| **P9 Scale** | counting inside the database, not in Python; facts without a model | 20 |

## 5. Structure

```mermaid
flowchart TB
    subgraph USERS["Users of the framework"]
        direction LR
        A1["Live questions"] ~~~ A2["Error budget"] ~~~ A3["Improvement<br/>finder"] ~~~ A4["Release<br/>gates"]
    end
    subgraph Q["Question layer"]
        direction LR
        Q1["Six slots"] ~~~ Q2["Fair<br/>comparison"] ~~~ Q3["Answer with<br/>scenes"]
    end
    subgraph D["Data layer"]
        direction LR
        D1["Facts and<br/>add-ons"] ~~~ D2["Runs and<br/>their parents"] ~~~ D3["Matches<br/>per rule"]
    end
    subgraph PL["Plug-ins"]
        direction LR
        P1["Dataset"] ~~~ P2["Fact"] ~~~ P3["Run"] ~~~ P4["Rule"] ~~~ P5["Measure"]
    end
    USERS --> Q --> D
    PL --> D
```

Users never touch the data layer directly, and plug-ins never touch each other. A new user or a new plug-in therefore cannot break the others.

**A plug-in declares:** name, version, what it reads, what it adds, unit, source and trust level (A-D, CONCEPT section 8), and when its value is unknown.

## 6. Rules that may never break
Each one comes from a problem we found in our own code or trials.

| Rule | What went wrong or could |
|---|---|
| Unknown is not "no" | an empty radar column counted every object as "has radar points" |
| Store everything, filter in the question | labels beyond the model range were dropped, 52 of 237 in the sample |
| Record every limit of a run | 1v5r saves 100 boxes, its metric uses 256 |
| Show the price of a relaxed rule | more objects found, but false objects rose from 181 to 7,339 |
| Count recordings, not only objects | 100 boxes of one parked car are one example |
| Results can be repeated | same data, rule and question versions give the same number |
| Match the official score first | otherwise nobody trusts the rest |

## 7. How we know it is strong
| Test | Passed if |
|---|---|
| **Hidden truth** | weaknesses planted in synthetic data are found, none are found in shuffled data |
| **Official score** | reproduced from our tables for the same run |
| **Second model** | the GT model runs through without a core change |
| **Second dataset** | another Loomy set, only a dataset plug-in |
| **Second task** | lanes or occupancy, only new plug-ins |
| **Stranger test** | someone from another team adds a fact and a question in one day, without us |
| **24 questions** | the table in section 3 is all "Yes", and 10 new questions from other teams need no core change |

The last row is the real measure: **the number of core changes per new question must go to zero.**

## 8. Order
| Stage | Parts | Why |
|---|---|---|
| **1 Foundation** | P1 unknown, P2 keys, P3 add-on facts | everything is stored with them; changing them later is expensive |
| **2 Questions** | P8 six slots, P4 rule sets, P7 fair comparison | makes answers general and trustworthy |
| **3 What if** | P5 derived runs | turns questions into experiments |
| **4 Reach** | P6 events and pairs, P9 scale | driving functions and training data |

1v5r is the first run through every stage, the GT model the second. The second one is the test that it is generic.

**Risk of this order:** a strong framework that nobody has used yet. So each stage ends with one real question on real 1v5r data, not with a finished feature list.

## 9. Decisions to take before any code
1. **Key:** is recording + time + track always available, also for manual labels and other datasets?
2. **Question file:** six slots in a simple text file with SQL inside (proposal), or full Python?
3. **Changed runs:** store only the difference to the parent, or a full copy? (Proposal: a full copy at first, simpler and safer.)
4. **First version covers boxes only**, but no table name or key may assume boxes. Agreed?
