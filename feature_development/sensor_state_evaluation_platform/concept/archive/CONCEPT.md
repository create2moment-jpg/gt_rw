# Concept: the situation library

**Status:** concept, for brainstorming (2026-12-21). No code. Short version for other teams: [VISION.md](VISION.md). Work items: [PLAN_W47.md](../PLAN_W47.md).

## 1. The core idea
We started with "evaluate better". The bigger idea: **the shared asset is not the metric, it is the situation.**

"Oncoming car, next lane, within 40 m, at night" is defined once. After that, the same definition does many jobs:

```mermaid
flowchart LR
    S["One situation<br/>defined once"]
    S --> A["Evaluate<br/>how good are we?"]
    S --> B["Compare<br/>is the new model better?"]
    S --> C["Find data<br/>how many examples do we have?"]
    S --> D["Train<br/>show it more often"]
    S --> E["Check labels<br/>are they right here?"]
    S --> F["Study sensors<br/>what does radar add?"]
    S --> G["Release<br/>is it good enough?"]
```

Today each of these is a separate script, in a separate team, with a slightly different definition. That is why findings do not travel.

## 2. The big picture

```mermaid
flowchart TB
    L["Loomy dataset<br/>labels, sensors, road, weather"] --> F["Facts<br/>what was there"]
    M["Model runs<br/>predictions"] --> O["Opinions<br/>what each model saw"]
    F --> SL["Situations and questions<br/>shared definitions"]
    O --> SL
    SL --> U1["Explore live"]
    SL --> U2["Weak spots<br/>and causes"]
    SL --> U3["Data and label<br/>selection"]
    SL --> U4["Release<br/>scorecard"]
    U1 --> MEM["Findings<br/>what we learned, feeds the next questions"]
    U2 --> MEM
    U3 --> MEM
    U4 --> MEM
```

- **Facts** are true whatever the model. Computed once per dataset version.
- **Opinions** are cheap to add. Every model is one more opinion on the same objects.
- **Situations** are the language all teams share.
- **Findings** are the memory: which change helped in which situation. Without it we test the same idea twice.

## 3. What a row can be
Objects alone are not enough. A cut-in is not a box, it is something that happens over time. A false object has no label at all.

```mermaid
erDiagram
    RECORDING ||--o{ FRAME : contains
    RECORDING ||--o{ TRACK : contains
    FRAME ||--o{ OBJECT : shows
    TRACK ||--o{ OBJECT : "is seen as"
    TRACK ||--o{ EVENT : "takes part in"
    RUN ||--o{ PREDICTION : makes
    OBJECT |o--o| MATCH : "found or missed"
    PREDICTION |o--o| MATCH : "right or false"
```

| Unit | Example question | State |
|---|---|---|
| Recording, frame | Night, junction, ego turning | tables exist |
| Object | Car in the next lane at 35 m | table exists, lane and direction missing |
| Track | How long until first found? Id changes? | table exists |
| **Event** | Cut-in, overtaking, lead car brakes, pedestrian steps out | **new, and the most valuable for driving functions** |
| Prediction without object | False objects in the ego lane per hour | table exists |

## 4. Four loops that share one core

```mermaid
flowchart LR
    Q["Situation library"]
    subgraph L1["Model loop: days"]
        A1["Idea"] --> A2["Train"] --> A3["Same question again"]
    end
    subgraph L2["Data loop: weeks"]
        B1["Weak spot"] --> B2["Count training examples"] --> B3["Select more"]
    end
    subgraph L3["Label loop: weeks"]
        C1["All models disagree with a label"] --> C2["Person checks"] --> C3["Fix label"]
    end
    subgraph L4["Release loop: months"]
        D1["Fixed questions"] --> D2["Scorecard"] --> D3["Decision"]
    end
    Q --> A1
    Q --> B1
    Q --> C1
    Q --> D1
```

The loops feed each other: a failed release question becomes a weak spot, this becomes a data request, better data gives a better model.
**The value is in the connection.** Each loop alone is a tool; together they are a way of working.

## 5. Which weak spot matters? Not the one with the lowest score

```mermaid
flowchart LR
    E["How often does it<br/>happen on the road?"] --> P["Priority"]
    R["How often do<br/>we fail?"] --> P
    C["What happens<br/>if we fail?"] --> P
    P --> D["What we fix next"]
```

- **We fail:** this platform measures it.
- **It happens:** the test set is hand-picked, so it does not show real frequency. Use a representative drive sample or map statistics.
- **Consequence:** a missed parked car at 80 m to the side is harmless; a missed stopped car in the ego lane is not. The AEB simulation in gt_rw
  (`features/aeb_simulator.md`) is a first way to ask "would the car have braked wrongly or too late?".

This turns a perception score into something the driving function and safety teams understand.

## 6. From idea to answer: an example
Hypothesis: "More radar features improve the speed of oncoming cars."

```mermaid
sequenceDiagram
    participant E as Engineer
    participant S as Situation library
    participant R as Model runs
    E->>S: Oncoming cars, speed error, old against new model
    S->>R: Same objects in both runs
    R-->>E: Better, mostly beyond 40 m
    E->>S: Same, but objects without radar points
    S-->>E: No change, so radar is the likely reason
    E->>S: What got worse?
    S-->>E: Slow pedestrians, 12 scenes to look at
    E->>S: Save finding and both questions
```

Three questions, minutes instead of a week, and the next person finds the result. (Illustration, not a measured result.)

## 7. Building blocks and who owns them

```mermaid
flowchart TB
    subgraph PLUG["Plug-ins"]
        direction LR
        P1["Datasets"] ~~~ P2["Features<br/>lane, events"] ~~~ P3["Model runs"] ~~~ P4["Metrics,<br/>questions"]
    end
    subgraph KERNEL["Small core"]
        direction LR
        K1["Keys and<br/>versions"] ~~~ K2["Tables"] ~~~ K3["Matching"] ~~~ K4["Statistics"]
    end
    subgraph ENG["Engine, reused"]
        direction LR
        E1["DuckDB, local"] ~~~ E2["Databricks, team"]
    end
    PLUG --> KERNEL --> ENG
```

Plug-ins grow with every team; the core should rarely change.

| Part | Home |
|---|---|
| Which run, which checkpoint, download | Model Forensic |
| Core, plug-ins, exploring, cause analysis, scene viewer | gt_rw |
| Facts that proved useful for everyone | Loomy dataset creation |
| Shared tables and dashboards | Databricks |

## 8. How far can we trust a fact?
Every column carries its source. An answer is only as good as its weakest column.

| Level | Source | Use for |
|---|---|---|
| A | Manual label, measured signal | release decisions |
| B | Computed from A (distance, lane from the driven path) | release decisions after a check by eye |
| C | Auto label, map data | finding patterns |
| D | A model's or AI's guess ("looks like rain") | ideas and search only |

## 9. Traps to design against
| Trap | Answer |
|---|---|
| **Training for the test.** We mine data for weak spots found on the test set, and the score rises without real progress | Three separate sets: *explore*, *confirm*, and a *locked* release set nobody browses |
| **Going in circles.** Auto labels come from our own GT model, so both share the same mistakes | Conclusions on manual labels only |
| **Missing labels are invisible.** Facts describe only what was labelled | Several models agree on an object without a label: send it to a person |
| **Chance findings.** Ask 100 questions and some will look exciting | Confirm on other sequences; show the number of objects and recordings |
| **Every team has its own definition** | Each shared situation has an owner, a version and example scenes |
| **A gate becomes the goal** | Few gates, reviewed each release, always next to the open weak-spot list |
| **A platform without users** | Next stage only after the current one led to a real decision |

## 10. Stages

```mermaid
flowchart LR
    S1["1 Explain<br/>one model"] --> S2["2 Compare<br/>models"] --> S3["3 Decide<br/>releases"] --> S4["4 Steer<br/>data and labels"] --> S5["5 Predict<br/>what to try next"]
```

| Stage | Proof that it works | Size (estimate) |
|---|---|---|
| 1 Explain | A weak spot nobody knew, with its cause | 350 sequences, ~21k frames, ~250k object rows: a laptop is enough |
| 2 Compare | A change stopped or kept because of it | the same rows, more opinions |
| 3 Decide | One release judged with the scorecard | locked release set |
| 4 Steer | Targeted data fixes a weak spot with fewer new sequences than random data | auto-labelled set, ~6M frames, ~70M object rows: label facts only |
| 5 Predict | Findings suggest the next experiment | history of findings |

Row numbers assume ~12 labelled boxes per frame, taken from only 20 sample frames.

## 11. Ideas to discuss
**Strong, and close to what we have**
1. **Object history:** for each object, which models found it. "Never found" = hard case or wrong label. "Lost since version X" = regression.
2. **Situation card:** definition, example scenes, how often it occurs, current quality, trend over releases, owner. One page per situation.
3. **Show me similar:** start from one bad scene, get scenes with similar facts, turn them into a situation.
4. **Coverage map:** which combinations (night x rain x junction) we have never tested. "No data" is an answer too.

**Bigger bets**
5. **Ask in plain words:** a local AI turns the question into a query and always shows the query. Needs the shared definitions first.
6. **Data requests:** a weak spot automatically becomes an order: "200 more sequences of cut-ins in rain".
7. **Training weights by situation:** the same definition decides what the model sees more often.
8. **Function view:** group questions by driving function, with the consequence of an error.
9. **Other tasks:** lanes and occupancy as further tables, then questions across tasks ("cars missed where the lane was also wrong").

10. **Improvement finder:** set a target, get the few weak spots worth fixing, confirmed and with a likely cause. See [OPTIMIZER.md](OPTIMIZER.md).

**Leave out for now:** a new user interface, unconfirmed ranking of thousands of filters, live fleet data.

## 12. Smallest version that shows the full idea
One situation, all the way through: **stopped or slow car in the ego lane** (matters for braking, easy to define, easy to understand).

1. Define it. 2. Evaluate two 1v5r models. 3. Find the worst scenes and the cause. 4. Count it in the training data. 5. Write the finding.
6. Turn it into a release question.

This touches every box in section 2 with little data. If it convinces, adding situation number two is only a definition.

## 13. Questions to brainstorm next
1. Which situation should be the first one, end to end?
2. Who owns shared definitions such as "next lane"?
3. Which events matter most for the planned Level 2+ functions?
4. Can we get a representative drive sample for "how often does it happen"?
5. Who is the second team?
