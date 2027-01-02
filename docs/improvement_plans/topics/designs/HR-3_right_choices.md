# HR-3: Are our choices for the detection head right?

Status: **part A built, tested without a real checkpoint; parts B and C are plans.** Origin: the owner, 2027-01-02: should the start points be learned or fixed, are the tracked queries useful and are there enough, what happens without the own motion.

Three kinds of evidence, cheapest first. A later one is only worth its time when the one before leaves the question open.

| Evidence | Costs | Says | Does not say |
|---|---|---|---|
| **Look** at a finished checkpoint | minutes | how it is used today | whether another choice is better |
| **Switch off** in a finished checkpoint | an hour | how much the model relies on it | how good a model trained without it would be |
| **Train a pair**, with and without | a night per pair | the first effect of the choice | the final gain |

## A. Tracked queries and own motion: switch off
Built: Run Control **Is the tracking worth it?** ([guide](../../../../features/head_choices.md)). One evaluated run again with eight settings, one table at the same number of false boxes.

| Question | Row | Decision |
|---|---|---|
| Are they useful? | No tracked queries | a small loss: look at speed and hidden objects before touching the memory |
| Are there enough? | half, a quarter, an eighth | no loss at half: enough. A clear loss at half: pair with more places (part C) |
| Own motion off? | off, turning off, travel off | shows which part matters, and in which driving situation |

While built: the old switch "no memory" emptied the queries but left them where the objects had been, so it still helped the model. Now every frame starts with an empty memory. The review of the table changed three more things: switched-off queries take no place among the boxes, boxes on labels that do not count are not false, and a result that could be chance is called that.

**Do they make the training easier?** The training recorder ([HR-2](HR-2_training_recorder.md)) already shows who wins the labels, objects seen before and new ones apart, the distance from the start to the label for each kind, and how many places hold a running track. Easier = tracked queries start nearer and new objects are still found by the others. Not easier = they win new objects only through their advantage in the matching.

## B. Start points: look first
Today they are learned and begin at random places, evenly over the whole area. Look at a checkpoint (step 1 of [HR-1](HR-1_head_report.md), no GPU):

| Reading | Then |
|---|---|
| Points moved to where the labels are, few unused | learning works; leave it |
| Points hardly moved, but labels far from any point are missed more often | test a better start (part C) |
| Points moved, many unused or outside the area | test fewer points, or a start at frequent places |

**Expectation, not measured:** learned against fixed matters little in the middle of the area, because the layers move each query towards an object. It can matter far away and at the edges, where points are thin.

## C. Start points: train pairs, only if B says so
| Variant | Start | Moves |
|---|---|---|
| S0 | random, as today | yes |
| S1 | even grid | no |
| S2 | even grid | yes |
| S3 | frequent places of the **training** labels | yes |

- From new weights, one night each, two seeds of S0 first: a variant counts only when it differs from S0 by more than the two seeds differ from each other.
- From a finished checkpoint this test is unfair: the head has learned its own points.
- Judged on validation recordings: found labels in first frames (no memory can help there), beyond 50 m, and the distance from the start to the label.
- The change is one setting of the recorder; the model project stays as it is. Not built.

## Order
1. Part A on one real checkpoint. 2. Step 1 of HR-1, which answers B. 3. C only with a reason from A or B.
