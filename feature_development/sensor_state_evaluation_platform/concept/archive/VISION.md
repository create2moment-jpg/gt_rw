# Vision: ask any question about any model

**Status:** idea, for discussion (2026-12-21). Concept with diagrams: [CONCEPT.md](CONCEPT.md). Plan: [PLAN_W47.md](../PLAN_W47.md).

## The idea
Every labelled object in our drives becomes a row that describes its situation. Every model adds what it saw for that object. Any question about
performance is then a query that takes seconds, not a new evaluation or a new script.

> "How good are we on oncoming cars in the next lane, at night, in curves? Is the new model better? Show me the ten worst scenes."

## What changes
| Today | With this |
|---|---|
| An evaluation answers the questions chosen beforehand | Ask anything afterwards |
| A new question means new code and a new run | A new question is a query |
| Each team has its own scripts and definitions | One shared definition of "next lane", "occluded", "found" |
| A score says *that* a model got worse | The rows say *where*, and link to the scene |
| Results are forgotten after the release | Every object keeps its history over all models |

## Why it can matter to several teams
| Team | Question it can answer itself |
|---|---|
| Perception | Did my change help where I expected, and what did it break? |
| Ground truth | Which labels do all models disagree with? Probably label errors |
| Data selection | We are weak in situation X. How many training examples of X do we have? |
| Sensors | What does the radar add, and where? |
| Driving function | How good is perception in the situations my function depends on? |
| Safety and release | Does the candidate pass the agreed questions, with evidence? |

## The biggest step: the same facts for the training data
If training data is described in the same way as test data, the loop closes:

```text
question -> weak spot -> how much training data do we have for it? -> find more of it -> train -> same question again
```

Evaluation then steers which data we collect and label. This is the largest possible gain and needs no second system, only the same facts on more data.

## Three principles
1. **Describe once, use everywhere.** Facts belong to the dataset, not to a model or an evaluation.
2. **Questions are shared assets.** Anyone can ask, good questions are saved, the best become release gates.
3. **Always end at the scene.** Every number leads to the frames behind it.

## What decides whether it succeeds
| Needed | Otherwise |
|---|---|
| **Trust:** it reproduces the official score from the same run | Nobody uses the numbers |
| **Speed:** answers in seconds | People go back to scripts |
| **Shared definitions with an owner** | Every team gets a different "next lane" |
| **Real use from the first month** | We build a platform nobody asked for |

## How to prove it
1. **One convincing demo:** 350 sequences, two 1v5r models, five real questions, answers in seconds, one click to the scene.
2. **One decision:** find a weak spot nobody knew about, or stop a change that looked good on the overall score.
3. **A second team** asks its own question without our help. This is the real test that it is a framework.
4. Then: training data, Databricks for everyone, release gates.

Stop or rethink if step 2 brings no decision that the current evaluation could not have given.
