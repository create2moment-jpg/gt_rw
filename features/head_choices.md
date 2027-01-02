# Is the tracking worth it?

Answers for one checkpoint, without training: **does the model need its tracked queries, are there enough of them, and what happens without the own motion?**

## Use
1. Run Control, **Evaluate a checkpoint**: tick **Save head inputs**, choose the split **validation** and 30 recordings or more. Several MB per frame are written.
2. Run Control, **Is the tracking worth it?**: choose that run, Start. The table stands at the end of the log and in `artifacts/head_choices/`.
3. To see single objects, open a variant in **Compare** with the unchanged one (`…__as_trained_…`).

It can be stopped at any time; the next start goes on.

## The rows
| Row | What is changed |
|---|---|
| As trained | nothing; the base of all others |
| No tracked queries | every frame starts with an empty memory, as the first one of a recording does |
| Half, a quarter, an eighth tracked | only the best ones are carried to the next frame |
| Own motion off | tracked queries stay where they were, as if our car stood still |
| Own turning off, own travel off | the two parts of it |

**Found** is the share of labels with a box of the right class within 2 m. Each row gets the score limit at which it has as many false boxes as the first row; otherwise a shift of the scores would look like a gain or a loss. Boxes on labels that do not count are neither found nor false. *Turning* means 5 degrees per second or more.

## How to read it
| Reading | What it suggests |
|---|---|
| No tracked queries costs little | the memory adds little for finding objects. Look at speed and hidden objects in Compare before changing it |
| Half of them find as much | there are enough; more places will hardly help |
| Half of them clearly find less | a training with more places is worth a test |
| Own motion off costs little even while turning | the model corrects it from the sensors, or the tracked queries matter little: compare with the row without them |

**Limits.** The model was trained with tracking and own motion. The table shows how much it **relies** on them, not how good a model trained without them would be; only a training answers that. Below 20 recordings with labels there is no conclusion. The ranges leave out that the score limit itself is an estimate, so they are a little too narrow. Never choose a setting with test recordings.
