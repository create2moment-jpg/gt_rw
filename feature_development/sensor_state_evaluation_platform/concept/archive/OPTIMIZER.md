# Concept: improvement finder

**Status:** concept (2026-12-21), text only. Part of [CONCEPT.md](CONCEPT.md). Owner idea: the user sets a target, the system finds the few critical
weak spots, and we work on those.

## 1. Verdict
| Part | Verdict |
|---|---|
| Find the few weak spots that cost the most, automatically | **Game changer**, if every finding is confirmed on other recordings |
| Tune thresholds and post-processing towards the target | **Solid**, quick gains, no training |
| Choose the best next experiment under a GPU budget | **Promising later**, needs a history of our own experiments |
| A system that improves the model by itself | **Fancy idea** today: a filter says where, not why |
| Ranking 1000 filters by score and trusting the list | **Deal breaker**: it finds problems that do not exist |

## 2. Why the simple version fails (simulated)
1000 filters with no real weakness, 100 objects each, true miss rate 10 % everywhere: the worst filter shows **21 %** by pure luck, and about 10 filters show 18 % or
more. We would spend weeks on nothing.

Second simulation: 350 recordings, 21,000 objects, 12 factors, 3 hidden weak spots, all filters with 1-3 factors, repeated 5 times.

| Method | Result per run |
|---|---|
| Filters tested | ~15,000 |
| Look significant | ~1,000, of which only 22-36 % relate to a real weak spot |
| Worst 20 by score | almost all real, but many versions of the same weak spot |
| **Find one, remove its objects, search again, confirm on the other half** | **2-3 filters, all correct: 14 of the 15 hidden weak spots, no false one** |

Limits: synthetic data, strong weak spots (5 to 35 points more misses), every relevant factor was in the table, settings chosen by hand. Real data will be harder. It shows
that the method matters more than the number of filters.

## 3. The design

```mermaid
flowchart TB
    T["1 Target<br/>set by the user"] --> S["2 Search<br/>half of the recordings"]
    S --> C["3 Confirm<br/>other half"]
    C --> G["4 Fixable?<br/>and how much to gain"]
    G --> W["5 Cause<br/>one test per weak spot"]
    W --> P["6 Plan<br/>best set for the budget"]
    P --> X["7 Do it<br/>and measure"]
    X --> H["8 Remember<br/>expected against real gain"]
    H --> P
```

1. **Target.** One number to raise, plus limits that must hold. "Raise recall of cars in the ego lane; false objects per hour must not rise."
2. **Search.** Short filters only (up to 3 factors), so that a person understands them. Start with ~50 meaningful factors, not thousands.
   At least 100 objects **from at least 20 recordings**: 100 boxes of one parked car are one example, not 100.
3. **Confirm.** Only filters that hold on the other half survive. Overlapping filters are merged into one weak spot.
4. **Fixable?** Without this step the answer is always "far, small and hidden objects are hard". Compare with what is possible:
   - another model, sensor setup or the GT model finds the object: probably fixable
   - a person sees it in the sensor data: probably fixable
   - nobody sees it: a limit, or a wrong label

   Possible gain = the target score if this weak spot were as good as comparable objects.
5. **Cause.** The filter says where. The cause test (D4) says why, and the cause selects the action:

   | Cause | Action |
   |---|---|
   | Wrong labels | fix labels |
   | Too few training examples | more data, or show it more often |
   | Seen, but low score | threshold, calibration, loss weight |
   | No query near the object | query placement or number |
   | Wrong yaw, speed or size | loss, motion input, decoder |
   | Not visible to any sensor | sensor setup, longer history |

6. **Plan.** Choose the set of actions with the best expected gain for the budget: `possible gain x chance of success / cost`, counting shared objects only once.
   People estimate the chance at first.
7. **Do it.** One change at a time against the baseline, judged on the target and the limits. Final judgement on the locked set only.
8. **Remember.** Store expected and real gain. After enough experiments (a guess: 20 or more) the estimates come from our own history instead of opinion.

## 4. Two kinds of factors
| Kind | Examples | Tells us |
|---|---|---|
| Situation (cannot be changed) | range, night, occlusion, crossing | where to look |
| Lever (can be changed) | training examples, loss weight, number of queries, sweeps, threshold | what to do |

The search finds situations. Improvement comes from levers. Connecting the two is the real work, and the part no standard tool gives us.

## 5. Build order
| Step | Content | Continue only if |
|---|---|---|
| A | Tune thresholds and post-processing on saved predictions | gain also holds on the other half |
| B | Search + confirm on one 1v5r model | it finds a planted weakness, and at least one real weak spot that experts did not name before |
| C | Fixable check + cause test for the top 3 | at least one has a clear cause |
| D | Fix one, measure | target improves on the locked set |
| E | Planner over many actions | about 20 experiments with expected and real gain stored |

**The honest test is step D.** If two well-chosen fixes in a row bring nothing, the finder is a nice report and we stop there.

## 6. How it fits
The finder is a user of the situation library: it proposes new situations, people accept or reject them, accepted ones become shared definitions. Automatic slice search
is a known research field (for example SliceFinder, SliceLine, Domino), so the search itself is not new. New for us: driving factors, the fixable check, and the link to
actions and their measured results.
