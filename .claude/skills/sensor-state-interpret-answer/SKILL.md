---
name: sensor-state-interpret-answer
description: Read and explain a sensor_state answer or comparison honestly - intervals, enough data, unknown share, paired tests, many comparisons, correlation versus cause - and propose the next question or cause test. Use whenever answers are reported to people or used for decisions.
---
# Interpret an answer

## Read it in this order
1. **Enough data?** `enough_data`, objects and **recordings** (intervals are drawn by recording; 500 objects from 3 recordings are 3 data points).
2. **Unknown share.** If high, the answer covers only part of the population; say which part.
3. **Value and 95 % range.** A difference counts only if its range excludes 0. With many slices, some differ by chance: confirm on the other half of the recordings before claiming.
4. **Same objects?** Two runs are comparable only with the same objects hash.
5. **Range of the run.** Objects outside the supported range are `not_supported`, not misses.

## Say what it means
- A slice shows **where**, not **why**. Before proposing a fix, propose the cause test: was a box there below the score limit (`below_score`)? Was there sensor evidence (radar/lidar points, camera view)? Is the label doubtful?
- Rank weak spots by **cost** (what the whole would gain if the slice behaved like similar objects), not by the lowest score.
- Show 3-5 example scenes with links (gt_rw Player, Loomy Browser by `split_hash` + time), never personal data.

## Report format
One line answer, a small table (value, range, objects, recordings, unknown share, against), what it does **not** show, next question or cause test.
