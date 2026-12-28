# Functions on the sensor state (AEB first)

Basis: a read-only design review of 2026-12-28 at commit 45713f9 ("the review" below; its proposal is described in the points). I re-read `backend/gtdebug_backend/aeb/classify.py`, `runinput.py`, `params.py`, `simulator.py` and `modules/sensor_state/docs/DESIGN.md:271`. Nothing was run by me. [C] = read in code, [H] = hypothesis.

## Right
1. **Fix the verdicts first** (its step 1). Confirmed [C]: `classify.match` compares the predicted position at the event's start with the reference position at the reference's start (`classify.py:37-40`), so a late but correct reaction on a closing object fails the 2.5 m test and becomes "false" plus "missed". `runinput.py:201-203` turns a missing or unknown velocity into (0, 0). These two alone make today's AEB comparison with labels unusable. This step does not depend on any design choice.
2. **"The plug-in decides, the module judges."** The function never sees labels or matches. This is the one rule that makes two models, and later two functions, comparable.
3. **`not_judged` as a verdict,** and exposure counted only where the function could react. A green PASS without tracks or ego motion is worse than no result.
4. **Per frame first, events on top, `timing_ok` on every number.** Honest about 2 Hz.
5. **Rejecting option C** (a second store) and **keeping the AEB tab** for full-rate recordings.
6. **The sequence:** nothing but step 1 before the first real night and SS-1.

## Wrong, or weaker than it looks
1. **A contract with one user.** The module's own rule says an interface needs two users (`DESIGN.md:271`). The review sees it and answers with the word "experimental". A label does not make `FunctionSpec` with `levels`, `trigger_level`, `value_name`, `min_rate_hz`, `extra`, a registry and an API version right; ACC target selection (no levels, no trigger) will bend half of these fields. The part worth freezing is the **tables**, not the Python protocol.
2. **Levels at 2 Hz are not only badly timed, they are coarse.** The surrogate confirms an object over 0.2 s of consecutive frames and holds a stage 0.5 s (`params.py:80-81,90`); with frames 0.5 s apart every reaction comes at least one frame late, and the stage limits (2.6 / 1.6 / 0.9 s time to collision, `:86-88`) can be stepped over between two frames. [H] On the TEST data the stateful `level` says little. The stateless per-frame facts are the product: which object is in our way, its time to collision, on both sides.
3. **Cause by swapping, "the first property that removes the event".** The answer depends on the order of the swaps, and two errors that only act together get the wrong name. Test every property alone and report the set; "several" is a valid cause.
4. **The event counts cannot carry a comparison.** The review computes it itself: about 2.6 h, an upper limit near 1 per hour at zero events. Verdict counts will be single digits. The example output (3 true, 11 false) invites reading them. The headline must be the per-frame errors; events are a list of scenes to look at.
5. **Label speed from `object_motion` on both the function input and the judge side** makes the label side depend on a derived fact with its own errors (track differencing at 2 Hz). It is still better than zero; say so beside the number and keep `not_judged` when the track is short.
6. **Partner by "label track of the matched box"** inherits the score limit of the match. A box under the limit has no label track, so the same object appears as "missed" and, a frame later, as "false". Match for this purpose at the lowest stored score, then apply the function's own limit.
7. **"Ground-breaking" for the team** is the owner's hope, and the review rightly cools it. I agree with the review: the claim is "together, repeatable, explained", and only after one real, repeated night.

## Simpler (my recommendation)
Keep the review's direction (inside the module, judged by the module) and cut the abstraction:
- **Step 1 as written.** Now.
- **Then one concrete derived fact, not a framework:** a table `critical_object_frame` per results folder and side (prediction, label): `recording_key, frame_key, side, target key, in_path (bool), time_to_collision_s, closing_speed_m_s, judged (bool), reason`. It is computed by the stateless part of the AEB core (corridor and prediction, `corridor.py`, `predict.py`) through one adapter. Same store unit pattern as a match set, same versions, same off switch (`[functions] enabled = []`).
- **Report from it:** (a) agreement of the in-path target between model and labels per frame, (b) error of the time to collision for agreed targets, by range and class, (c) frames where only one side has a target under a limit, as a scene list. All with intervals by recording, all valid at 2 Hz, thousands of cases instead of a handful.
- **Events and levels** stay in the existing AEB tab for full-rate recordings, with the corrected verdicts.
- **The contract comes with the second user.** When ACC target selection is written, lift what both needed into `functions/port.py`. Expect it to be about a third of the proposed one: input arrays, one per-frame output table with declared columns, name, version, parameters.
- **Move the six core files** into their own package (review step 3) only when the adapter exists; before that it is a move without a user.

## What this costs and saves
Saves the review's steps 2, 5 and 7 for now (contract, generic judge, swap causes): the largest and least certain parts. Keeps the comparability, the store, the versions and the off switch. Cost of being wrong: low; the table can be read by a later generic judge unchanged.

## Checks before building anything beyond step 1
1. Count label objects by time to collision over the real facts (the review's own check). If frames with a target under 4 s are few, even the per-frame view is thin and the function layer waits.
2. Do the TEST labels carry velocity, and how long are label tracks (decides fact 5 above)?
3. Is `pred_track_id` stable enough per recording (the table says "not unique")? Card C9 shows it as a by-product.

## Not to do
A generic function API now; events per hour from 2 Hz data; interpolated frames to fake a rate; a second review database; tuning the surrogate until it looks like the product; the visible name "AEB" for the 2 Hz table (use "critical object check").
