# Demoted ideas, and the count that settles each

## Why I demote OPP-08 (validity mask)
*Observation (code):* an out-of-view sample becomes `ReLU6(bias + calib_embed)`, the same vector for every query the camera cannot see.
*Inference:* that vector is a learned "camera does not see this" flag. A zero vector carries exactly the same information. After the mask the model
would have to learn the same thing from the absence of signal. I see no mechanism by which this costs recall or precision in the default (unweighted
reducer) path. It can matter for quantisation ranges and BatchNorm statistics, which is a QNN question, not an F1 question.
*Kill test (S, no retrain):* in the error budget, compare false-box and miss rates just inside and just outside the FC1 border (+-5 deg) with the
rates 15 deg further in and out. No step at the border beyond the interval: drop OPP-08 from the 1v5r quick wins.

## Why I demote F-61 (decode 256 vs memory 192)
*Inference:* boxes on score ranks 193-256 are lost only if more than 192 queries of one frame score above the track thresholds (0.25 / 0.35, `TC/:421-422`).
*Kill test (S, SQL on saved predictions):* per frame, count boxes with score >= 0.25. If no frame reaches 192, F-61 is cosmetic and OPP-27 shrinks
to "one k everywhere for comparable evaluation".
