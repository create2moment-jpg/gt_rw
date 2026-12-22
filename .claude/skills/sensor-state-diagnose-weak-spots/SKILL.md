---
name: sensor-state-diagnose-weak-spots
description: Find where and why a detector (1v5r, GT model, others) loses quality with sensor_state - error budget, search and confirm halves, cost ranking, cause test, fix proposal. Use when someone asks "where can we gain performance" or "why is the model worse than expected".
---
# Diagnose weak spots

Background: `feature_development/sensor_state_evaluation_platform/concept/ERROR_BUDGET.md`, `concept/archive/OPTIMIZER.md`, `concept/PLAN_W47.md` (D3, D3b, D3c, D4).

## Loop
1. **Fix the ruler:** test set (recording list + hash), matching rules, score limit, supported range. Never change them during the loop.
2. **Error budget:** misses and false objects under the strict rule; how many disappear under relaxed rules (position, class, score) = "almost found"; the rest is "never seen". Split "never seen" by sensor evidence (no points at all vs points but no box).
3. **Search half / confirm half:** split recordings in two. Search slices (fixed one- and two-factor list first) on one half only; confirm the best on the other half. Report false-discovery risk.
4. **Cost ranking:** for each confirmed slice, the gain if it behaved like similar objects outside it. Slices overlap; costs do not add up.
5. **Cause test** for the top 3 (skill `sensor-state-interpret-answer`): lost before the model (no evidence), in the model (evidence but no box or box below score), or in the label (doubtful).
6. **Plan:** one change per weak spot, the question that must improve, and the questions that must not get worse (control group). After the change: same questions, same objects hash.
7. **Remember:** save the questions in the catalogue; they become regression questions or gates.

Never conclude from one recording; never fix what the cause test did not confirm.
