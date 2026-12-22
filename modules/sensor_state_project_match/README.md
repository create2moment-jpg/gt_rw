# sensor-state-project-match

Plug-in of `sensor_state`: the matcher `project_detection_metric`, which calls the project's own box matching function
instead of our numpy matcher `greedy_center_bev`. **Off by default.** It exists to cross-check the two on real data
(the parity test of `sensor_state` already compares them on random frames).

- Switch on: `--plugin project_match` and set `SENSOR_STATE_PROJECT_MATCH_FUNCTION=module.path:function`.
- The function is resolved on the first call, not at import. If it cannot be loaded (project not installed, or a library of
  it such as the jit compiler is missing) the matcher raises `Unavailable` with the reason; nothing else is affected.
- It gives the function our order of predictions (equal scores by x, y, row) and labels by ascending row, so that the
  pairs are exactly those of `greedy_center_bev` (the project's own sort order is not defined for equal scores).
- Tests: `pytest` here runs the shared matcher contract on a stand-in function; the real function's test is skipped with a
  reason where it cannot be loaded.
