# C2 Saturation and cap counts (decides F-61 / OPP-27)

Rules for every card and status: [README.md](README.md).

- Goal: know whether any frame comes near the memory or decode size.
- Files: a saved question under the module's question files; no code change.
- Steps: on the night's predictions, per frame count boxes with score >= 0.25 and >= 0.35; report the maximum, the 99th percentile and the number of
  frames with count >= 192, >= 100; report the largest number of boxes per frame in the file (shows the real cap).
- Acceptance: one table; the numbers are reproducible by re-running the question.
- Escalate: if the largest count equals a round cap (100, 224, 256) in many frames: the saver is cutting, tell Opus.

## Result
