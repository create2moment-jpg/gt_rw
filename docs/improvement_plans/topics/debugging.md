# Debugging: from one wrong object to its cause

Applies to: all configs. Status: **planned**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

Ranked by value for the owner. Five items, no more.

1. **A fixed triage ladder, one screen, in this order** (cheap evidence first):
   label (points in the label box, track length, size plausibility) -> sensor (radar points, FC1 visibility) -> score (was there a paired box
   under the limit?) -> matching (a box near but over the distance, or of another class?) -> temporal (first second, lost track, ghost of a dead
   track) -> query init (was any query started within reach?) -> sampling / encoder (only now a capture).
   *Exists:* steps 1-5 as `why` causes with the sentence "what to look at next". *Missing:* a link from one `why` row to the Player scene with that
   object selected, and the last two steps.
2. **Query origin and per-layer boxes for the one object** (answers "query init or decoder?"). *Exists:* Sparse internals view and head-only re-run,
   on synthetic data. *Missing:* proof on one real capture. This is the single most valuable debugging check on the target after the night.
3. **Modality attribution for false boxes:** `drop_radar` vs `radar_off` side by side (built, W38 B4). Decisive for spray vs vegetation. Keep.
4. **Two runs side by side on the same objects** (FIXED / BROKEN lists). *Exists* in `weakspots` for two runs; the GUI view of two results folders
   (T3) is missing. Needed for every before / after claim.
5. **Sensor points in predicted boxes** (topics/error_budget.md). It removes the most common wrong conclusion: calling a correct detection of an unlabelled
   object a false positive.

**Not worth more effort now:** attention-weight views (the default path has no weights: `cross_attn_compute_weights=False`, so there is nothing to
show for cross-attention), feature-map patching, training-probe timelines, more synthetic profiles, the AEB simulator UI. All of these answer
questions nobody has asked with real data yet. The owner's own rule ("value before budget; real A6000 findings first") says the same.
