# Query explorer ✅ (tab 4) and slot-group comparison (tab 5)

## What it answers
- Where are all query slots in this frame?
- Which slots produce detections, and how do scores evolve per layer?
- Do the learned reference points cover where objects actually are?

## How to use
**Queries tab:**
- All slots in BEV, positioned by reference point or by predicted centre at the current layer, and coloured by score or slot type.
- **Which slots:** one filter drives the BEV and the table.
  - *Slots* chips: `all`, or one or more slot groups at once (learned, memory, radar, … as the model has them).
  - *State* chips: any, decoded (became a detection), TP, FP, kept in memory (selected into the next frame's
    memory), tracked (track id ≥ 0), not decoded. Kept / tracked only show for models with temporal memory.
  - *Min score* at the selected layer.
  - Every chip shows how many slots clicking it would show (e.g. `memory 92/192` = 92 of the 192 memory slots match
    the state and score filter). The HUD says `N of M slots shown`.
- A table of the shown slots: slot, type, score at the selected layer, **final** (last-layer) score, **peak L** (the
  layer with the highest score), **conf** (the decoded detection's confidence), class at the layer and final class,
  track, misses, reference range, |centre − ref|, detection id, **kept** (in memory next frame), matched **GT** with
  BEV **dist** and **IoU**, **x / y** of the shown position, status.
- **Learned reference-point coverage:** coverage of GT by learned reference points per range bin, and density of reference points vs GT along x. *Correlation.*
- Selecting a slot shows its layer evolution and history.

## Slot-group comparison
The **Learned vs Tracked** tab compares slot groups side by side: learned vs memory (tracked), and radar queries when the model has them. Per group it shows:
- BEV, number of slots, number decoded, TP/FP/below, precision
- score distribution
- mean score per layer
- range of TPs/FPs
- mean sensor norms

Typical reading: memory queries start with high scores at L0 because they carry content; learned queries rise across layers.

## What it needs
`standard` capture. For 1.0 bundles, slot groups default to learned + memory (decision 0002).

## Limits
- Generalising beyond learned/memory (radar and other groups, other configs) is in progress (W6).
- The coverage view assumes learned reference points are static per checkpoint, which is true for the GT config (DC-Q records).

## Related
- `docs/ground_truth/04_query_lifecycle.md`
- `docs/design_study/queries_temporal/`
