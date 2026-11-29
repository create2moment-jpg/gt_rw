# Self-attention explorer ✅ (tab 7)

## What it answers
Which other queries did a query attend to in the decoder's self-attention? Do duplicate detections attend to each other, which would mean they could suppress each other?

## How to use
Select a query or detection, then open **Self-attention**:
- **Links in BEV** to its top-K partners at the current layer or all layers. Line width shows the weight.
- **Top-K table:** slot, type, weight, score, detection.
- **Weight-by-layer × rank heatmap.**
- **Partner persistence across layers.**
- **Mutual attention within duplicate pairs.**

## What it needs
`detailed` capture with attention: `q.layer.attn_topk_idx` / `_w`, head-averaged top-8. On the model machine this comes from forward hooks or the reference's introspection tracer.

## Limits
- Weights are averaged over heads and truncated to the top-K, so per-head patterns are not stored.
- The tab is hidden when a run has no attention capture (W6).

## Related
- `docs/ground_truth/03_module_reference.md` (hybrid attention)
- `docs/ground_truth/12_evaluation_and_visualization_infra.md` (tracer)
