# Config-agnostic runs ✅ (verified on synthetic runs; real-model capture pending)

## What it answers
Can I debug **any** reference sparse-detection config with the same tool: the GT model, the 1v5r online model, release configs, lightweight variants? Can I compare them?

## How it works
- **Capture:** the capture walks the built model, finds every sparse-detection task head and writes one bundle per task. Slot groups, layers, sampling points, cameras, feature maps, classes, range and **capabilities** all come from the model itself.
- **Capabilities:** temporal memory, cross-attention weights, radar queries, camera heads, self-attention capture.
- **UI:** the workbench adapts to the capabilities. For example:
  - no memory → no tracking tab
  - weights present → weights shown instead of norm shares
- **Model notes:** model-specific knowledge (such as GT findings) comes from capture profiles (`adapters/capture/profiles.toml`), not from code.

## What it needs
Schema 1.1 bundles. Older 1.0 bundles still open, with defaults.

## What you see per capability (verified 2026-11-29)
| Capability | Effect in the workbench |
|---|---|
| Radar queries | A radar slot group (e.g. radar [0,32), learned [32,288), memory [288,352)) in Queries and Slot groups; slot-type badges and colours |
| `num_sampling_points > 1` | Microscope and sampling cards draw all P points per layer (`s<layer>.<point>`); per-point camera validity (`k/P in view`) |
| `cross_attn_weights` | The sensor card shows "weights (model)" from the model's own cross-attention weights instead of norm shares |
| `camera_heads` | An "aux heads" overlay in Detections (BEV and camera views) |
| No temporal memory | The Tracking tab is dimmed with the reason and shows an explanatory empty state; lineage and `temporal_carryover` are hidden |
| Model notes | Shown in the Overview "Model notes" card and as contextual badges, only when the capture profile provides them |
| Different configs in A/B | The top bar shows `config · task` for each; Compare warns that the comparison is detection-level only |

Deep links work for any config: a URL with only `det=…` (or only `q=…`) fills in the linked query, track and GT, like a click.

## Limits
- Non-detection heads (occupancy, lanes, traffic lights, …) are listed as unsupported tasks.
- Verified on synthetic `gt`, `release` and `nontemporal` profiles. The capture side has not yet run on a real model.

## Related
- `docs/decisions/0002-config-agnostic-workbench.md`
- `schemas/README.md` (schema 1.1)
