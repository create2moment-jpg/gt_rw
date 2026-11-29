# Config-agnostic runs 🔵

## What it answers
Can I debug **any** Loomy sparse-detection config with the same tool: the GT model, the 1v5r online model, release configs, lightweight variants? Can I compare them?

## How it works
- **Capture:** the capture walks the built model, finds every sparse-detection task head and writes one bundle per task. Slot groups, layers, sampling points, cameras, feature maps, classes, range and **capabilities** all come from the model itself.
- **Capabilities:** temporal memory, cross-attention weights, radar queries, camera heads, self-attention capture.
- **UI:** the workbench adapts to the capabilities. For example:
  - no memory → no tracking tab
  - weights present → weights shown instead of norm shares
- **Model notes:** model-specific knowledge (such as GT findings) comes from capture profiles (`adapters/capture/profiles.toml`), not from code.

## What it needs
Schema 1.1 bundles. Older 1.0 bundles still open, with defaults.

## Limits
- Non-detection heads (occupancy, lanes, traffic lights, …) are listed as unsupported tasks.
- Status: being implemented; synthetic `gt`, `release` and `nontemporal` profiles are used for testing.

## Related
- `docs/decisions/0002-config-agnostic-workbench.md`
- `schemas/README.md` (schema 1.1)
