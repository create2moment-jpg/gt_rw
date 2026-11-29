# Assistant guide (Copilot / Claude) ✅

## What it answers
How do I get grounded, code-cited improvement suggestions from an AI assistant instead of generic advice?

## How to use
- Open the workspace in VS Code. Copilot picks up `.github/copilot-instructions.md` automatically; Claude and other agents read `AGENTS.md`.
- Ask with references to records, for example: *"Using DC-F-xx in docs/design_study/fusion_decoder and SD/deformable_cross_attention.py, propose a QNN-friendly multi-point sampling change for 1v5r and the experiment to validate it."* More ready-made prompts are in `AGENTS.md` §6.
- Each design-study record ends with an "Ask an assistant" prompt.

## What the guide enforces
- The reference is read-only; changes go through change sets.
- Claims cite `path:line` and decision/finding IDs; inferences are marked.
- Every recommendation covers both GT (offline) and 1v5r (online).
- Workspace code stays stdlib and build-free, and config-agnostic.

## Limits
- A knowledge index (`docs/KNOWLEDGE_INDEX.md`, by file, class and decision) follows when the design study is complete.

## Related
- `AGENTS.md`
- `.github/copilot-instructions.md`
