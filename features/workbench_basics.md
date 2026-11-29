# Workbench basics ✅

## What it answers
How to start the workbench, choose runs, sequences and frames, and move around quickly.

## How to use
1. From the workspace root, start the backend:
   ```powershell
   py -3.13 -I -B backend\run_backend.py --port 8765
   ```
2. Open `http://127.0.0.1:8765/`.
3. Top bar:
   - **Run** (A) and **B**, the comparison run used by Overview deltas and Compare
   - **Sequence**
   - **Frame** (slider, play, step)
   - **Layer** L0…L3, the decoder layer shown in layer-aware views
4. **Linked selection:** click any detection, GT box, query or track. The right-hand **Inspector** and every tab follow that selection.
5. **The URL holds the full state** (`#/<tab>?run=…&frame=…&det=…`), so a link reproduces exactly what you see.

| Key | Action |
|---|---|
| `←` / `→` (Shift: ×10), `Home` / `End` | Frame |
| `Space` | Play |
| `[` / `]` | Decoder layer |
| `1`…`9`, `0` | Tabs |
| `/` | Search in the current tab |
| `Esc` | Clear selection |
| `b` | Bookmark |
| `t` | Dark/light theme |
| `?` | Help |

BEV views zoom with the wheel only after you click them, or while holding Ctrl.

## What it needs
At least one bundle in `artifacts/runs/`: a captured run ([model_capture.md](model_capture.md)) or a synthetic run ([synthetic_runs.md](synthetic_runs.md)). Without a backend, `?mock=1` serves built-in mock data.

## Limits
- Single user, localhost only.
- No authentication.

## Related
- `frontend/README.md` (modules, how to add a tab)
- `backend/README.md` (API)
- `schemas/README.md` (bundle format)
