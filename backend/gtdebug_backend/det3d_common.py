"""Task-level helpers shared by the 3D-detection analyses (future ``task.det3d``, card P1.1).

Whether a run carries ground truth is a property of the task, not of the explain tools; it lives here so ``analysis``,
``summary`` and the studies need not import ``explain``. ``explain.common`` re-exports these names.
"""
from __future__ import annotations

from .store import NotFound, Run, SchemaError

NO_GT_LABEL = "no ground truth (recording)"


def declares_no_gt(manifest: dict) -> bool:
    """True when the manifest says the run has no labels at all: a synthetic ``no_gt`` run or a raw-recording run
    (``source.data.gt == false``, the capture's scene source, decision 0005)."""
    if (manifest.get("synthetic") or {}).get("no_gt"):
        return True
    data = (manifest.get("source") or {}).get("data")
    return isinstance(data, dict) and data.get("gt") is False


def run_has_gt(run: Run) -> bool:
    v = getattr(run, "_explain_has_gt", None)
    if v is None:
        v = False
        if not declares_no_gt(run.manifest):
            for seq, idxs in run.seq_frames.items():
                for i in idxs[: min(len(idxs), 12)]:
                    try:
                        if run.frame(seq, i)["gt"]:
                            v = True
                            break
                    except (NotFound, SchemaError):
                        continue
                if v:
                    break
        run._explain_has_gt = v  # pyrefly: ignore
    return v
