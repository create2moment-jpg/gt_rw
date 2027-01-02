"""Are two trainings a fair pair: same start, same data? (standard library only)

Compares the fingerprint of the start weights, the seed of the training (``settings.seed``), the seed of the data order
(``data_seed``, the one the data loader used) and batch by batch which frames both saw and what loss they had. It says
no more than it compared; anything that is missing is "not known". Both files are read only up to the first
batch with other data.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import read as R
from .ledger_checks import finite

LOSS_REL = 1e-6
MAX_BYTES = 400 * 1024 * 1024
BATCH = re.compile(r'"b":\s*(\d+)')
LOSS = re.compile(r'"loss":\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
FRAME = re.compile(r'\["([^"]*)",\s*(-?\d+)')                     # the start of a frame entry


def _start(folder: Path) -> dict[str, Any] | None:
    path = folder / "ledger" / "start.json"
    try:
        if path.stat().st_size > 50 * 1024 * 1024:
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and str(doc.get("schema")) == "gtdebug.train_ledger" else None


def _weights(a: dict[str, Any], b: dict[str, Any]) -> str:
    x, y = ({k: v for k, v in (s.get("fingerprint") or {}).items() if k != "data_seed"} for s in (a, b))
    return ("same" if x == y else "other") if x and y else "unknown"


def _data_seed(s: dict[str, Any]) -> Any:
    """The seed of the data order (only ``settings.data_seed``: it is not the seed of the training), or None."""
    seed = (s.get("settings") or {}).get("data_seed")
    return seed if finite(seed) else None


def _same(x: Any, y: Any) -> str:
    return "unknown" if x is None or y is None else "same" if x == y else "other"


def _batches(folder: Path) -> Iterator[tuple[int, list, float | None]]:
    """(batch, frames seen as (id, frame), loss) in order; a cut-off line is skipped. Only these are picked out of each
    line: parsing a whole night twice takes several times as long."""
    path = folder / "ledger" / "steps.jsonl"
    if not path.is_file():
        return
    if path.stat().st_size > MAX_BYTES:
        raise R.Unreadable(f"{path.name} is larger than {MAX_BYTES // 2**20} MB")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            batch, frames = BATCH.search(line), line.find('"f":')
            if batch is None or frames < 0 or not line.rstrip().endswith("}"):
                continue
            loss = LOSS.search(line, 0, frames)
            yield int(batch[1]), FRAME.findall(line, frames), float(loss[1]) if loss else None


def _compare(a: Path, b: Path) -> tuple[int, int | None, int | None]:
    """(batches both have and that were compared, first batch with other data, first batch with another loss)."""
    other = _batches(b)
    right = next(other, None)
    compared, data_at, loss_at = 0, None, None
    for no, frames, loss in _batches(a):
        while right is not None and right[0] < no:
            right = next(other, None)
        if right is None:
            break
        if right[0] != no:
            continue
        compared += 1
        if frames != right[1]:
            data_at = no
            break
        if loss_at is None and finite(loss) and finite(right[2]) and not math.isclose(loss, right[2], rel_tol=LOSS_REL, abs_tol=1e-12):
            loss_at = no
    return compared, data_at, loss_at


def pair(root: Path, a: str, b: str) -> dict[str, Any]:
    if not (R.ID.match(a) and R.ID.match(b)):
        raise R.Unreadable("not a training name")
    for name in (a, b):
        if not (root / name).is_dir():
            raise FileNotFoundError(name)
    out: dict[str, Any] = {"fair": None, "weights": "unknown", "seed": "unknown", "data_seed": "unknown", "same_data_until": None,
                           "same_loss_until": None, "said": []}
    x, y = _start(root / a), _start(root / b)
    if x is None or y is None:
        out["said"] = ["Not known whether this is a fair pair: one of the two trainings has no ledger (older training)."]
        return out
    out["weights"] = _weights(x, y)
    sx, sy = ((s.get("settings") or {}).get("seed") for s in (x, y))
    out["seed"] = _same(sx if finite(sx) else None, sy if finite(sy) else None)
    dx, dy = _data_seed(x), _data_seed(y)
    out["data_seed"] = _same(dx, dy)
    compared, data_at, loss_at = _compare(root / a, root / b)
    if compared:
        out["same_data_until"] = (data_at - 1) if data_at else compared
        out["same_loss_until"] = (loss_at - 1) if loss_at else out["same_data_until"]
    said = []
    if out["weights"] == "other":
        out["fair"] = False
        said.append("Other start weights: not a fair pair. Start both from the same checkpoint.")
    if out["seed"] == "other":
        out["fair"] = False
        said.append("Other seed: the difference can come from the seed.")
    if out["data_seed"] == "other":
        out["fair"] = False
        said.append("The order of the data had another seed from the start: not a fair pair. Give both trainings the same Random seed in the form.")
    if data_at:
        out["fair"] = False
        if out["data_seed"] == "same":
            said.append(f"Same seed, but other recordings from batch {data_at} on: not a fair pair. Use the same batch size and number of workers.")
        elif out["data_seed"] == "other":
            said.append(f"Other recordings from batch {data_at} on.")
        else:
            said.append(f"Other recordings from batch {data_at} on: not a fair pair. Use the same Random seed, batch size and number of workers.")
    unrecorded = dx is None and dy is None
    if out["fair"] is None:
        if not compared:
            said.append("Not known whether this is a fair pair: the two trainings have no batch in common.")
        elif out["weights"] == "unknown":
            said.append("Not known whether this is a fair pair: the start weights were not fingerprinted (older training or switched off).")
        elif out["seed"] == "unknown":
            said.append("Not known whether this is a fair pair: the seed of one training was not recorded.")
        elif unrecorded:
            said.append("Not known whether this is a fair pair: the seed of the data order was not recorded.")
        else:                                                       # one seed of the data order missing: the data decides
            out["fair"] = True
            said.append("Same start and same data: a fair pair.")
    if unrecorded and not any("seed of the data order" in s for s in said):
        said.append("The seed of the data order was not recorded.")
    if loss_at:
        plain, other = ({k: v for k, v in (s.get("settings") or {}).items() if k not in ("lr_now", "data_seed")} for s in (x, y))
        why = "On a GPU this is normal even with the same seed." if plain == other else "The settings differ too: see the table below."
        said.append(f"The loss differs from batch {loss_at} on, with the same data up to there. {why}")
    if compared:
        said.append(f"Compared: the first {compared} batches that both have" + (", up to the first with other data." if data_at else "."))
    out["said"] = said
    return out
