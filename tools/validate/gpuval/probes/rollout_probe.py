"""S3 / E5 probe: the torch attention rollout (``attrib.rollout_rows``) equals the stdlib reference
(``attrib.rollout_py``) on random CUDA matrices (adapters/capture/EXPLAIN_VALIDATION.md E5 snippet)."""
from __future__ import annotations

import argparse
import os
import sys

sys.dont_write_bytecode = True


def probe(seed: int) -> dict:
    import torch
    from gtdebug_capture.explain.attrib import rollout_py, rollout_rows  # pyrefly: ignore

    torch.manual_seed(seed)
    n, L, k = 12, 3, 4
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    A = [torch.rand(n, n + 5, device=dev) for _ in range(L)]
    py = rollout_py([a.tolist() for a in A], n)
    rows = [0, 5, 11]
    idx, w = rollout_rows(A, rows, n, k=k)
    worst, problems = 0.0, []
    for r, s in enumerate(rows):
        top = sorted(range(n), key=lambda j: -py[s][j])[:k]
        if list(idx[r]) != top:
            problems.append(f"row {s}: top-k {list(idx[r])} != {top}")
        worst = max(worst, max(abs(w[r][j] - py[s][top[j]]) for j in range(k)))
    return {"ok": not problems and worst < 1e-5, "device": dev, "max_abs_weight_diff": worst, "problems": problems}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import guarded_main  # pyrefly: ignore[missing-import]

    return guarded_main(lambda: probe(a.seed), a.json_out)


if __name__ == "__main__":
    sys.exit(main())
