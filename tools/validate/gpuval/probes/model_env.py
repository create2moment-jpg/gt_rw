"""S0 probe: what the model environment provides (torch / CUDA / cuDNN / GPUs / lightning / scipy / hungarian_cuda /
the reference packages / the adapters). Imports only; writes nothing but ``--json_out``. The reference packages are
located with ``importlib.util.find_spec`` (not executed)."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import platform
import sys

sys.dont_write_bytecode = True


def _ver(name: str) -> dict:
    try:
        m = importlib.import_module(name)
        return {"ok": True, "version": getattr(m, "__version__", None)}
    except BaseException as e:  # ImportError, OSError from native libs, ...
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


def _spec(name: str) -> dict:
    try:
        s = importlib.util.find_spec(name)
    except BaseException as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    return {"ok": s is not None, "origin": None if s is None else (s.origin or str(list(s.submodule_search_locations
                                                                                     or [])[:1]))}


def probe() -> dict:
    out: dict = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform()}
    t = _ver("torch")
    out["torch"] = t
    if t["ok"]:
        import torch

        cuda = bool(torch.cuda.is_available())
        out["cuda"] = {"available": cuda, "version": torch.version.cuda,
                       "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                       "device_count": torch.cuda.device_count() if cuda else 0, "devices": []}
        if cuda:
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                out["cuda"]["devices"].append({"index": i, "name": p.name, "cc": f"{p.major}.{p.minor}",
                                               "total_mb": round(total / 2**20), "free_mb": round(free / 2**20)})
            out["cuda"]["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    for name in ("pytorch_lightning", "lightning", "scipy", "numpy", "omegaconf", "hungarian_cuda"):
        out[name] = _ver(name)
    for name in ("xtorch", "xtorch_common", "xtorch_usecases", "xcontract", "loomy", "gtdebug_capture",
                 "gtdebug_live", "xhelpers"):
        out["spec_" + name] = _spec(name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_out", required=True)
    a = ap.parse_args()
    from _common import guarded_main  # type: ignore[import-not-found]  # same directory (script mode)

    return guarded_main(probe, a.json_out)


if __name__ == "__main__":
    sys.exit(main())
