"""Only ``integ_ref`` should import the reference code. The list below names what still does; it may only shrink."""

from __future__ import annotations

import ast
from pathlib import Path

ADAPTERS = Path(__file__).resolve().parents[2] / "adapters"
CAP = ADAPTERS / "capture" / "gtdebug_capture"
ROOTS = {"xtorch", "xtorch_common", "xtorch_extensions", "xtorch_usecases", "xcontract", "xusecases", "loomy",
         "loomy_usecases", "evil"}
STILL = {   # moves into the separately installed integration package with P7.1
    "check_lidar_nan.py", "equivalence.py", "explain/dn.py", "explain/matching.py", "loomy_sampling.py", "mirror.py",
    "patches/torch_glue.py", "probe/batch_snapshot.py", "probe/lightning.py", "probe/runner.py", "probe/source.py",
    "radar_frames.py", "radar_point_filter.py", "run_capture.py", "scene_source.py", "sensor_export.py", "surround.py",
}


def imported(path: Path) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
            out.add(n.module.split(".")[0])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and "." in n.value and n.value.replace(
                ".", "").replace("_", "").isalnum():   # import_module("xtorch.x"), a dotted module name in a constant
            out.add(n.value.split(".")[0])
    return out


def test_only_the_listed_files_import_the_reference():
    found = {p.relative_to(CAP).as_posix() for p in CAP.rglob("*.py") if imported(p) & ROOTS}
    assert {f for f in found if not f.startswith("integ_ref/")} == STILL


def test_the_live_server_does_not_import_the_reference():
    assert not [p.name for p in (ADAPTERS / "live").rglob("*.py") if imported(p) & ROOTS]


def test_the_interfaces_need_no_model_code():
    for name in ("api.py", "api_testing.py", "hook_manager.py"):
        src = (CAP / name).read_text(encoding="utf-8")
        assert not imported(CAP / name) & (ROOTS | {"gtdebug_capture"}), name
        assert "import torch" not in src.replace("            import torch", ""), name   # only lazily, inside a function
        assert "integ_ref import" not in src and "run_capture import" not in src, name
