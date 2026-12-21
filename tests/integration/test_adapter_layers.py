"""Layering of the adapters that belong to the reference integration (the product's adapters are checked by
tests/backend/test_layers.py, which is part of the product export; these checks name the integration, so they are not).

Moved from tests/backend/test_layers.py: the ``ADAPTER_IMPORTS_BACKEND`` entry of the direct reader, the derived adapter
package list containing it, and the existence check of ``integrations/gtwb_integ_ref``.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
ADAPTER = WS / "adapters" / "loomy_direct"
# repo-relative file -> reason (the only file of the adapter that imports the backend)
IMPORTS_BACKEND = {"adapters/loomy_direct/gtdebug_loomy_direct/cache_io.py": "P6.1 the reference reader moves to integ.ref"}


def _imports_backend(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "gtdebug_backend" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "gtdebug_backend":
            return True
    return False


def test_only_known_files_of_the_direct_reader_import_the_backend():
    found = {p.relative_to(WS).as_posix() for p in ADAPTER.rglob("*.py")
             if "tests" not in p.relative_to(ADAPTER).parts and not p.name.startswith("test_") and _imports_backend(p)}
    assert sorted(found - set(IMPORTS_BACKEND)) == [], "adapters must not import the backend"
    assert sorted(set(IMPORTS_BACKEND) - found) == [], "stale entry"


def test_the_direct_reader_is_an_adapter_package():
    assert (ADAPTER / "gtdebug_loomy_direct" / "__init__.py").is_file()


def test_the_integration_package_exists():
    assert os.path.isfile(WS / "integrations" / "gtwb_integ_ref" / "__init__.py")
