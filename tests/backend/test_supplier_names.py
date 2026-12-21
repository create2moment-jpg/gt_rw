"""Supplier names stay out of the product (cards P6.1 and P7.2; the words are the ones of ``tools/dev/supplier_scan.py``).

Every hit of the scanner in the ``FOLDERS`` below must be in a file listed in ``ALLOWED`` with its reason and the card
that removes it. A file in ``ALLOWED`` that no longer has a hit fails too (a file that is not there, as in the product export, is not checked), so the list only
shrinks (same rule as ``ALLOWED`` in ``test_layers.py``). Never add an entry to get green: move the knowledge into ``integrations/gtwb_integ_ref``
(``source_kinds`` data module for names the kernel needs) or word it neutrally.
"""
from __future__ import annotations

import collections
import importlib.util
from pathlib import Path

import helpers

_spec = importlib.util.spec_from_file_location("supplier_scan", Path(helpers.WS) / "tools" / "dev" / "supplier_scan.py")
assert _spec and _spec.loader
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
ROOT = Path(helpers.WS)

FOLDERS = ("backend/gtdebug_backend/", "backend/README.md", "frontend/", "config/", "schemas/", "solutions/", "adapters/live/",
           "adapters/perfkit/", "tools/synth/", "pyproject.toml")

# repo-relative file -> (why the name is there, card that removes it)
CUT = "P7.2 product repository cut: the file moves to the integration with the reference project settings"
ALLOWED: dict[str, tuple[str, str]] = {
    "config/cache.toml": ("the reference source id (part of cache keys) and the reference test-data path", CUT),
    "config/reference_project.toml": ("the reference project's GT model config path and function", CUT),
    "config/validation.toml": ("default reference config name of the validation run", CUT),
    "config/validation.local.toml.example": ("example reference config name and data override", CUT),
}


def core_hits() -> dict[str, set[str]]:
    out: dict[str, set[str]] = collections.defaultdict(set)
    local = S.read_local_terms(ROOT)
    in_git = (ROOT / ".git").exists()      # the product export is a plain folder, not a checkout
    for h in S.scan_with_stats(ROOT, plain=not in_git)[0]:
        path = str(h["path"])
        if path.startswith(FOLDERS):
            out[S.mask_path(path, local)].add(str(h["term"]))
    return out


def test_supplier_names_are_only_in_the_listed_files():
    hits = core_hits()
    new = {p: sorted(t) for p, t in hits.items() if p not in ALLOWED}
    assert new == {}, "move this knowledge into integrations/gtwb_integ_ref (or word it neutrally); see the module docstring"


def test_a_listed_file_without_a_hit_is_removed_from_the_list():
    stale = sorted(p for p in set(ALLOWED) - set(core_hits()) if (ROOT / p).exists())
    assert stale == [], "these files are clean now: delete their ALLOWED entries"


def test_every_entry_names_a_reason_and_a_card():
    for path, (why, card) in ALLOWED.items():
        assert why.strip() and card.startswith("P"), path
