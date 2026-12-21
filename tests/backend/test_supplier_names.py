"""Supplier names stay out of the backend core (card P6.1; the words are the ones of ``tools/dev/supplier_scan.py``).

Every hit of the scanner in ``backend/gtdebug_backend`` must be inside ``integ_ref/`` (the package of the reference
integration) or in a file listed in ``ALLOWED`` with its reason and the card that removes it. A file in ``ALLOWED`` that
no longer has a hit fails too, so the list only shrinks (same rule as ``ALLOWED`` in ``test_layers.py``). Never add an
entry to get green: move the knowledge into ``integ_ref`` or word it neutrally.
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

CORE = "backend/gtdebug_backend/"
INTEG = CORE + "integ_ref/"

# file below backend/gtdebug_backend -> (why the name is there, card that removes it)
DOC = "P7.2 product repository: documentation of where the reference source defines it, reworded before the cut"
ALLOWED: dict[str, tuple[str, str]] = {
    "aeb/corridor.py": ("docstring names the reference loader file the corridor maths mirrors", DOC),
    "aeb/predict.py": ("docstring names the reference collision scorer the maths mirrors", DOC),
    "aeb/quality.py": ("reads the run's source kind 'loomy' (preprocessed relative ego) to warn about the ego speed",
                       "P7.1 the Loomy reader leaves; the kind becomes a declared source property"),
    "diagnostics/checks.py": ("names the 'Loomy direct export' check of a run's provenance",
                              "P7.1 the Loomy reader leaves; the check moves with it"),
    "geometry.py": ("docstring names the reference camera model the cylinder port follows", DOC),
    "namespaces/det3d.py": ("comment names the reference loader that leaves velocity unset", DOC),
    "radar_attrs/job.py": ("comments name the reference radar field list and the next dataset", DOC),
    "resources/api.py": ("reads the frame key 'loomy' (datum digests) for the read-ahead of neighbouring frames",
                         "P7.1 the key becomes a plugin-declared warm-up field of the run"),
    "resources/config.py": ("setting description mentions the datum read-ahead", DOC),
    "resources/disk.py": ("docstring and the source kind 'loomy_direct' that marks an export as regenerable",
                          "P7.1 the Loomy reader leaves; regenerable kinds come from the source-kind provider"),
    "sensors/__init__.py": ("docstring mentions the dataset loader", DOC),
    "sensors/checks.py": ("messages cite finding F-58 about the Loomy loader", DOC),
    "sensors/health.py": ("reads the frame key 'loomy' (stream timing, radar stream) and cites F-58",
                          "P7.1 the key becomes a declared sensor-timing field"),
    "server.py": ("comment names a perf probe of the Loomy reader", DOC),
    "store.py": ("docstring names a perf probe of the Loomy reader", DOC),
    "studies/s_sensors.py": ("text cites F-58 and the Loomy lidar point count", DOC),
    "training_logs/parser.py": ("docstring names the reference training runner that writes the log", DOC),
}


def core_hits() -> dict[str, set[str]]:
    out: dict[str, set[str]] = collections.defaultdict(set)
    local = S.read_local_terms(ROOT)
    for h in S.scan(ROOT):
        path = str(h["path"])
        if path.startswith(CORE) and not path.startswith(INTEG):
            out[S.mask_path(path[len(CORE):], local)].add(str(h["term"]))
    return out


def test_supplier_names_are_only_in_integ_ref_or_listed():
    hits = core_hits()
    new = {p: sorted(t) for p, t in hits.items() if p not in ALLOWED}
    assert new == {}, "move this knowledge into integ_ref (or word it neutrally); see the module docstring"


def test_a_listed_file_without_a_hit_is_removed_from_the_list():
    stale = sorted(set(ALLOWED) - set(core_hits()))
    assert stale == [], "these files are clean now: delete their ALLOWED entries"


def test_every_entry_names_a_reason_and_a_card():
    for path, (why, card) in ALLOWED.items():
        assert why.strip() and card.startswith("P"), path
