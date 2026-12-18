"""Model benchmarking of the offline GT model against outside models (docs/architecture/MODELBENCH_DESIGN.md).

One framework-neutral evaluator, a prediction exchange format (``exchange.py``), a frozen comparability contract
(``contract.py``), a model registry (``registry.py``) and reports (``report.py``). Python stdlib only; the reference
project is only ever read. Contract and metric definitions: schemas/modelbench_v1.md.
"""
from __future__ import annotations

import re

EVALUATOR_VERSION = "1.0.0"   # bump when a metric of an unchanged contract, GT and predictions would change
FORMAT_VERSION = "1.0.0"      # gtbench.predictions exchange format (major bump: old readers refuse)
CONTRACT_VERSION = "1.0.0"    # gtbench.contract file
RESULT_VERSION = "1.0.0"      # gtbench.result file

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")   # contract names and model ids (used in file paths)
# Label ids without a class name in a capture (gaps and subclass ids, convert.classes_from_mapping / cover_classes).
PLACEHOLDER_CLASS_RE = re.compile(r"^id_\d+$")


class BenchError(Exception):
    """Invalid input, configuration or request. The CLI exits with `exit_code`."""

    exit_code = 1


class UsageError(BenchError):
    """Command options that do not go together."""

    exit_code = 2


class ConflictError(BenchError):
    """Drift from a frozen contract, or an attempt to change something immutable."""

    exit_code = 3


def check_name(value: str, what: str) -> str:
    """`value` if it is safe as a file name component, else BenchError."""
    if not isinstance(value, str) or not NAME_RE.match(value):
        raise BenchError(f"invalid {what} {value!r} (allowed: {NAME_RE.pattern})")
    return value
