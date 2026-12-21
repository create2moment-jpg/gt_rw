"""sensor_state: facts about every labelled object (what was there, what each sensor could see).

Python interface (same names, inputs and results as the command line, see ``docs/DESIGN.md``):
``build``, ``doctor``, ``list_contents``, ``schema``, ``validate``, ``show_config``. Each returns a :class:`Result`.
"""

from __future__ import annotations

__version__ = "0.1.0"
SCHEMA_VERSION = "1.1"

from sensor_state.app import build, doctor, list_contents, schema, show_config, validate  # noqa: E402
from sensor_state.core.errors import Problem, Result  # noqa: E402

__all__ = [
    "SCHEMA_VERSION",
    "Problem",
    "Result",
    "__version__",
    "build",
    "doctor",
    "list_contents",
    "schema",
    "show_config",
    "validate",
]
