"""sensor_state: facts about every labelled object (what was there, what each sensor could see).

Python interface (same names, inputs and results as the command line, see ``docs/DESIGN.md``):
``build``, ``combine``, ``doctor``, ``list_contents``, ``schema``, ``validate``, ``show_config``, ``views``, ``gc``, ``capabilities``.
Each returns a :class:`Result`; ``read_table`` returns one table of a dataset version.
"""

from __future__ import annotations

__version__ = "0.2.0"

from sensor_state.app import (
    build,
    capabilities,
    combine,
    doctor,
    gc,
    list_contents,
    read_table,
    schema,
    show_config,
    validate,
    views,
)
from sensor_state.core.errors import Problem, Result
from sensor_state.core.versions import (
    CONTRACT_VERSION,
    CORE_TABLE_VERSION,
    LAYOUT_VERSION,
    PLUGIN_API,
)

__all__ = [
    "CONTRACT_VERSION",
    "CORE_TABLE_VERSION",
    "LAYOUT_VERSION",
    "PLUGIN_API",
    "Problem",
    "Result",
    "__version__",
    "build",
    "capabilities",
    "combine",
    "doctor",
    "gc",
    "list_contents",
    "read_table",
    "schema",
    "show_config",
    "validate",
    "views",
]
