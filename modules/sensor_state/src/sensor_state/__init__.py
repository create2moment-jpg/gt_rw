"""sensor_state: facts about every labelled object (what was there, what each sensor could see).

Python interface (same names, inputs and results as the command line, see ``docs/DESIGN.md``):
``build``, ``add_run``, ``match``, ``ask``, ``combine``, ``compact``, ``doctor``, ``export``, ``label``, ``link``, ``list_contents``, ``schema``, ``sensor_sets``, ``take_run``, ``validate``, ``show_config``, ``views``, ``gc``, ``capabilities``.
Each returns a :class:`Result`; ``read_table`` returns one table of a dataset version.
"""

from __future__ import annotations

__version__ = "0.2.0"

from sensor_state.app import (
    add_run,
    ask,
    build,
    capabilities,
    combine,
    compact,
    doctor,
    export,
    gc,
    label,
    link,
    list_contents,
    match,
    read_table,
    schema,
    sensor_sets,
    show_config,
    take_run,
    validate,
    versions,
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
    "add_run",
    "ask",
    "build",
    "capabilities",
    "combine",
    "compact",
    "doctor",
    "export",
    "gc",
    "label",
    "link",
    "list_contents",
    "match",
    "read_table",
    "schema",
    "sensor_sets",
    "show_config",
    "take_run",
    "validate",
    "versions",
    "views",
]
