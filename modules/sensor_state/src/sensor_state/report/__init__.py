"""One page about one model after a night: what was evaluated, the numbers with their intervals, weak spots, causes, and the difference to one other
model. ``collect`` gives plain data (the numbers of ``metrics``, ``weakspots`` and ``why``, nothing is calculated in another way), ``render`` makes one
HTML file without any outside resource, ``write`` puts it in place in one step.

    data, problems = collect("/data/night_store", run="model_b", baseline="night")
    write(render(data), Path("/data/night_store/export/report.html"))

The page has no verdict, no limits, no recording name, no key and no path (DR-37).
"""

from __future__ import annotations

from sensor_state.report.collect import collect
from sensor_state.report.render import render, write
from sensor_state.report.shape import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION", "collect", "render", "write"]
