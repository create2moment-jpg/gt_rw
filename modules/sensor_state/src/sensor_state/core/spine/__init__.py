"""The spine (DR-06): recording, frame, object and track rows, made by the core from the reader and never by a fact.
The groups are always built; every other fact group needs the spine rows of its level."""

from __future__ import annotations

from sensor_state.core.spec import FactSpec
from sensor_state.core.spine import frame, object, recording, track

SPECS: dict[str, FactSpec] = {m.SPEC.name: m.SPEC for m in (recording, frame, object, track)}

__all__ = ["SPECS"]
