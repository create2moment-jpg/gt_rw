"""Columns (numpy arrays or lists) to an Arrow table without a Python loop over the values. NaN and infinity in a real
column are unknown (null), as in the store port; a text column may be a list or an object array of str and None."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyarrow as pa

from sensor_state.core.spec import FactSpec

_TYPES = {"text": pa.string(), "int": pa.int64(), "real": pa.float64(), "bool": pa.bool_()}


def column(type_: str, values: Any) -> pa.Array:
    arrow = _TYPES[type_]
    if isinstance(values, np.ndarray) and values.dtype != object:
        if type_ == "real":
            a = values.astype(np.float64, copy=False)
            return pa.array(a, type=arrow, mask=~np.isfinite(a))
        return pa.array(values, type=arrow)
    if type_ == "real":
        a = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
        return pa.array(a, type=arrow, mask=~np.isfinite(a))
    return pa.array(values.tolist() if isinstance(values, np.ndarray) else values, type=arrow)


def to_table(spec: FactSpec, columns: Mapping[str, Any]) -> pa.Table:
    names = [c.name for c in spec.columns]
    if set(columns) != set(names):
        raise ValueError(f"table '{spec.name}': wrong columns {sorted(set(columns) ^ set(names))}")
    lengths = {len(columns[n]) for n in names}
    if len(lengths) > 1:
        raise ValueError(f"table '{spec.name}': columns of different length")
    return pa.table({c.name: column(c.type, columns[c.name]) for c in spec.columns})
