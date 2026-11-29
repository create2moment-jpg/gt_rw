"""Small stdlib point utilities shared by the recorder triggers and the feature patches (schema 1.4).

Points are rows ``[x, y, z, *features]`` in the vehicle frame of the frame (schema 1.2 ``s0.<sensor>.points``).
``PointIndex`` buckets rows into square xy cells once per frame so that box / window queries touch only a few
cells (a lidar sweep of ~10^5 points is indexed once, not scanned per query).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


class PointIndex:
    def __init__(self, rows: Sequence[Sequence[float]], cell: float = 2.0) -> None:
        self.cell = float(cell)
        self.rows = rows
        self._cells: dict[tuple[int, int], list[int]] = {}
        c = self.cell
        for i, r in enumerate(rows):
            x, y = r[0], r[1]
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            self._cells.setdefault((math.floor(x / c), math.floor(y / c)), []).append(i)

    def __len__(self) -> int:
        return len(self.rows)

    def in_rect(self, x0: float, x1: float, y0: float, y1: float) -> list[int]:
        """Row indices with x0 <= x < x1 and y0 <= y < y1."""
        c = self.cell
        out = []
        for gx in range(math.floor(x0 / c), math.floor(x1 / c) + 1):
            for gy in range(math.floor(y0 / c), math.floor(y1 / c) + 1):
                for i in self._cells.get((gx, gy), ()):
                    r = self.rows[i]
                    if x0 <= r[0] < x1 and y0 <= r[1] < y1:
                        out.append(i)
        return out

    def in_box(self, center: Sequence[float], size: Sequence[float], yaw: float, margin: float = 0.0) -> list[int]:
        """Row indices inside an oriented box (full extents ``size`` = l, w, h), enlarged by ``margin`` metres."""
        half_l, half_w, half_h = (float(s) / 2.0 + margin for s in size[:3])
        cx, cy, cz = (float(v) for v in center[:3])
        rad = math.hypot(half_l, half_w)
        cs, sn = math.cos(yaw), math.sin(yaw)
        out = []
        for i in self.in_rect(cx - rad, cx + rad, cy - rad, cy + rad):
            r = self.rows[i]
            dx, dy = r[0] - cx, r[1] - cy
            lx, ly = cs * dx + sn * dy, -sn * dx + cs * dy
            if abs(lx) <= half_l and abs(ly) <= half_w and (len(r) < 3 or not math.isfinite(r[2]) or abs(r[2] - cz) <= half_h):
                out.append(i)
        return out


def count_in_box(indices: dict[str, PointIndex], det: dict, margin: float = 0.25,
                 sensors: Iterable[str] | None = None) -> dict[str, int]:
    """Points per sensor inside a detection / GT box (``center``, ``size``, ``yaw``)."""
    want = set(sensors) if sensors is not None else None
    return {sid: len(ix.in_box(det["center"], det["size"], float(det.get("yaw", 0.0)), margin))
            for sid, ix in indices.items() if want is None or sid in want}
