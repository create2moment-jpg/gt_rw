"""Made-up splits and records. Nothing here comes from a real dataset."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from split_quality import Count, Expected, Measurement, Policy, Source, parse_policy, to_line, write_text

SOURCE = Source("made_up", 3, "labels")
HEAD = 'schema = "split_quality.policy/1"\nname = "test"\n'
SELECT = HEAD + 'mode = "select"\ncannot_judge = "keep"\nmin_measured = 0.9\n'
RULE = '[[rule]]\ncheck = "labels"\ncount = "jump"\nmax_share = 0.05\nmin_checked = 100\naction = "leave_out"\n'


def split(i: int, usage: Any = "train", kind: Any = "auto", **groups: tuple[str, ...]) -> Expected:
    return Expected(f"id{i:06d}", usage, kind, SOURCE, groups)


def record(s: Expected, fired: int = 0, checked: int = 1000, *, status: Any = "ok", why: str | None = None, **more: Any) -> Measurement:
    values: dict[str, Any] = {"check": "labels", "check_version": 1, "rules_sha256": "r1", "source": s.source, **more}
    counts = {"jump": Count(checked, fired), "double": Count(checked, 0)} if status == "ok" else {}
    return Measurement(s.split_id, s.usage, s.label_kind, status=status, counts=counts, why=None if status == "ok" else why or "no reason given", **values)


def policy(rules: str = RULE, head: str = SELECT) -> Policy:
    return parse_policy(head + rules)


def write(path: Path, items: Iterable[Expected | Measurement]) -> Path:
    write_text(path, "".join(to_line(x) + "\n" for x in items))
    return path


def drive(n: int, rates: Mapping[str, tuple[float, float]], seed: int = 1) -> tuple[list[Expected], list[Measurement]]:
    """``n`` splits. ``rates``: count -> (fault rate of a good split, of a bad one); every tenth split is bad, more often at night."""
    draw = random.Random(seed)
    splits, records = [], []
    for i in range(n):
        night = draw.random() < 0.2
        bad = draw.random() < (0.2 if night else 0.075)
        light: dict[str, tuple[str, ...]] = {} if draw.random() < 0.1 else {"time_of_day": ("night",) if night else ("day",)}
        road = {"road_type": (draw.choice(("highway", "rural", "urban")),)}
        s = split(i, kind="manual" if i % 13 == 0 else "auto", **light, **road)
        checked = draw.randint(300, 2500)
        counts = {name: Count(checked, sum(draw.random() < pair[bad] for _ in range(checked)) if n < 5000 else min(checked, round(draw.expovariate(1 / (checked * pair[bad] + 1e-9)))))
                  for name, pair in rates.items()}
        splits.append(s)
        records.append(Measurement(s.split_id, s.usage, s.label_kind, "labels", 1, "r1", "ok", s.source, counts))
    return splits, records
