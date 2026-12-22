"""Match rules: TOML values (DR-10). A rule says how far, whether classes must be equal, which score counts and which
matcher makes the pairs. The set of rules is part of the match set id, so a changed value is a new match set."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# The scores are placeholders until the owner gives the release thresholds (IMPROVEMENTS.md, open question 5): the
# saver's own default 0.3 for the release-like rules, the lowest stored score ("run") for the relaxed one.
DEFAULT_RULES_TOML = """
[rule.strict]
description = "2 m on the ground, same class, score 0.3 (placeholder for the release threshold)"
distance_m = 2.0
same_class = true
score_min = 0.3

[rule.low_score]
description = "as strict, but every stored box counts (the lowest score of the run)"
distance_m = 2.0
same_class = true
score_min = "run"

[rule.near05m]
description = "0.5 m on the ground, same class, score 0.3 (for the match-distance control of `metrics`)"
distance_m = 0.5
same_class = true
score_min = 0.3

[rule.near1m]
description = "1 m on the ground, same class, score 0.3"
distance_m = 1.0
same_class = true
score_min = 0.3

[rule.far4m]
description = "4 m on the ground, same class, score 0.3"
distance_m = 4.0
same_class = true
score_min = 0.3

[rule.any_class]
description = "2 m on the ground, any class, score 0.3"
distance_m = 2.0
same_class = false
score_min = 0.3
"""


class RuleError(ValueError):
    """A rule file that cannot be used; the text says which rule and which value."""


@dataclass(frozen=True)
class Rule:
    rule_id: str
    distance_m: float = 2.0
    same_class: bool = True
    score_min: float | None = None  # None: the lowest score of the run
    score_min_by_class: Mapping[str, float] = field(default_factory=dict)  # release threshold per class (class name)
    strategy: str | None = None  # name of the matcher; None: the matcher the command was given
    description: str = ""

    def limit(self, run_score_min: float, class_name: str | None) -> float:
        """The score a box of this class needs; never below what the run stored."""
        base = self.score_min_by_class.get(class_name or "", self.score_min)
        return run_score_min if base is None else max(float(base), run_score_min)

    def fingerprint_doc(self) -> dict[str, Any]:
        return {"id": self.rule_id, "distance_m": self.distance_m, "same_class": self.same_class,
                "score_min": self.score_min, "by_class": dict(sorted(self.score_min_by_class.items())),
                "strategy": self.strategy}

    def pairing_key(self) -> tuple[str | None, float, bool]:
        """Rules with the same key share one matching pass."""
        return (self.strategy, self.distance_m, self.same_class)


def parse_rules(text: str) -> dict[str, Rule]:
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RuleError(f"the rule file is not valid TOML: {exc}") from exc
    table = doc.get("rule")
    if not isinstance(table, dict) or not table:
        raise RuleError("the rule file has no [rule.NAME] table")
    out: dict[str, Rule] = {}
    for rule_id, body in table.items():
        if not isinstance(body, dict):
            raise RuleError(f"rule '{rule_id}' must be a table")
        unknown = set(body) - {"description", "distance_m", "same_class", "score_min", "score_min_by_class", "strategy"}
        if unknown:
            raise RuleError(f"rule '{rule_id}': unknown key '{sorted(unknown)[0]}'")
        distance = body.get("distance_m", 2.0)
        if isinstance(distance, bool) or not isinstance(distance, int | float) or not distance > 0:
            raise RuleError(f"rule '{rule_id}': distance_m must be a number above 0")
        same = body.get("same_class", True)
        if not isinstance(same, bool):
            raise RuleError(f"rule '{rule_id}': same_class must be true or false")
        score = body.get("score_min", "run")
        if score == "run":
            score = None
        elif isinstance(score, bool) or not isinstance(score, int | float) or not 0.0 <= score <= 1.0:
            raise RuleError(f"rule '{rule_id}': score_min must be a number from 0 to 1, or \"run\"")
        by_class = body.get("score_min_by_class", {})
        if not isinstance(by_class, dict) or not all(
                isinstance(v, int | float) and not isinstance(v, bool) and 0.0 <= v <= 1.0 for v in by_class.values()):
            raise RuleError(f"rule '{rule_id}': score_min_by_class must map class names to numbers from 0 to 1")
        out[rule_id] = Rule(rule_id, float(distance), same, None if score is None else float(score),
                            {str(k): float(v) for k, v in by_class.items()}, None if body.get("strategy") is None else str(body["strategy"]),
                            str(body.get("description", "")))
    return out


def default_rules() -> dict[str, Rule]:
    return parse_rules(DEFAULT_RULES_TOML)


def rules_fingerprint(rules: Mapping[str, Rule]) -> str:
    doc = json.dumps([r.fingerprint_doc() for _, r in sorted(rules.items())], sort_keys=True)
    return hashlib.sha256(doc.encode()).hexdigest()[:32]
