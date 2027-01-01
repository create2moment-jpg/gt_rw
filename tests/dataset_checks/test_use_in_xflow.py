"""The code of the guide modules/split_quality/docs/USE_IN_XFLOW.md, run as it stands there with a stand-in for the config of xflow. The real xflow is not here."""

from __future__ import annotations

import importlib
import re
import sys
from enum import IntEnum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Any

import pytest

LIB = Path(__file__).resolve().parents[2] / "modules" / "split_quality"
sys.path.insert(0, str(LIB / "src"))
sq: Any = importlib.import_module("split_quality")
main: Any = importlib.import_module("split_quality.__main__").main
GUIDE = (LIB / "docs" / "USE_IN_XFLOW.md").read_text(encoding="utf-8")
SOURCE = sq.Source("made_up", 13, "labels")
POLICY = 'schema = "split_quality.policy/1"\nname = "x"\nmode = "select"\ncannot_judge = "keep"\nmin_measured = 0.9\n[[rule]]\ncheck = "c"\ncount = "jump"\nmax_share = 0.5\nmin_checked = 1\naction = "leave_out"\n'


class Usage(IntEnum):
    TRAINING = 1
    VALIDATION = 2


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ("xcontract", "xcontract.data", "xcontract.data.definitions", "xcontract.data.definitions.usage"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(sys.modules["xcontract.data.definitions.usage"], "Usage", Usage, raising=False)
    [code] = re.findall(r"```python\n(.*?)```", GUIDE, re.S)
    space: dict[str, Any] = {}
    exec(compile(code, "USE_IN_XFLOW.md", "exec"), space)  # the text of our own guide
    return space["use_split_list"]


def decide(tmp_path: Path, policy: str = POLICY) -> Path:
    """Ten made-up splits; the first one is full of faults."""
    ids = [f"s{i}" for i in range(10)]
    (tmp_path / "p.jsonl").write_text("".join(sq.to_line(sq.Expected(i, "train", "auto", SOURCE, {})) + "\n" for i in ids))
    (tmp_path / "r.jsonl").write_text("".join(sq.to_line(sq.Measurement(i, "train", "auto", "c", 1, "d" * 64, "ok", SOURCE, {"jump": sq.Count(10, 9 if i == "s0" else 0)})) + "\n" for i in ids))
    (tmp_path / "policy.toml").write_text(policy)
    assert main(["decide", "--records", str(tmp_path / "r.jsonl"), "--population", str(tmp_path / "p.jsonl"), "--policy", str(tmp_path / "policy.toml"), "--out", str(tmp_path / "d")]) == 0
    return tmp_path / "d"


def config(**more: Any) -> NS:
    own = {"dataset_split": None, "recordings": None, "name": "made_up", "version": 13, **more}
    return NS(**own, get_effective_dataset_name=lambda: own["name"], get_effective_dataset_version=lambda: {Usage.TRAINING: own["version"], Usage.VALIDATION: 14})


def test_only_the_training_gets_the_list(use: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    folder = decide(tmp_path)
    for before in (None, {Usage.VALIDATION: ["v"]}):
        c = config(recordings=before)
        use(c, folder)
        assert c.recordings == {**(before or {}), Usage.TRAINING: [f"s{i}" for i in range(1, 10)]}
    assert "9 of 10 splits" in caplog.text and "s1" not in caplog.text


@pytest.mark.parametrize("more", [{"name": "other"}, {"version": 12}, {"version": None}, {"dataset_split": Usage.VALIDATION}])
def test_other_data_is_refused(use: Any, tmp_path: Path, more: dict[str, Any]) -> None:
    c = config(**more)
    with pytest.raises(ValueError, match=r"the list"):
        use(c, decide(tmp_path))
    assert c.recordings is None


def test_a_decision_without_a_list_is_refused(use: Any, tmp_path: Path) -> None:
    c = config()
    with pytest.raises(sq.DecisionError, match="only reports"):
        use(c, decide(tmp_path, 'schema = "split_quality.policy/1"\nname = "x"\nmode = "report"\n'))
    assert c.recordings is None


def test_the_check_in_the_log_counts_all_processes_and_expects_at_most_the_number_left_out() -> None:
    part = GUIDE.split("## 2.")[0]
    human, prompt = part.split("**Did it work?")[1].split("```text")
    for text in (human, prompt):
        assert "one process" in text and "all ranks" in text
    assert "at most** M" in human and "more than the number left out" in prompt and "must fall by" not in part and "not fall by the number" not in part


def test_the_policy_of_the_feature_page_works_and_every_rule_has_its_name_there() -> None:
    page = (LIB.parents[1] / "features" / "gt_quality.md").read_text(encoding="utf-8")
    [text] = re.findall(r"```toml\n(.*?)```", page, re.S)
    policy = sq.parse_policy(text)
    sys.path.insert(0, str(LIB.parents[1] / "tools" / "dataset_checks"))
    rules = importlib.import_module("label_quality").RULES
    assert policy.mode == "select" and policy.rules[0].count in rules
    assert all(f"| `{name}` |" in page for name in rules)
