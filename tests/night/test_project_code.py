"""Which version of xflow evaluated a night: read from git, noted once, and told when a run goes on with other code."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "tools" / "sensor_state"))
import overnight as OV  # noqa: E402  # pyrefly: ignore[missing-import]
import project_code as PC  # noqa: E402  # pyrefly: ignore[missing-import]


def git(folder: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-q", "-m", "one", "--no-verify")
    git(tmp_path, "checkout", "-q", "-b", "feature/yaw")
    return tmp_path


def test_branch_commit_and_changed_files(repo: Path) -> None:
    clean = PC.read(str(repo))
    assert clean.text == f"branch feature/yaw at {clean.ident[:7]}" and len(clean.ident) == 40 and not clean.why
    (repo / "new.txt").write_text("not tracked", encoding="utf-8")
    assert PC.read(str(repo)) == clean
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    one = PC.read(str(repo))
    (repo / "a.py").write_text("x = 3\n", encoding="utf-8")
    two = PC.read(str(repo))
    assert one.text == two.text == clean.text + " with 1 changed file" and len({clean.ident, one.ident, two.ident}) == 3
    git(repo, "checkout", "-q", "--detach", "-f")
    assert PC.read(str(repo)).text.startswith("no branch at ")


def test_not_known_says_why(tmp_path: Path) -> None:
    assert PC.read("").why == "no xflow folder is set"
    missing = PC.read(str(tmp_path / "none"))
    assert not missing.ident and "git says" in missing.why


def test_words_of_one_two_and_edited_versions() -> None:
    a, b, a2 = PC.Code("branch a at 1111111", "1"), PC.Code("branch b at 2222222", "2"), PC.Code("branch a at 1111111", "1+x")
    assert PC.words([]) == "" and PC.add([], PC.Code(why="x")) == []
    known = PC.add(PC.add([], a), a)
    assert len(known) == 1 and PC.words(known) == "xflow branch a at 1111111"
    assert not PC.differs(known, PC.Code(why="x")) and PC.differs(known, b)
    assert PC.words(PC.add(known, b)) == "xflow branch a at 1111111, then branch b at 2222222"
    assert PC.words(PC.add(known, a2)) == "xflow branch a at 1111111, changed in between"


def night() -> SimpleNamespace:
    said: list[str] = []
    return SimpleNamespace(state={"notes": []}, said=said, say=said.append, save=lambda: None)


def test_a_night_notes_its_version_and_tells_when_it_goes_on_with_another() -> None:
    n, a, b = night(), PC.Code("branch a at 1111111", "1"), PC.Code("branch b at 2222222", "2")
    OV.tell_code(n, a, True)
    assert n.said == ["xflow version: branch a at 1111111"] and n.state["notes"] == ["xflow branch a at 1111111"]
    n.state["notes"] = []
    OV.tell_code(n, b, False)  # nothing is open: the code of today evaluated nothing
    assert len(n.said) == 1 and n.state["notes"] == ["xflow branch a at 1111111"]
    n.state["notes"] = []
    OV.tell_code(n, b, True)
    assert "two versions" in n.said[-1] and n.state["notes"][-1].endswith("then branch b at 2222222")
    s = SimpleNamespace(checkpoints=[("m", "C:\\models\\last.ckpt")])
    assert OV.checkpoint_note(s, {"name": "m"}, PC.words(n.state[PC.KEY])) == "checkpoint last.ckpt, xflow branch a at 1111111, then branch b at 2222222"
    assert OV.checkpoint_note(s, {"name": "m"}) == "checkpoint last.ckpt"


def test_not_known_is_said_and_notes_nothing() -> None:
    n = night()
    OV.tell_code(n, PC.Code(why="no xflow folder is set"), True)
    assert n.said == ["xflow version: not known (no xflow folder is set)"] and n.state["notes"] == [] and n.state[PC.KEY] == []
