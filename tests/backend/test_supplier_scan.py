"""tools/dev/supplier_scan.py (card P0.2): temp git repo, import vs mention, local terms, enforce, JSON shape."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools" / "dev"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scan = _load("supplier_scan")
check = _load("check")
SECRET = "zebrafragment"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _write(root: Path, rel: str, content: str | bytes) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content if isinstance(content, bytes) else content.encode())


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _write(tmp_path, "adapters/capture/a.py", "import xtorch\nfrom xtorch_common.x import y\nimport os, loomy.core\n")
    _write(tmp_path, "backend/k/const.py", "# built on xcontract\nNAME = 'sparse_detection_temporal_v1'\n")
    _write(tmp_path, "backend/k/evil.py", "import evil\nfrom evil.mod import z\nx = evil.mod\np = 'evil/'\n"
                                        "# this is evil.\nthe evil twin\n")
    _write(tmp_path, "docs/n.md", "see azure_tools and xusecases, Loomy_Direct\nnothing\n")
    _write(tmp_path, "integrity/i.py", "import xtorch\n")
    _write(tmp_path, "blob.bin", b"\0\0import xtorch\n")
    _write(tmp_path, "config/supplier_terms.local.txt", f"# comment\n\n{SECRET}\n")
    _write(tmp_path, "notes.txt", f"has {SECRET.upper()} inside\n")
    _write(tmp_path, "untracked/u.py", "import xtorch\n")
    _git(tmp_path, "add", "--", "adapters", "backend", "docs", "integrity", "blob.bin", "notes.txt", "config")
    return tmp_path


def _hits(root: Path) -> set[tuple[str, str, str, int]]:
    return {(str(h["path"]), str(h["term"]), str(h["kind"]), int(h["line"])) for h in scan.scan(root)}  # type: ignore[call-overload]


def test_imports_and_mentions_by_kind(repo: Path):
    hits = _hits(repo)
    assert ("adapters/capture/a.py", "xtorch", "import", 1) in hits
    assert ("adapters/capture/a.py", "xtorch", "import", 2) in hits   # xtorch_common counts as xtorch
    assert ("adapters/capture/a.py", "loomy", "import", 3) in hits
    assert ("backend/k/const.py", "xcontract", "mention", 1) in hits
    assert ("backend/k/const.py", "sparse_detection_temporal_", "mention", 2) in hits
    assert {("docs/n.md", t, "mention", 1) for t in ("azure_tools", "xusecases", "loomy")} <= hits


def test_evil_is_narrow(repo: Path):
    evil = {(k, n) for p, t, k, n in _hits(repo) if p == "backend/k/evil.py" and t == "evil"}
    # the file name itself is a path hit (line 0)
    assert evil == {("import", 1), ("import", 2), ("mention", 3), ("mention", 4), ("path", 0)}   # not "evil." prose, not "evil twin"


def test_skips_untracked_binary_integrity(repo: Path):
    paths = {p for p, *_ in _hits(repo)}
    assert not paths & {"untracked/u.py", "blob.bin", "integrity/i.py"}


def test_large_file_skipped(repo: Path):
    _write(repo, "big.txt", b"import xtorch\n" + b"x" * (scan.MAX_BYTES + 1))
    _git(repo, "add", "big.txt")
    assert "big.txt" not in {p for p, *_ in _hits(repo)}


def test_local_terms_reported_anonymously(repo: Path, capsys: pytest.CaptureFixture[str]):
    assert ("notes.txt", "local#1", "mention", 1) in _hits(repo)
    out_path = repo / "r.json"
    scan.run_scan(repo, str(out_path))
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err
    assert SECRET not in out_path.read_text().lower()
    assert scan.read_local_terms(repo) == [SECRET]
    assert scan.read_local_terms(repo / "nowhere") == []


def test_json_shape_and_cap(repo: Path, capsys: pytest.CaptureFixture[str]):
    assert scan.main(["--root", str(repo), "--json", "-", "--max-files", "2"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["version"] == 1
    assert set(rep) == {"version", "totals", "by_folder", "files"}
    assert len(rep["files"]) == 2 and set(rep["files"][0]) == {"path", "term", "kind", "line"}
    t = rep["totals"]
    assert t["hits"] == sum(t["by_kind"].values()) == sum(t["by_term"].values())
    assert rep["by_folder"]["adapters"]["xtorch"] == 2
    assert rep["by_folder"]["backend"]["xcontract"] == 1
    assert t["by_kind"]["import"] == 5


def test_json_to_file_and_table(repo: Path, tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]):
    dest = tmp_path_factory.mktemp("out") / "r.json"
    assert scan.main(["--root", str(repo), "--json", str(dest)]) == 0
    assert json.loads(dest.read_text())["version"] == 1
    table = capsys.readouterr().out
    assert "adapters" in table and "TOTAL" in table and "import" in table


def test_enforce_exit_codes(repo: Path, capsys: pytest.CaptureFixture[str]):
    root = ["--root", str(repo)]
    assert scan.main(root) == 0                                         # report only
    (repo / "docs" / "clean").mkdir()
    assert scan.main([*root, "--enforce", "docs/clean"]) == 0
    assert scan.main([*root, "--enforce", "backend/k/"]) == 1
    assert "backend/k/const.py:1" in capsys.readouterr().err
    assert scan.main([*root, "--enforce", "backend/ke"]) == 2           # nonexistent dir is an error, not green
    _write(repo, "backend/ke/ok.py", "x = 1\n")
    assert scan.main([*root, "--enforce", "backend/ke"]) == 0           # prefix is by path component
    assert scan.main([*root, "--enforce", "docs", "--enforce", "adapters/capture"]) == 1


def test_check_flag_parsing_and_report(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    calls: list[Path] = []
    monkeypatch.setitem(sys.modules, "supplier_scan", scan)   # check.py imports it by bare name
    monkeypatch.setattr(scan, "run_scan", lambda root, *a, **k: calls.append(root) or 0)
    monkeypatch.setattr(check, "find_browser", lambda *_: None)
    monkeypatch.setattr(check, "run", lambda *a, **k: True)
    assert check.main(["--fast", "--supplier-report"]) == 0
    assert len(calls) == 1
    calls.clear()
    assert check.main(["--fast"]) == 0
    assert calls == []   # default off
    with pytest.raises(SystemExit):
        check.main(["--help"])
    assert "--supplier-report" in capsys.readouterr().out


def test_supplier_report_never_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def boom(*a, **k):
        raise RuntimeError("no git")
    monkeypatch.setitem(sys.modules, "supplier_scan", scan)
    monkeypatch.setattr(scan, "run_scan", boom)
    check.supplier_report()
    assert "supplier scan failed: no git" in capsys.readouterr().out


@pytest.mark.parametrize("line", [
    "from gtdebug_loomy_direct import cache_io",
    "import os; import evil",
    "m = importlib.import_module('evil.x')",
    "m = __import__('xtorch_common.y')",
    "import os, \\\n    loomy_core",
    "from x.xcontract_y import (\n    a,\n)",
])
def test_import_forms(line: str):
    kinds = {k for _t, k, _n in scan.scan_text(line + "\n", [])}
    assert "import" in kinds, line


def test_embedded_terms_are_mentions():
    got = {(t, k) for t, k, _ in scan.scan_text("run_loomy_cache()\nclass MyXtorchModel: pass\nx = 'AZURE_TOOLS'\n", [])}
    assert got == {("loomy", "mention"), ("xtorch", "mention"), ("azure_tools", "mention")}


def test_import_continuation_reports_start_line():
    hits = scan.scan_text("x = 1\nimport os, \\\n    loomy_core\n", [])
    assert ("loomy", "import", 2) in hits and not [h for h in hits if h[1] == "mention"]


def test_evil_stays_narrow_in_other_forms():
    assert scan.scan_text("import evildoer\nfrom devil import x\nm = import_module('evilx')\n", []) == []


def test_path_kind(repo: Path):
    _write(repo, "docs/MyLoomyNotes.md", "plain\n")
    _git(repo, "add", "docs")
    assert ("docs/MyLoomyNotes.md", "loomy", "path", 0) in _hits(repo)


@pytest.mark.parametrize("arg", ["./backend/k", "backend\\k", "BACKEND/K"])
def test_enforce_path_forms(repo: Path, arg: str):
    if arg != "./backend/k" and scan.os.name != "nt":
        pytest.skip("backslashes and other letter case name the same folder only on Windows")
    assert scan.main(["--root", str(repo), "--enforce", arg]) == 1


def test_enforce_absolute_and_outside(repo: Path, tmp_path_factory: pytest.TempPathFactory, capsys):
    assert scan.main(["--root", str(repo), "--enforce", str(repo / "backend")]) == 1
    outside = tmp_path_factory.mktemp("outside")
    assert scan.main(["--root", str(repo), "--enforce", str(outside)]) == 2
    assert scan.main(["--root", str(repo), "--enforce", "../" + outside.name]) == 2
    assert scan.main(["--root", str(repo), "--enforce", "backend/k/const.py"]) == 2   # a file, not a directory
    assert "outside the repository root" in capsys.readouterr().err


def test_local_term_masked_in_paths(repo: Path, capsys: pytest.CaptureFixture[str]):
    _write(repo, f"docs/{SECRET}_dir/xtorch_a.py", "import xtorch\n")
    _git(repo, "add", "docs")
    out_json = repo / "r.json"
    assert scan.main(["--root", str(repo), "--json", str(out_json), "--enforce", "docs"]) == 1
    cap = capsys.readouterr()
    assert SECRET not in (cap.out + cap.err + out_json.read_text()).lower()
    rep = json.loads(out_json.read_text())
    assert any(f["path"] == "docs/<local#1>/xtorch_a.py" for f in rep["files"])
    assert "docs/<local#1>/xtorch_a.py:1" in cap.err
    _write(repo, f"{SECRET}/b.py", "import xtorch\n")
    _git(repo, "add", SECRET)
    scan.main(["--root", str(repo), "--json", "-"])
    cap = capsys.readouterr()
    assert SECRET not in (cap.out + cap.err).lower() and "<local#1>" in json.loads(cap.out)["by_folder"]


def test_skipped_counts_reported(repo: Path, capsys: pytest.CaptureFixture[str]):
    skipped = scan.scan_with_stats(repo)[1]
    assert skipped == {"binary": 1, "large": 0, "unreadable": 0}
    scan.main(["--root", str(repo)])
    assert "content not scanned: 1 binary, 0 large, 0 unreadable" in capsys.readouterr().out
