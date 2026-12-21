"""tools/dev/product_export.py (card P7.2, preparation) on a small temporary repository: only tracked files of the listed
paths, the refusals (dirty tree, non-empty destination, destination inside a checkout), the manifest, and the supplier
scan of the copy (a planted name must fail it)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools" / "dev"
PLANT = "xto" + "rch"        # a supplier name, written so that this file itself holds none


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PE = _load("product_export")
SCAN = sys.modules["supplier_scan"]


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", str(root), *args], check=True, capture_output=True)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, "utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    """(repository, list file): included, excluded, untracked and ignored files."""
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    write(r, "backend/pkg/a.py", "x = 1\n")
    write(r, "backend/pkg/skip_me.py", "x = 2\n")
    write(r, "docs/guide.md", "a guide\n")
    write(r, "integrations/p/q.py", "y = 1\n")
    write(r, "README.md", "internal\n")
    write(r, ".gitignore", "ignored.txt\n")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "one")
    write(r, "backend/pkg/untracked.py", "z = 1\n")           # not tracked: never exported
    write(r, "backend/pkg/ignored.txt", "z = 1\n")
    lst = tmp_path / "list.toml"
    lst.write_text('include = ["backend", "docs/guide.md"]\nexclude = ["backend/pkg/skip_*"]\n')
    return r, lst


def files_of(dest: Path) -> set[str]:
    return {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}


def test_copies_only_tracked_listed_files_and_writes_the_manifest(repo, tmp_path):
    r, lst = repo
    dest, manifest = PE.export(r, tmp_path / "out", list_file=lst)
    assert files_of(dest) == {"backend/pkg/a.py", "docs/guide.md", PE.MANIFEST}
    on_disk = json.loads((dest / PE.MANIFEST).read_text("utf-8"))
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert on_disk["source_commit"] == head == manifest["source_commit"]
    assert set(on_disk["files"]) == {"backend/pkg/a.py", "docs/guide.md"} and on_disk["dirty_source_files"] == []
    assert on_disk["files"]["backend/pkg/a.py"] == PE.sha256(dest / "backend/pkg/a.py")
    assert not (dest / ".git").exists() and "oundary check" in on_disk["notice"]


def test_an_empty_existing_destination_is_fine_a_non_empty_one_is_refused_and_untouched(repo, tmp_path):
    r, lst = repo
    empty = tmp_path / "empty"
    empty.mkdir()
    PE.export(r, empty, list_file=lst)
    full = tmp_path / "full"
    full.mkdir()
    (full / "keep.txt").write_text("mine")
    with pytest.raises(PE.Refused, match="not an empty folder"):
        PE.export(r, full, list_file=lst)
    assert files_of(full) == {"keep.txt"} and (full / "keep.txt").read_text() == "mine"
    afile = tmp_path / "afile"
    afile.write_text("x")
    with pytest.raises(PE.Refused):
        PE.export(r, afile, list_file=lst)


def test_a_destination_inside_a_git_checkout_is_refused(repo, tmp_path):
    r, lst = repo
    with pytest.raises(PE.Refused, match="inside the git checkout"):
        PE.export(r, r / "out", list_file=lst)
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q")
    with pytest.raises(PE.Refused, match="inside the git checkout"):
        PE.export(r, other / "deep" / "out", list_file=lst)
    assert not (r / "out").exists() and not (other / "deep").exists()


def test_a_dirty_included_file_is_refused_unless_allowed_and_an_excluded_one_does_not_matter(repo, tmp_path):
    r, lst = repo
    write(r, "integrations/p/q.py", "y = 2\n")           # not included: no effect
    PE.export(r, tmp_path / "ok", list_file=lst)
    write(r, "backend/pkg/a.py", "x = 99\n")
    with pytest.raises(PE.Refused, match=r"differ from HEAD.*backend/pkg/a.py"):
        PE.export(r, tmp_path / "no", list_file=lst)
    assert not (tmp_path / "no").exists()
    dest, manifest = PE.export(r, tmp_path / "yes", allow_dirty=True, list_file=lst)
    assert manifest["dirty_source_files"] == ["backend/pkg/a.py"] and (dest / "backend/pkg/a.py").read_text() == "x = 99\n"


def test_a_staged_new_file_counts_as_dirty(repo, tmp_path):
    r, lst = repo
    write(r, "backend/pkg/new.py", "n = 1\n")
    git(r, "add", "-N", "backend/pkg/new.py")
    with pytest.raises(PE.Refused, match=r"new\.py"):
        PE.export(r, tmp_path / "out", list_file=lst)


def test_an_include_entry_without_files_is_refused(repo, tmp_path):
    r, lst = repo
    lst.write_text('include = ["backend", "nowhere"]\n')
    with pytest.raises(PE.Refused, match="nowhere"):
        PE.export(r, tmp_path / "out", list_file=lst)


def test_a_link_is_never_exported(repo, tmp_path):
    r, lst = repo
    try:
        (r / "backend" / "link.py").symlink_to(r / "backend" / "pkg" / "a.py")
    except OSError:
        pytest.skip("no symlinks here")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "link")
    with pytest.raises(PE.Refused, match="not a regular file"):
        PE.export(r, tmp_path / "out", list_file=lst)


def test_clean_export_exits_0_and_a_planted_name_exits_1_with_the_hit_listed(repo, tmp_path, capsys):
    r, lst = repo
    assert PE.main([str(tmp_path / "a")], root=r, list_file=lst) == 0
    assert "oundary check" in capsys.readouterr().out
    write(r, "backend/pkg/a.py", f"import {PLANT}\n")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "plant")
    assert PE.main([str(tmp_path / "b")], root=r, list_file=lst) == 1
    cap = capsys.readouterr()
    assert f"backend/pkg/a.py:1  {PLANT} (import)" in cap.err and "oundary check" in cap.err
    assert (tmp_path / "b" / "backend/pkg/a.py").is_file()            # exported, but reported


def test_the_command_refuses_with_exit_2_and_writes_nothing(repo, tmp_path, capsys):
    r, lst = repo
    write(r, "backend/pkg/a.py", "x = 3\n")
    assert PE.main([str(tmp_path / "out")], root=r, list_file=lst) == 2
    assert "refused" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_the_plain_folder_scan_finds_a_planted_name_without_git(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f.txt").write_text(f"see {PLANT} here\n")
    (tmp_path / "ok.txt").write_text("nothing\n")
    hits, _ = SCAN.scan_with_stats(tmp_path, plain=True)
    assert [(h["path"], h["term"], h["line"]) for h in hits] == [("x/f.txt", PLANT, 1)]


def test_the_real_list_names_existing_paths_and_keeps_the_internal_ones_out():
    include, exclude = PE.read_list()
    root = _TOOLS.parents[1]
    tracked = PE._names(PE._git(root, "ls-files", "-z"))
    got = PE.select(tracked, include, exclude)
    assert got and all(any(p == i or p.startswith(i + "/") for p in tracked) for i in include)
    banned = ("integrations/", "commands/", "adapters/capture/", "adapters/loomy_direct/", "knowledge/", "integrity/",
              "scenario_study/", "integration_package/", "roadmap/", "docs/ground_truth/")
    assert not [p for p in got if p.startswith(banned)]
    assert not {"README.md", "AGENTS.md", "PROJECT_RULES.md"} & set(got)
    assert "docs/runbooks/WRITE_A_PLUGIN.md" in got and "tools/dev/supplier_scan.py" in got
