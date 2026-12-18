"""Registry validation and staleness; the shipped registry and watch list."""
import datetime as dt

import pytest
from bench_helpers import SHIPPED
from gtdebug_backend.modelbench import BenchError
from gtdebug_backend.modelbench import contract as contracts
from gtdebug_backend.modelbench.registry import load_registry, staleness

ENTRY = """
[[model]]
id = "ext"
kind = "external"
source_url = "https://example.invalid/repo"
commit = "unpinned"
licence = "unknown"
licence_checked = ""
sensors = ["lidar"]
causal = false
uses_future_frames = true
train_data = "nuScenes"
last_checked = "2026-01-01"
"""


def registry(tmp_path, text):
    path = tmp_path / "models.toml"
    path.write_text(text, encoding="utf-8")
    return load_registry(path)


def test_shipped_registry_is_gt_only():
    models = load_registry(SHIPPED / "models.toml")
    arms = [f"f4d-{a}" for a in ("a0", "a1", "a2", "a3", "a4", "b0", "b1", "b2")]
    assert sorted(models) == sorted(["foundation4d", "ours-gt", "sparse4d-v3", *arms])
    assert all(models[a].kind == "ours" and "unmeasured" in models[a].status for a in arms)
    assert all("untrained" in models[a].status for a in arms[1:])
    assert models["ours-gt"].config_name == "sparse_detection_temporal_ground_truth_loomy"
    assert all(models[a].config_name.startswith("f4d_") for a in arms)
    assert models["foundation4d"].kind == "paper_only"
    assert not any(row["verified"] for m in models.values() for row in m.published)


def test_shipped_config_names_are_registered_in_the_reference():
    try:
        reference = contracts.reference_path(None)
    except BenchError as e:
        pytest.skip(str(e))
    collection = reference / "xtorch_usecases/src/xtorch_usecases/multimodal/configs/config_collection.py"
    text = collection.read_text(encoding="utf-8")
    names = {m.config_name for m in load_registry(SHIPPED / "models.toml").values() if m.config_name}
    if "f4d_full" not in text:
        pytest.skip("this reference checkout has no foundation4d configs")
    assert [n for n in sorted(names) if f'"{n}"' not in text] == []


def test_shipped_watch_list():
    files = contracts.load_watch_list(SHIPPED)
    assert not [f for f in files if "1v5r" in f]
    try:
        reference = contracts.reference_path(None)
    except BenchError as e:
        pytest.skip(str(e))
    assert [f for f in files if not (reference / f).is_file()] == []


@pytest.mark.parametrize("bad", ["../x.py", "/etc/passwd", "a\\\\b.py", "C:/x.py"])
def test_watch_list_paths_must_be_relative(tmp_path, bad):
    (tmp_path / "watch.toml").write_text(f'files = ["{bad}"]\n', encoding="utf-8")
    with pytest.raises(BenchError):
        contracts.load_watch_list(tmp_path)


def test_staleness_with_injected_date(tmp_path):
    models = registry(tmp_path, ENTRY)
    fresh = staleness(models, dt.date(2026, 1, 31))
    assert [w.split(": ", 1)[1] for w in fresh] == ["upstream commit is not pinned", "licence unknown",
                                                    "no weights sha256"]
    old = staleness(models, dt.date(2026, 12, 7), max_age_days=90)
    assert "last checked 340 days ago" in old[0]
    pinned = ENTRY.replace('"unpinned"', f'"{"a" * 40}"').replace('"unknown"', '"MIT"')
    pinned += f'weights = {{ url = "u", sha256 = "{"b" * 64}", licence = "MIT" }}\n'
    assert staleness(registry(tmp_path, pinned), dt.date(2026, 1, 31)) == []
    ours = registry(tmp_path, ENTRY.replace('"external"', '"ours"'))
    assert staleness(ours, dt.date(2027, 1, 1)) == []
    paper = registry(tmp_path, ENTRY.replace('"external"', '"paper_only"'))
    assert len(staleness(paper, dt.date(2027, 1, 1))) == 1
    never = registry(tmp_path, ENTRY.replace('"2026-01-01"', '""').replace('"external"', '"paper_only"'))
    assert staleness(never, dt.date(2027, 1, 1)) == ["ext: never checked upstream"]


def test_strict_exit_code(env):
    assert env.cli("registry", "check", "--today", "2026-12-08") == 0
    assert env.cli("registry", "check", "--today", "2026-12-08", "--strict") == 4


@pytest.mark.parametrize("old, new", [
    ('kind = "external"', 'kind = "vendor"'),
    ('commit = "unpinned"', 'commit = "main"'),
    ('sensors = ["lidar"]', "sensors = []"),
    ("causal = false", 'causal = "no"'),
    ('last_checked = "2026-01-01"', 'last_checked = "yesterday"'),
    ('id = "ext"', 'id = "../ext"'),
    ('train_data = "nuScenes"', 'train_data = "nuScenes"\nsurprise = 1'),
    ('train_data = "nuScenes"', 'train_data = "nuScenes"\nclass_map = { bus = "id_5" }'),
    ('train_data = "nuScenes"', 'train_data = "nuScenes"\nweights = { sha256 = "xyz" }'),
    ('train_data = "nuScenes"', 'train_data = "nuScenes"\npublished = [{ metric = "mAP" }]'),
])
def test_validation_errors(tmp_path, old, new):
    with pytest.raises(BenchError):
        registry(tmp_path, ENTRY.replace(old, new))


def test_config_name_is_only_for_our_models(tmp_path):
    with pytest.raises(BenchError, match="only for kind 'ours'"):
        registry(tmp_path, ENTRY + 'config_name = "f4d_full"\n')
    assert registry(tmp_path, ENTRY.replace('"external"', '"ours"') + 'config_name = "f4d_full"\n')


def test_duplicate_and_empty(tmp_path):
    with pytest.raises(BenchError, match="duplicate"):
        registry(tmp_path, ENTRY + ENTRY)
    with pytest.raises(BenchError, match="at least one"):
        registry(tmp_path, "")
