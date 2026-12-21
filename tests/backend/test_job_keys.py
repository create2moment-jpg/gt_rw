"""P1.4: the content key of every job kind is unchanged by the move of the kinds next to their packages.

The keys below were captured with the single ``jobs/kinds.py`` before the move, on the shared two-sequence fixture run
(``fixture_runs``), with the bundle signature stubbed (it hashes file mtimes) and the producers' code version pinned
(it hashes the source files, which a refactor changes by design). So the test pins everything else the key covers: the
producer name and version, the run signature shape, the parameters and the unit split. Also: the registry lists every
kind once, the kinds are reachable by the old ``jobs.kinds`` names, and a broken provider is isolated.
"""
from __future__ import annotations

import pytest
from fixture_cache import fixture_runs
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.jobs import core as JC
from gtdebug_backend.jobs import kinds as K
from gtdebug_backend.jobs import registry
from gtdebug_backend.plugins import PluginRegistry
from gtdebug_backend.resources import persist as PS
from gtdebug_backend.store import Store
from gtdebug_backend.studies import ResultCache, select
from gtdebug_backend.studies import runner as SR

RUN_ARGS = dict(seed=7, variant="b", n_seq=2, n_frames=16, images=False, quiet=True)

# kind -> (producer, key, first units, unit count)
GOLDEN = {
    "summary": ("jobs.summary", "07c5daa2c4fc94492465b2d33806758e92551fc1dacdef35602af3821c724b0b",
                ["seq_0001#0", "seq_0002#0"], 2),
    "tracks": ("jobs.tracks", "9b2b5390d1e8b0d1a230a650fea52fc1b0b6075b5b8ba186b5b786b3f48ba3c5", ["seq_0001"], 1),
    "signatures": ("explain.signatures", "b64465cf93289c4a114eabde9562a1acb622580183f0be74df9f6f716951f138",
                   ["seq_0001#0", "seq_0002#0"], 2),
    "fp_clusters": ("jobs.fp_clusters", "0f0004d338230382f080b2d87d7844cd0f6d6c840d74342d7e59f82cea8aa8e2",
                    ["clusters"], 1),
    "studies": ("jobs.studies", "b60e5b3ecbf886ebb24faefdc5e9704d52dc73f8cfcb4234a44bd0069c94c869",
                ["du.rate", "du.slot_pairs", "du.score_gap"], 3),
    "aeb": ("jobs.aeb", "3013e17252ea5107b95bf94e11af7047e2f7333842c09f00b6037c83b51c61d3",
            ["seq_0001", "seq_0002"], 2),
    "aeb_screen": ("jobs.aeb_screen", "efd2a737a744929382eab83a3dc14cd97022651856a4736697661f9398b3cf0b", ["jobs_a"], 1),
}


@pytest.fixture()
def pinned(monkeypatch):
    """Code version pinned, bundle signature stubbed (every module that bound the walk by name), memo cleared."""
    # these bind run_signature by name when first imported: import them before the stub is in place
    import gtdebug_backend.explain.internals
    import gtdebug_backend.explain.signature  # noqa: F401
    stub = lambda run: {"run": run.key, "stub": 1}  # noqa: E731
    monkeypatch.setattr(PS.Producer, "code_version", lambda self: "CODE")
    monkeypatch.setattr(JC, "walk_run_signature", stub)
    monkeypatch.setattr(SR, "run_signature", stub)
    JC._sig_memo.clear()
    yield
    JC._sig_memo.clear()


def _specs(d: str) -> dict:
    store = Store(d)
    run = store.get("jobs_a")
    p = Params(dist_thr=2.0, score_thr=0.3)
    prof, none = PM.load_profile("default"), EX.parse_setting("none")
    studies = select(None, ["duplicates"], None)[:3]
    return {
        "summary": K.SummarySpec(run, p, 10),
        "tracks": K.TracksSpec(run, next(iter(run.seq_frames)), p),
        "signatures": K.SignaturesSpec(run, p, None, None),
        "fp_clusters": K.ClustersSpec(run, p, {"n": 5}, "sigkey", {"a": 1.0, "b": 0.5}, 0.4),
        "studies": K.StudiesSpec(run, p, None, studies, {"x": 1}, ResultCache()),
        "aeb": K.AebSpec(run, prof, none, [], None, "auto"),
        "aeb_screen": K.AebScreenSpec(store, ["jobs_a"], prof, none, [], "auto", "none"),
    }


def test_every_job_kind_keeps_its_content_key(pinned):
    specs = _specs(fixture_runs({"jobs_a": RUN_ARGS}))
    got = {k: (s.producer.name, s.key, [u.id for u in s.units][:4], len(s.units)) for k, s in specs.items()}
    assert got == {k: (v[0], v[1], v[2], v[3]) for k, v in GOLDEN.items()}


def test_the_default_chunk_size_is_unchanged():
    assert JC.CHUNK_FRAMES == 120 and K.CHUNK_FRAMES == 120 and JC.chunk_frames() == 120


def test_the_registry_lists_every_kind_once_and_loads_without_errors():
    kinds = registry.kinds()
    assert sorted(kinds) == sorted(GOLDEN)
    assert registry.errors() == {}
    assert all(cls.kind == name for name, cls in kinds.items())
    assert len({cls for cls in kinds.values()}) == len(kinds)


def test_the_old_kinds_names_still_resolve():
    assert K.SummarySpec is registry.kinds()["summary"] and K.AebSpec is registry.kinds()["aeb"]
    assert K.run_signature is JC.run_signature and K.frame_units is JC.frame_units
    with pytest.raises(AttributeError):
        K.NoSuchThing  # noqa: B018


def _reload(monkeypatch, tmp_path, *targets: str) -> None:
    """The job registry, unloaded, over one test plugin per target."""
    for i, t in enumerate(targets):
        (tmp_path / f"p{i}.toml").write_text(f'[plugin]\nid = "app.p{i}"\nkind = "application"\nversion = "1.0.0"\napi = ">=1"\n'
                                             f'description = "x"\n[provides]\njobs = ["{t}"]\n')
    reg = PluginRegistry(tmp_path, tmp_path / "none", list)
    monkeypatch.setattr(registry, "plugin_registry", lambda: reg)
    for name, empty in (("_loaded", False), ("_kinds", {}), ("_modules", []), ("_errors", {})):
        monkeypatch.setattr(registry, name, empty)


def test_a_repeated_kind_is_reported_and_the_first_provider_wins(monkeypatch, tmp_path):
    _reload(monkeypatch, tmp_path, "gtdebug_backend.aeb.job:JOB_KINDS", "gtdebug_backend.jobs.registry:kinds", "gtdebug_backend.aeb.job:JOB_KINDS")
    assert sorted(registry.kinds()) == ["aeb", "aeb_screen"]
    assert "already provided" in registry.errors()["gtdebug_backend.aeb.job"]
    assert "not a list" in registry.errors()["gtdebug_backend.jobs.registry"]


def test_a_kind_listed_twice_by_one_provider_is_reported(monkeypatch, tmp_path):
    from gtdebug_backend.aeb import job
    monkeypatch.setattr(job, "JOB_KINDS", [*job.JOB_KINDS, job.JOB_KINDS[0]])
    _reload(monkeypatch, tmp_path, "gtdebug_backend.aeb.job:JOB_KINDS")
    assert registry.kinds() == {} and "twice" in registry.errors()["gtdebug_backend.aeb.job"]


def test_a_broken_provider_is_skipped_and_reported(monkeypatch, tmp_path):
    _reload(monkeypatch, tmp_path, "gtdebug_backend.aeb.report:NO_SUCH", "gtdebug_backend.aeb.job:JOB_KINDS")
    assert sorted(registry.kinds()) == ["aeb", "aeb_screen"]
    assert list(registry.errors()) == ["gtdebug_backend.aeb.report"]
