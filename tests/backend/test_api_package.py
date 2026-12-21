"""The L0 contracts package (decision 0013, cards P0.3 and P0.5): errors, capability tokens, Protocols, contract kit."""
from __future__ import annotations

import ast
import os
import sys
import threading

import helpers
import pytest
from gtdebug_backend import api, store
from gtdebug_backend.api import capabilities as CAP
from gtdebug_backend.api import errors as E
from gtdebug_backend.api.protocols import Warmer
from gtdebug_backend.api.testing import WarmerContract

API_DIR = os.path.join(helpers.BACKEND, "gtdebug_backend", "api")


def test_api_imports_only_the_stdlib_and_itself():
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for f in sorted(os.listdir(API_DIR)):
        if not f.endswith(".py"):
            continue
        with open(os.path.join(API_DIR, f), encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=f)
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                roots = {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                if n.level == 1:
                    continue  # within api
                assert n.level == 0, f"{f}: relative import out of api"
                roots = {(n.module or "").split(".")[0]}
            else:
                continue
            assert roots <= stdlib, f"{f}: imports {sorted(roots - stdlib)}"


def test_plugin_api_version_is_major_minor():
    v = api.PLUGIN_API_VERSION
    assert isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, int) and x >= 0 for x in v)


def test_store_reexports_the_same_error_classes():
    for name in ("StoreError", "NotFound", "BadRequest", "Forbidden", "SchemaError"):
        assert getattr(store, name) is getattr(E, name)


@pytest.mark.parametrize(("cls", "status", "code"), [
    (E.StoreError, 500, "internal_error"), (E.NotFound, 404, "not_found"), (E.BadRequest, 400, "bad_request"),
    (E.Forbidden, 403, "forbidden"), (E.SchemaError, 422, "schema_error")])
def test_error_status_codes_and_names_are_unchanged(cls, status, code):
    assert (cls.status, cls.code) == (status, code)
    assert issubclass(cls, E.StoreError)
    assert cls.__name__ in {"StoreError", "NotFound", "BadRequest", "Forbidden", "SchemaError"}


def test_schema_error_message_and_details():
    e = E.SchemaError("m.json", [f"p{i}" for i in range(25)])
    assert e.problems == e.details and len(e.problems) == 25
    assert "(+5 more)" in e.message and e.source == "m.json"


def test_kernel_raises_api_errors_that_the_store_catches():
    from gtdebug_backend.jobs import core as JC
    assert JC.StoreError is store.StoreError


# ------------------------------------------------------------------------------------------- capabilities


@pytest.fixture
def scratch_tokens():
    """Remove the tokens a test declares (the registry is process-wide)."""
    before = set(CAP.declared())
    yield
    with CAP._lock:
        for t in set(CAP._declared) - before:
            del CAP._declared[t]


def test_studies_declare_their_requirement_tokens():
    from gtdebug_backend.studies import REQUIREMENTS
    for token, desc in REQUIREMENTS.items():
        cap = CAP.get(token)
        assert cap is not None and cap.description == desc and cap.owner == "studies"


def test_declare_validates_and_is_idempotent(scratch_tokens):
    CAP.declare("zz_test_tok", "a test token", "t")
    CAP.declare("zz_test_tok", "a test token", "t")  # module re-import
    assert CAP.is_declared("zz_test_tok")
    with pytest.raises(ValueError, match="already declared"):
        CAP.declare("zz_test_tok", "another meaning", "other")
    for bad in ("", "Upper", "1x", "has-dash", "x" * 49, None):
        with pytest.raises(ValueError):
            CAP.declare(bad, "d", "t")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="description"):
        CAP.declare("zz_test_empty", "  ", "t")


def test_declare_many_is_all_or_nothing(scratch_tokens):
    with pytest.raises(ValueError):
        CAP.declare_many({"zz_ok_one": "fine", "Bad": "x"}, owner="t")
    assert not CAP.is_declared("zz_ok_one")


def test_declare_many_conflict_declares_none(scratch_tokens):
    CAP.declare("zz_taken", "one meaning", "a")
    with pytest.raises(ValueError, match="already declared"):
        CAP.declare_many({"zz_fresh": "new", "zz_taken": "other meaning"}, owner="b")
    assert not CAP.is_declared("zz_fresh")


def test_undeclared_keeps_order_without_duplicates(scratch_tokens):
    CAP.declare("zz_known", "known", "t")
    assert CAP.undeclared(["zz_b", "zz_known", "zz_a", "zz_b"]) == ["zz_b", "zz_a"]


def test_study_with_an_undeclared_requirement_is_rejected():
    from gtdebug_backend.studies import core as SC
    s = SC.Study(id="zz_contract_probe", title="t", category=SC.CATEGORY_IDS[0], description="d",
                 fn=lambda c, p: [], requires=("zz_nope",))
    with pytest.raises(ValueError, match="unknown requirement"):
        SC.register(s)
    assert "zz_contract_probe" not in SC.REGISTRY


def test_concurrent_declares_of_the_same_token_agree(scratch_tokens):
    errors: list[BaseException] = []

    def go() -> None:
        try:
            CAP.declare("zz_race", "same", "t")
        except BaseException as e:
            errors.append(e)

    ts = [threading.Thread(target=go) for _ in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == [] and CAP.is_declared("zz_race")


# ------------------------------------------------------------------------------------------- protocols + kit


class TestSensorsWarmIsAWarmer(WarmerContract):
    """The built-in warmer (P1.2 dispatches to it through the Warmer Protocol)."""

    def make(self):
        from gtdebug_backend.sensors import warm
        return warm


class _BlockingWarmer:
    def __init__(self):
        self.gate = threading.Event()

    def set_pressure(self, depth_cap=None, paused=False):
        if paused:
            self.gate.wait(5)

    def foreground_count(self):
        return 0


def test_the_kit_catches_a_blocking_warmer():
    w = _BlockingWarmer()

    class Probe(WarmerContract):
        def make(self):
            return w

        def cleanup(self, warmer):
            warmer.gate.set()

    with pytest.raises(AssertionError, match="blocked"):
        Probe().test_set_pressure_returns_promptly_in_every_state()


def test_the_kit_catches_a_non_conforming_object():
    class Probe(WarmerContract):
        def make(self):
            return object()

        def cleanup(self, warmer):
            pass

    assert not isinstance(object(), Warmer)
    with pytest.raises(AssertionError, match="lacks"):
        Probe().test_conforms_to_the_protocol()
