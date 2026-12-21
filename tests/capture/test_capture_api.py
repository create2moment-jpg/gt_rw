"""The capture interfaces: the reference integration implements them, interventions restore the model exactly."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from gtdebug_capture import api, api_testing
from gtdebug_capture import interventions as IV
from gtdebug_capture import radar_frames as RF
from gtdebug_capture import radar_point_filter as RPF
from gtdebug_capture import run_capture as rc
from gtdebug_capture.integ_ref.batch import ReferenceBatch
from gtdebug_capture.integ_ref.runtime import ReferenceRuntime
from gtdebug_capture.integ_ref.sources import LoomySource, SceneSource


def test_the_reference_integration_implements_the_interfaces():
    api_testing.check_implements(ReferenceRuntime(), api.ModelRuntime)
    api_testing.check_implements(ReferenceBatch(), api.BatchAdapter)
    for source in (LoomySource(), SceneSource()):
        api_testing.check_implements(source, api.DataSource)


class Vox:
    def __init__(self):
        setattr(self, RF.ATTR, 6)

    def mask(self, points):
        return points


@pytest.fixture
def model(monkeypatch):
    m = Vox()
    monkeypatch.setattr(RF, "find", lambda _m: [("enc.0", m)])
    return m


def test_radar_frames_restores_the_model(model):
    api_testing.check_intervention(IV.RadarFrames(3), model, lambda m: getattr(m, RF.ATTR))


@pytest.mark.parametrize("own", [False, True])
def test_the_point_filter_restores_the_model_also_when_the_method_was_replaced_before(model, monkeypatch, own):
    monkeypatch.setattr(RPF, "METHOD", "mask")
    monkeypatch.setattr(RPF, "column_map", lambda: {"rcs": 0})
    if own:
        model.mask = lambda points: points
    api_testing.check_intervention(IV.RadarPointFilter("rcs < -20"), model, lambda m: dict(vars(m)))


def test_the_loomy_source_yields_one_slot_per_batch_or_the_batched_slots(monkeypatch):
    monkeypatch.setattr(rc, "iterate_batches", lambda c, a: iter([("seq", 7, "B")]))
    monkeypatch.setattr(rc, "iterate_slots", lambda c, a: iter([("B2", [(0, "x", 1), (1, "y", 2)])]))
    assert list(LoomySource().batches(None, NS(batch=1))) == [("B", [(0, "seq", 7)])]
    assert list(LoomySource().batches(None, NS(batch=2))) == [("B2", [(0, "x", 1), (1, "y", 2)])]
