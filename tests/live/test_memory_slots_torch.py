"""Switched-off slots on a stand-in head: never carried to the next frame, never in the place of a live box. Needs torch."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from gtdebug_live.head_replay import silence  # noqa: E402
from gtdebug_live.model_engine import LiveHooks  # noqa: E402

NEW, MEM = 8, 4     # slots: 2 radar, 6 learned, 4 memory


def picked(scores: list[float], dead: set[int], running: list[int] | None = None) -> list[int]:
    manager = NS(_num_tokens=MEM)
    kw = {"scores": torch.tensor([scores]), "selection_indices": None, "track_indices": torch.full((1, NEW + MEM), -1)}
    if running is not None:
        kw["track_indices"][0, running] = 1
        kw["selection_indices"] = torch.arange(MEM)[None]
    before = kw["scores"].clone()
    _, out = LiveHooks(None, {"disabled": dead}, num_slots=NEW + MEM)._memory_pre(manager, (), kw)
    assert torch.equal(kw["scores"], before)      # the input of the head is not touched
    sel = out["selection_indices"]
    return (sel if sel is not None else torch.topk(out["scores"], MEM).indices)[0].tolist()


SCORES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.15, 0.25, 0.35, 0.9, 0.8, 0.95]


def test_dead_slots_are_not_carried_and_the_best_come_first():
    assert picked(SCORES, {9, 10, 11}) == [5, 4, 3, 8]


def test_running_tracks_first_but_not_dead_ones():
    assert picked(SCORES, {10, 11}, running=[8, 11]) == [8, 9, 5, 4]


def test_a_dead_slot_takes_no_place_among_the_boxes():
    layers = (torch.zeros(1, 4, 2), torch.ones(1, 4, 2))
    out = silence(layers, [1, 3])
    assert isinstance(out, tuple) and layers[1].min() == 1
    assert out[1].sigmoid().amax(-1)[0].topk(2).indices.sort().values.tolist() == [0, 2]
