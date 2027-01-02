"""Training ledger (adapters/capture/gtdebug_capture/train_stats/ledger*.py, start_check.py): the calculations, the
callback on a small stand-in of head and loss, and the promise that the training is not changed.
Needs torch + Lightning; skipped where they are missing."""
from __future__ import annotations

import enum
import importlib
import itertools
import json
import multiprocessing
import os
import queue
import random
import sys
import time
from types import SimpleNamespace as NS
from typing import Any, NamedTuple

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
pytest.importorskip("torchvision")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "adapters", "capture"))

from gtdebug_capture.train_stats import ledger_math as M  # noqa: E402
from gtdebug_capture.train_stats import ledger_signal, start_check  # noqa: E402
from gtdebug_capture.train_stats.ledger import GtTrainingLedger  # noqa: E402
from gtdebug_capture.train_stats.ledger_data import Sampler, clean, data_seed, recording_of  # noqa: E402
from gtdebug_capture.train_stats.ledger_part import Batch, Detection  # noqa: E402
from gtdebug_capture.train_stats.ledger_signal import spread  # noqa: E402
from gtdebug_capture.train_stats.ledger_slices import Slices  # noqa: E402
from gtdebug_capture.train_stats.ledger_time import TimeCheck  # noqa: E402
from gtdebug_capture.train_stats.lightning import GtHeadRecorder  # noqa: E402

nn = torch.nn
T = torch.tensor
HASH_A, HASH_B = "a1" * 32, "b2" * 32
CLASS_WEIGHT, AVERAGE = 2.0, 1.5
Q, K, DT = 6, 3, 0.5


def closed(part: Any, batch: Any) -> tuple[Any, Any]:
    """What a part hands over for a batch; here it must have something."""
    got = part.close(batch)
    assert got is not None
    return got


def solve(uu: float, ur: float, rr: float, du: float, dr: float) -> tuple[float, float]:
    """[[uu, -ur], [-ur, rr]] . [lag, bias] = [-du, dr]  (the model of the contract: d = -lag u + bias r)."""
    det = uu * rr - ur * ur
    return (rr * -du + ur * dr) / det, (ur * -du + uu * dr) / det


# ---------------------------------------------------------------------------------------------------- calculations
def test_a_planted_lag_is_found_again_from_parked_and_moving_cars():
    g = torch.Generator().manual_seed(3)
    labels = torch.zeros(1, 40, 16)
    labels[0, :, :2] = (torch.rand(40, 2, generator=g) - 0.5) * 60
    labels[0, :20, 11:13] = (torch.rand(20, 2, generator=g) - 0.5) * 12          # the other 20 are parked
    pose = torch.eye(4)[None]
    pose[0, 0, 3] = -10.0 * DT                                                  # we drive 10 m/s forward
    u = labels[0, :, 11:13] + torch.tensor([-10.0, 0.0])
    r = labels[0, :, :2] / labels[0, :, :2].norm(dim=-1, keepdim=True)
    boxes = labels.clone()
    boxes[0, :, :2] += -0.2 * u + 0.4 * r                                        # 0.2 s behind, 0.4 m too far
    ones = torch.ones(1, 40, dtype=torch.bool)
    n, uu, ur, rr, du, dr = M.lag_sums(boxes, labels, ones, ones, (pose, T([[DT]])))[0].tolist()
    lag, bias = solve(uu, ur, rr, du, dr)
    assert n == 40 and lag == pytest.approx(0.2, abs=0.01) and bias == pytest.approx(0.4, abs=0.05)
    for ego, first in ((None, None), ((pose, T([[0.0]])), None), ((pose, T([[DT]])), T([True]))):
        assert float(M.lag_sums(boxes, labels, ones, ones, ego, first).abs().sum()) == 0


def test_found_needs_the_right_class_the_score_and_the_distance():
    targets = torch.zeros(1, 4, K)
    targets[0, torch.arange(4), 0] = 1
    logits = T([[[3.0, 0, 0], [0, 3.0, 0], [-3.0, -4, -4], [3.0, 0, 0]]])
    labels, boxes = torch.zeros(1, 4, 16), torch.zeros(1, 4, 16)
    boxes[0, :, 0] = T([1.0, 1.0, 1.0, 30.0])
    found, dist = M.found_and_distance(logits, boxes, targets, labels, targets.any(-1), K)
    assert (found.tolist(), dist.tolist()) == ([1], [23.0])                     # 30 m counts as 20


def test_the_frames_add_up_to_the_class_loss_of_the_real_loss():
    fl = pytest.importorskip("xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head_loss")  # needs the model project
    loss = fl.FusionHeadLoss(class_loss_weight=CLASS_WEIGHT)
    g = torch.Generator().manual_seed(0)
    logits, boxes = torch.randn(2, 3, 5, 4, generator=g), torch.randn(2, 3, 5, 22, generator=g)
    targets = torch.zeros(2, 3, 5, 4)
    targets[:, 0, :2, 1], targets[:, 2, 0, 0] = 1, 1                            # the middle frame has no label
    labels, ignore = torch.zeros(2, 3, 5, 16), torch.rand(2, 3, 5, generator=g) > 0.3
    weights, mask = T([0.5, 1.0, 2.0]), T([True, True, False])
    got = loss._compute_losses(logits, boxes, targets, labels, motion_masks=torch.zeros(2, 3, 5, dtype=torch.bool),
                               class_average_factor=AVERAGE, ignore_mask=ignore, batch_mask=mask, sample_weights=weights)
    s = M.class_sums(logits[-1], targets[-1], ignore[-1], loss._sigmoid_focal_loss_alpha, loss._sigmoid_focal_loss_gamma)
    w = weights * mask
    want = CLASS_WEIGHT * (w * (s["matched"] + s["background"])).sum() / (AVERAGE * max(float((w * s["n"]).sum()), 1.0))
    assert float(want) == pytest.approx(float(got[0][-1]), rel=1e-5)


def test_frames_given_as_layers_give_the_box_loss_of_each_frame_alone():
    fl = pytest.importorskip("xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head_loss")  # needs the model project
    loss = fl.FusionHeadLoss()
    g = torch.Generator().manual_seed(1)
    logits, boxes = torch.randn(3, 5, 4, generator=g), torch.randn(3, 5, 22, generator=g)
    targets, labels = torch.zeros(3, 5, 4), torch.randn(3, 5, 16, generator=g)
    targets[0, :3, 1], targets[2, 0, 0] = 1, 1                                  # the middle frame has no label
    labels[..., 8:11] = torch.randint(0, 4, (3, 5, 3), generator=g).float()     # vehicle lights: a class or no label
    motion, ignore = targets.any(-1), torch.ones(3, 5, dtype=torch.bool)
    together = loss._compute_losses(*(t.unsqueeze(1) for t in (logits, boxes, targets, labels)),
                                    motion_masks=motion.unsqueeze(1), ignore_mask=ignore.unsqueeze(1))[1]
    for i in range(3):
        alone = loss._compute_losses(*(t[None, i:i + 1] for t in (logits, boxes, targets, labels)),
                                     motion_masks=motion[None, i:i + 1], ignore_mask=ignore[None, i:i + 1])[1]
        assert float(together[i]) == pytest.approx(float(alone[0]), rel=1e-6)


def test_a_recording_keeps_its_hash_and_never_its_id():
    assert recording_of(f"{HASH_A}_rec-2031_secret") == (HASH_A[:12], HASH_A)
    short, full = recording_of("someones_car_17")
    assert full is None and "someone" not in short


# ---------------------------------------------------------------------------------------------------- a small stand-in
class Meta(NamedTuple):
    sequence_name: list
    frame_idx: Any
    first_frame_in_sequence: Any
    timestamp_ns: Any = None


HASH_C = "c3" * 32
STEP_NS = int(DT * 1e9)


class Frames(torch.utils.data.Dataset):
    """Batch i: two frames. The second has no label in the third batch and is left out in the fourth.

    Planted faults (batch numbers count from 0): ``gap_at`` one time step twice as long; ``switch_at`` from here on the
    second batch slot holds another recording, without a fresh start; ``lidar_off`` the training switches the lidar of the
    first slot off (its map is then a constant, as after the embedder); ``lidar_empty`` that map is a constant without
    the switch; ``lidar_weak`` the map of the second slot is 100 times weaker; ``camera_empty`` the second camera of the
    first slot is a constant."""

    def __init__(self, n: int = 20, gap_at: int = -1, switch_at: int = -1, lidar_off: int = -1, lidar_weak: int = -1,
                 lidar_empty: int = -1, camera_empty: int = -1) -> None:
        self.n, self.gap_at, self.switch_at, self.lidar_off, self.lidar_weak = n, gap_at, switch_at, lidar_off, lidar_weak
        self.lidar_empty, self.camera_empty = lidar_empty, camera_empty

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        g = torch.Generator().manual_seed(100 + i)
        labels = torch.zeros(2, 3, 16)
        labels[..., :2], labels[..., 11:13] = (torch.rand(2, 3, 2, generator=g) - 0.5) * 3, 3.0
        valid = torch.ones(2, 3, dtype=torch.bool)
        valid[1] = i != 2
        second = f"{HASH_C}_rec_secret_3" if 0 <= self.switch_at <= i else f"{HASH_B}_rec_secret_2"
        gap = int(0 <= self.gap_at <= i)
        meta = Meta([f"{HASH_A}_rec_secret_1", second], T([i, i + 50]), T([i == 0, i == 0], dtype=torch.int8),
                    torch.full((2,), 1_700_000_000_000_000_000 + (i + gap) * STEP_NS))
        maps = {name: torch.randn(2, 3, 8, 8, generator=g) for name in ("camera", "radar", "lidar")}
        second_camera = maps["camera"] * 2
        if i == self.camera_empty:
            second_camera[0] = 0.3
        off = torch.zeros(2, 1, 1, 1, dtype=torch.bool)
        off[0] = i == self.lidar_off
        if i in (self.lidar_off, self.lidar_empty):
            maps["lidar"][0] = 0.7
        if i == self.lidar_weak:
            maps["lidar"][1] *= 0.01
        return {"frame_meta": {"valid": True, "data": meta}, "x": torch.randn(2, Q, 4, generator=g), "labels": labels,
                "cls": torch.randint(0, K, (2, 3), generator=g), "valid": valid,
                "mask": T([True, i != 3]), "weights": T([1.0, 0.5]),
                "maps": maps, "camera2": second_camera, "off": off if off.any() else None, "dt": DT * (2 if i == self.gap_at else 1)}


class ModalityDropout(nn.Module):
    def forward(self, lidar: Any) -> tuple:
        return None, None, lidar


class FusionHead(nn.Module):
    _num_parent_classes = K

    def __init__(self) -> None:
        super().__init__()
        self._transformer_decoder = Decoder()
        self.c, self.b = nn.Linear(4, K), nn.Linear(4, 16)

    def forward(self, inputs: Any) -> tuple:
        queries = self._transformer_decoder(inputs.x)[0]
        return [self.c(q).nan_to_num() for q in queries], [self.b(q).nan_to_num() for q in queries]


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 4)

    def forward(self, x: Any) -> tuple:
        first = torch.tanh(self.a(x))
        return (first, torch.tanh(self.b(first))), None, None


class FusionHeadLoss(nn.Module):
    """Stand-in with the signature and the normalization of the real ``_compute_losses``."""

    _sigmoid_focal_loss_alpha, _sigmoid_focal_loss_gamma, _predict_subclasses = 0.25, 2.0, False

    def _compute_losses(self, class_preds, bbox_preds, class_targets, bbox_targets, motion_masks, class_average_factor=1.0,
                        ignore_mask=None, batch_mask=None, sample_weights=None, camera_models=None):
        sigmoid_focal_loss = importlib.import_module("torchvision.ops").sigmoid_focal_loss
        if batch_mask is not None:
            class_preds, class_targets, bbox_preds, bbox_targets = (t[:, batch_mask] for t in (class_preds, class_targets, bbox_preds, bbox_targets))
            ignore_mask = None if ignore_mask is None else ignore_mask[:, batch_mask]
            sample_weights = None if sample_weights is None else sample_weights[batch_mask]
        b = class_preds.shape[1]
        w = (torch.ones(b) if sample_weights is None else sample_weights).view(1, b, 1)
        matched = (class_targets > 0).any(-1)
        count = (matched * w).sum((1, 2)).clamp(min=1.0)
        cls = sigmoid_focal_loss(class_preds, class_targets, alpha=0.25, gamma=2.0)
        if ignore_mask is not None:
            cls = cls * (ignore_mask | matched).unsqueeze(-1)
        cls = CLASS_WEIGHT * (cls.sum((2, 3)) * w[..., 0]).sum(1) / (class_average_factor * count)
        box = ((bbox_preds[..., :3] - bbox_targets[..., :3]).abs().sum(-1) * matched * w).sum((1, 2)) / count
        return cls.nan_to_num(), box.nan_to_num(), box * 0

    def forward(self, logits: list, boxes: list, batch: dict) -> Any:
        stacked, found = torch.stack(logits), torch.stack(boxes)
        targets, labels = torch.zeros_like(stacked), torch.zeros(*found.shape[:3], 16)
        for b in range(2):
            n = int(batch["valid"][b].sum())
            targets[:, b, torch.arange(n), batch["cls"][b, :n]] = 1
            labels[:, b, :n] = batch["labels"][b, :n]
        ignore = torch.ones(stacked.shape[:3], dtype=torch.bool)
        ignore[:, :, -1] = False
        motion = (targets > 0).any(-1)
        cls, box, _ = self._compute_losses(stacked, found, targets, labels, motion_masks=motion, class_average_factor=AVERAGE,
                                           ignore_mask=ignore, batch_mask=batch["mask"], sample_weights=batch["weights"])
        self._compute_losses(stacked[:, :1], found[:, :1], targets[:, :1], labels[:, :1], motion_masks=motion[:, :1], ignore_mask=None)
        return cls.sum() + box.sum(), cls[-1].detach(), box[-1].detach()


class Net(pl.LightningModule):
    def __init__(self, auto: bool = True, nan_batch: int | None = None) -> None:
        super().__init__()
        self.head, self.loss, self.automatic_optimization = FusionHead(), FusionHeadLoss(), auto
        self.dropout = ModalityDropout()
        self.nan_batch, self._sequence_index, self.logged = nan_batch, torch.zeros(2, dtype=torch.long), []
        self._config = NS(seed=11, lr_scheduler_config=NS(learning_rate=1e-2))

    def configure_optimizers(self) -> Any:
        opt = torch.optim.AdamW(self.parameters(), lr=1e-2)
        plan = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=100)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": plan, "interval": "step"}}

    def training_step(self, batch: Any, i: int) -> Any:
        x = batch["x"] * (float("nan") if i == self.nan_batch else 1.0)
        pose = torch.eye(4).repeat(2, 1, 1)
        pose[:, 0, 3] = -2.0
        motion = NS(relative_ego_poses=pose, relative_ego_pose_timestamps_s=torch.full((2, 1), batch["dt"]))
        maps = batch["maps"]
        self.dropout(batch["off"])
        sensors = NS(camera_inputs=[NS(features=[maps["camera"]]), NS(features=[batch["camera2"]])],
                     radar_input=NS(features=[maps["radar"]]), lidar_input=NS(features=[maps["lidar"]]))
        logits, boxes = self.head(NS(x=x, rel_odometry=motion, cross_attn_input=sensors))
        self._sequence_index += 1
        loss, cls, box = self.loss(logits, boxes, batch)
        self.logged.append((float(cls), float(box)))
        if not self.automatic_optimization:
            o = self.optimizers()
            o.zero_grad()
            self.manual_backward(loss)
            o.step()
        return {"loss": loss}


def train(net: Any, callbacks: list, steps: int = 8, data: Any = None, seed: int = 1, **kw: Any) -> dict:
    pl.seed_everything(seed)
    for p in net.parameters():
        nn.init.normal_(p, 0.1, 0.3)
    t = pl.Trainer(max_steps=steps, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
                   enable_model_summary=False, callbacks=callbacks, **kw)
    t.fit(net, torch.utils.data.DataLoader(Frames() if data is None else data, batch_size=None))
    return {k: v.clone() for k, v in net.state_dict().items()}


def read(path: Any) -> tuple[dict, dict, list]:
    return (json.loads((path / "start.json").read_text()), json.loads((path / "recordings.json").read_text()),
            [json.loads(x) for x in (path / "steps.jsonl").read_text().splitlines()])


@pytest.mark.parametrize("auto", [True, False])
def test_the_weights_are_the_same_with_the_ledger_and_the_recorder_beside_it(tmp_path, auto):
    kw: dict[str, Any] = {"gradient_clip_val": 0.5} if auto else {}
    plain = train(Net(auto), [], **kw)
    alone = train(Net(auto), [GtTrainingLedger(str(tmp_path / "a"), flush=3)], **kw)
    both = train(Net(auto), [GtHeadRecorder(str(tmp_path / "r"), every=2), GtTrainingLedger(str(tmp_path / "b"), flush=3)], **kw)
    assert all(torch.equal(plain[k], alone[k]) and torch.equal(plain[k], both[k]) for k in plain)
    assert "_compute_losses" not in Net().loss.__dict__
    assert read(tmp_path / "b")[0]["status"] == "finished" and len(read(tmp_path / "b")[2]) == 8


def test_each_batch_is_written_and_the_class_loss_of_the_frames_adds_up(tmp_path):
    net = Net()
    train(net, [GtTrainingLedger(str(tmp_path / "l"), config="some_config", flush=3)], gradient_clip_val=0.5)
    start, recordings, rows = read(tmp_path / "l")
    assert "_compute_losses" not in net.loss.__dict__                                    # the wrapper is gone
    assert (start["schema"], start["status"], start["batches"], start["steps"]) == ("gtdebug.train_ledger", "finished", 8, 8)
    assert (start["settings"]["seed"], start["settings"]["config"], start["settings"]["clip"]) == (11, "some_config", 0.5)
    assert (start["settings"]["warmup_steps"], start["settings"]["planned_steps"], start["settings"]["time_limit"]) == (100, 8, False)
    assert (start["settings"]["epoch_steps"], start["settings"]["epoch_batches"]) == (20, 20)
    assert recordings == {HASH_A[:12]: {"hash": HASH_A, "kind": "unknown"}, HASH_B[:12]: {"hash": HASH_B, "kind": "unknown"}}
    assert all("rec_secret" not in (tmp_path / "l" / n).read_text() for n in os.listdir(tmp_path / "l"))
    for row, (cls, box) in zip(rows, net.logged, strict=True):
        assert (row["cls"], row["box"]) == (pytest.approx(cls), pytest.approx(box))
        weights = [1.0, 0.5]
        w = [weights[i] * f[3] for i, f in enumerate(row["f"])]
        total = sum(wi * (f[5] + f[6]) for wi, f in zip(w, row["f"], strict=True))
        labels = sum(wi * f[4] for wi, f in zip(w, row["f"], strict=True))
        assert CLASS_WEIGHT * total / (AVERAGE * max(labels, 1.0)) == pytest.approx(row["cls"], rel=1e-5)
        assert row["grad"] > 0 and row["clip"] <= 1 and row["bad"] == 0 and row["zero"] == 0 and row["lr"] > 0
    assert [f[:5] for f in rows[1]["f"]] == [[HASH_A[:12], 1, 2, 1, 3], [HASH_B[:12], 51, 2, 1, 3]]
    assert rows[2]["f"][1][4] == 0 and rows[2]["f"][1][8] is None                        # no label: no box loss
    assert rows[3]["f"][1][3] == 0                                                       # left out by the batch mask
    assert rows[0]["f"][0][11] == 0 and rows[1]["f"][0][11] > 0                          # no lag on the first frame
    assert rows[0]["wait"] is None and rows[1]["wait"] >= 0


def test_a_broken_value_is_counted_and_batches_without_an_update_have_no_gradient(tmp_path):
    train(Net(nan_batch=2), [GtTrainingLedger(str(tmp_path / "l"))], steps=4, accumulate_grad_batches=2)
    rows = read(tmp_path / "l")[2]
    settings = read(tmp_path / "l")[0]["settings"]
    assert settings["epoch_batches"] == 2 * settings["epoch_steps"]
    assert [r["grad"] is None for r in rows[:2]] == [True, False]
    assert rows[2]["bad_out"] > 0 and rows[0]["bad_out"] == 0 and rows[3]["bad"] > 0


def test_a_broken_gradient_is_seen_before_the_training_removes_it(tmp_path):
    class Guarded(Net):
        _num_nan_gradients = 0

        def on_after_backward(self):
            for p in self.parameters():
                if p.grad is not None and not p.grad.isfinite().all():
                    p.grad = None
    train(Guarded(nan_batch=1), [GtTrainingLedger(str(tmp_path / "l"))], steps=3)
    assert [r["bad"] > 0 for r in read(tmp_path / "l")[2]] == [False, True, False]


def test_a_broken_ledger_says_why_and_changes_nothing(tmp_path, monkeypatch, capsys):
    plain = train(Net(), [])
    monkeypatch.setattr(M, "class_sums", lambda *a, **k: 1 / 0)
    net = Net()
    seen = train(net, [GtTrainingLedger(str(tmp_path / "l"))])
    assert all(torch.equal(plain[k], seen[k]) for k in plain) and "_compute_losses" not in net.loss.__dict__
    start = json.loads((tmp_path / "l" / "start.json").read_text())
    assert start["status"] == "ledger stopped" and "ZeroDivision" in start["problems"][0]
    before = (tmp_path / "l" / "start.json").read_text()
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"))], steps=2)                       # the folder exists: nothing mixed
    assert "stopped, the training goes on" in capsys.readouterr().out
    assert (tmp_path / "l" / "start.json").read_text() == before


def test_a_training_that_raises_keeps_its_last_batch(tmp_path):
    class Dies(Net):
        def training_step(self, batch, i):
            if i == 2:
                raise ValueError("no")
            return super().training_step(batch, i)
    with pytest.raises(ValueError):
        train(Dies(), [GtTrainingLedger(str(tmp_path / "l"))])
    start, _, rows = read(tmp_path / "l")
    assert start["status"] == "training stopped" and [r["b"] for r in rows] == [1, 2, 3] and rows[2]["f"] == []


def test_a_clock_limit_is_told_apart_and_the_plan_comes_from_the_epochs(tmp_path, monkeypatch):
    monkeypatch.setattr(pl.Trainer, "interrupted", property(lambda self: True))     # what a signal leaves behind
    pl.seed_everything(1)
    t = pl.Trainer(max_epochs=2, max_time="00:01:00:00", accelerator="cpu", logger=False, enable_checkpointing=False,
                   enable_progress_bar=False, enable_model_summary=False, callbacks=[GtTrainingLedger(str(tmp_path / "l"))])
    t.fit(Net(), torch.utils.data.DataLoader(Frames(4), batch_size=None))
    start = read(tmp_path / "l")[0]
    assert (start["settings"]["time_limit"], start["settings"]["planned_steps"], start["settings"]["epoch_steps"]) == (True, 8, 4)
    assert start["status"] == "training stopped"


# ---------------------------------------------------------------------------------------------------- start check
def test_the_checkpoint_comparison_counts_by_part(monkeypatch):
    net = Net()
    state = {k: v.clone() for k, v in net.state_dict().items()}
    del state["head.c.weight"], state["head.c.bias"]
    state["head.b.weight"] = state["head.b.weight"][:2]
    state["head._transformer_decoder.a.bias"] += 1
    monkeypatch.setattr(start_check, "load_checkpoint", lambda path: state)
    got = start_check.weights(net, "x.ckpt", head_path="head")
    p = got["parts"]["other parts of the head"]
    assert got["compared"] and (p["missing"], p["shape"], p["changed"]) == (4 * K + K, 64, 4)
    assert p["same"] == p["weights"] - p["missing"] - p["shape"] - p["changed"]
    assert start_check.weights(net, "", head_path="head")["compared"] is False
    monkeypatch.setattr(start_check, "load_checkpoint", lambda path: 1 / 0)
    assert "ZeroDivision" in start_check.weights(net, "x.ckpt", head_path="head")["why"]


def test_warmup_is_read_from_the_plan_of_the_learning_rate():
    opt = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=1.0)
    rise = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=5)
    fall = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1, total_iters=9)
    both = torch.optim.lr_scheduler.SequentialLR(opt, [rise, fall], milestones=[5])
    assert [start_check.warmup_steps(s) for s in (rise, fall, both, None)] == [5, 0, 5, None]
    assert start_check.warmup_steps(NS(warmup_steps=5000)) == start_check.warmup_steps(NS(_warmup_steps=5000)) == 5000
    assert start_check.warmup_steps(torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)) == 0
    assert start_check.warmup_steps(torch.optim.lr_scheduler.StepLR(opt, 10)) is None          # unknown is not zero


class Table(dict):
    """As much of a dataframe as the sampler lookup uses (pandas is not in every torch environment)."""

    def __len__(self):
        return len(self["split_hash"])

    def __getitem__(self, key):
        if isinstance(key, str):
            return Column(super().__getitem__(key))
        return Table({k: [v for v, keep in zip(super(Table, self).__getitem__(k), key, strict=True) if keep] for k in self})


class Column(list):
    def isin(self, values):
        return [v in values for v in self]

    @property
    def iloc(self):
        return self


def test_kinds_come_from_the_filter_of_a_sampler_or_from_the_intervals():
    label = [{"task": "dyo", "task_info": "auto"}, {"task": "other", "task_info": "manual"}]
    frame = Table(split_hash=[HASH_A, HASH_B], intervals=[label, None])
    cfg = NS(weight=0.9, legacy_task_id="t", recording_filter_function_name="filter_recordings_for_training")
    manual = NS(weight=0.1, legacy_task_id="t", recording_filter_function_name="filter_recordings_for_manual_labels_only")
    generator = NS(_current_recording_iterators={"auto": (cfg, frame), "manual": (manual, frame[[False, False]])}, _task_id_to_name_mapping={"t": "dyo"})
    assert Sampler.planned(generator) == {"auto": {"planned": 0.9, "recordings": 2}, "manual": {"planned": 0.1, "recordings": 0}}
    assert Sampler.kinds(generator, [HASH_A, HASH_B, "c3" * 32]) == {HASH_A: "auto", HASH_B: "unknown", "c3" * 32: "unknown"}
    generator._current_recording_iterators["manual"] = (manual, frame[[False, True]])
    assert Sampler.kinds(generator, [HASH_B, HASH_A]) == {HASH_B: "manual", HASH_A: "auto"}


def test_the_running_copy_of_the_generator_is_read_also_behind_a_wrapper():
    own = NS(_current_recording_iterators=None)                    # what the dataset itself holds: never filled
    dataset = NS(_frame_generator=own, _current_iter=None)
    sampler = Sampler(NS(datamodule=NS(train_dataset=NS(_iterable=dataset))))
    assert sampler.running() is None
    first, second = NS(_current_recording_iterators={"a": 1}), NS(_current_recording_iterators={"a": 2})
    dataset._current_iter = NS(_frame_generator=first)
    assert sampler.running() is first
    dataset._current_iter = NS(_frame_generator=second)            # the next epoch has a new iterator
    assert sampler.running() is second
    assert Sampler(NS()).running() is None


def test_the_real_loader_gives_its_generator_copy(monkeypatch):
    """The project's ``__iter__`` and generator; only the data behind them is a stand-in (needs the model project)."""
    g = pytest.importorskip("xtorch_extensions.datasets.loomy.generator")
    d = pytest.importorskip("xtorch_extensions.datasets.loomy.dataset")
    cfg = NS(weight=1.0, legacy_task_id="t", recording_filter_function_name="filter_recordings_for_manual_labels_only")

    class Data(g.LoomyGenerator):
        def _load_recordings_metadata_df(self):
            self._recording_type = "stand-in"
            return Table(split_hash=[HASH_A])

        def _get_recordings_per_iterator(self, dataframe):
            return {"manual": (cfg, dataframe)}

        def _create_dataset_accessor(self):
            return None

        def _create_recording_frame_iterables(self, *a):
            return {}                                              # no frames: iterate ends after choosing

    class Iterator:
        def __init__(self, frame_generator, **_):
            self._frame_generator = frame_generator

        def first_frame(self):
            with pytest.raises(StopIteration):
                self._frame_generator.get_next_frame()

        def __next__(self):
            raise StopIteration

        def teardown(self):
            pass

    monkeypatch.setattr(d, "LoomyIterator", Iterator)
    Data.__abstractmethods__ = frozenset()
    generator = Data.__new__(Data)
    generator.__dict__.update(_iteration_started=False, _current_recording_iterators=None, _metadata_logged=True,
                              _seeding_mode=None, _counter=0, _current_recording_frame_iterables=None)
    dataset = d.LoomyIterableDataset.__new__(d.LoomyIterableDataset)
    dataset.__dict__.update(_frame_generator=generator, _current_iter=None, _num_workers=1, _batch_size=1, collate_fn=None,
                            _local_rank=0, _transfer_to_gpu=False, _debug_mode=False)
    sampler = Sampler(NS(datamodule=NS(train_dataset=dataset)))
    for _epoch in range(2):
        running = iter(dataset)
        assert running._frame_generator is not generator and sampler.running() is None
        running.first_frame()
        found = sampler.running()
        assert found is running._frame_generator and generator._current_recording_iterators is None
        assert sampler.kinds(found, [HASH_A]) == {HASH_A: "manual"}


def test_the_kinds_are_looked_for_again_until_the_sampler_runs(tmp_path):
    cfg = NS(weight=1.0, legacy_task_id="t", recording_filter_function_name="filter_recordings_for_auto_labels_only")
    running = NS(_current_recording_iterators={"auto": (cfg, Table(split_hash=[HASH_A, HASH_B]))})
    dataset = NS(_current_iter=None, _frame_generator=NS(_current_recording_iterators=None))

    class Late(Net):
        def training_step(self, batch, i):
            if i == 3:
                dataset._current_iter = NS(_frame_generator=running)
            return super().training_step(batch, i)

    class Ledger(GtTrainingLedger):
        def _sampled(self, trainer):
            super()._sampled(NS(datamodule=NS(train_dataset=dataset)))
    train(Late(), [Ledger(str(tmp_path / "l"))], steps=6)
    start, recordings, _ = read(tmp_path / "l")
    assert start["problems"] == [] and start["kinds"] == {"auto": {"planned": 1.0, "recordings": 2}}
    assert {r["kind"] for r in recordings.values()} == {"auto"}


def test_a_message_keeps_no_folder_and_no_recording_name():
    words = clean(r"cannot open 'C:\Users\Jane Doe\data\car7_2024\x.ckpt' nor /mnt/share/rec_0815/frames, see "
                  f"https://user:pw@host.example/a/b/run.log?sig=abc and D:/d/rec_0815.mf4 for {HASH_A}_rec_secret (KeyError: rec_secret)",
                  names={"rec_secret"})
    assert words == (f"cannot open 'x.ckpt' nor <path>, see run.log and <path>.mf4 for {HASH_A} (KeyError: <recording>)")
    assert clean(r"\\server\share\me\a.py failed") == "a.py failed"


def test_an_error_that_stops_the_ledger_is_written_without_paths(tmp_path, monkeypatch, capsys):
    def fails(*a, **k):
        raise OSError("no such file: /home/someone/drive_17/labels.json")
    monkeypatch.setattr(M, "class_sums", fails)
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"))], steps=2)
    said = capsys.readouterr().out + (tmp_path / "l" / "start.json").read_text()
    assert "labels.json" in said and "drive_17" not in said and "/home" not in said


def test_the_wait_leaves_out_what_other_callbacks_do_after_a_batch(tmp_path):
    class Saves(pl.Callback):
        def on_train_batch_end(self, *a):
            time.sleep(0.2)                                        # as a checkpoint would
    net = Net()
    train(net, [GtTrainingLedger(str(tmp_path / "l")), Saves()], steps=3)
    rows = read(tmp_path / "l")[2]
    assert rows[0]["wait"] is None and all(r["wait"] < 0.15 and r["time"] < 0.15 for r in rows[1:])
    assert "on_train_batch_end" not in net.__dict__


def test_with_a_loss_scaler_broken_gradients_are_unknown_not_zero(tmp_path):
    class Scaled(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            trainer.precision_plugin.scaler = torch.amp.GradScaler("cpu")     # 16-mixed; on a CPU Lightning gives bf16
    train(Net(), [Scaled(), GtTrainingLedger(str(tmp_path / "l"))], steps=2, precision="bf16-mixed")
    rows = read(tmp_path / "l")[2]
    assert [(r["grad"], r["clip"], r["bad"]) for r in rows] == [(None, None, None)] * 2


# ---------------------------------------------------------------------------------------------------- parts (HR-5)
def frames_of(rows: list) -> list[tuple]:
    """(batch, recording, frame entry, what the parts added)."""
    return [(r["b"], f[0], f, f[17] if len(f) > 17 else {}) for r in rows for f in r["f"]]


def judged(rows: list) -> dict:
    """The rows as the workbench judges them."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "backend"))
    checks = pytest.importorskip("gtdebug_backend.headstats.frames_check")
    frames, numbers = checks.Frames(), {}
    for batch, rid, f, extra in frames_of(rows):
        frames.add(batch, numbers.setdefault(rid, len(numbers)), "manual", f[1], f[2], extra)
    return frames.finish({n: (rid, "") for rid, n in numbers.items()})


def own_problems(start: dict) -> list[str]:
    """Without the one every stand-in training has: it has no sampler to read the kinds from."""
    return [p for p in start["problems"] if not p.startswith("kinds of the recordings")]


def slices_of(path: Any) -> list[dict]:
    return [json.loads(x) for x in (path / "slices.jsonl").read_text().splitlines()]


def test_the_cells_add_up_to_the_frames(tmp_path):
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"), flush=3)])
    start, _, rows = read(tmp_path / "l")
    lines = slices_of(tmp_path / "l")
    assert start["extras"] == ["slices", "time", "signal", "print"] and own_problems(start) == []
    assert start["classes"] == ["class 0", "class 1", "class 2"] and start["bins"] == {"range": [30, 60, 100], "length": [1.5, 6.0]}
    assert [(x["b0"], x["b1"]) for x in lines] == [(1, 1), (2, 4), (5, 7), (8, 8)]
    cells = [c for x in lines for part in x["kinds"].values() for c in part["c"]]
    entries = [f for _, _, f, _ in frames_of(rows) if f[3]]
    for at, column in ((3, 4), (5, 9), (6, 10)):                               # labels, found, distance
        assert sum(c[at] for c in cells) == pytest.approx(sum(f[column] for f in entries), rel=1e-6)
    assert sum(c[4] for c in cells) == pytest.approx(sum(f[5] for f in entries), rel=1e-9)
    assert all(c[7] >= 1 for c in cells) and list(lines[0]["kinds"]) == ["unknown"]
    assert all(sum(extra["nc"]) == (f[4] if f[3] else 0) and extra["ign"] <= 1 for _, _, f, extra in frames_of(rows))
    assert all("rec_secret" not in (tmp_path / "l" / n).read_text() for n in os.listdir(tmp_path / "l"))


def test_a_class_moved_by_3_m_lowers_only_its_own_cells(tmp_path):
    def found(shift: float, name: str) -> dict:
        labels = torch.zeros(1, 6, 16)
        labels[0, :, 0] = T([10.0, 45.0, 10.0, 45.0, 80.0, 120.0])             # near, far and very far
        labels[0, :, 3] = T([4.0, 4.0, 8.0, 8.0, 1.0, 4.0]).log()
        targets = torch.zeros(1, 6, K)
        targets[0, torch.arange(6), T([0, 0, 1, 1, 2, 2])] = 1
        boxes = labels.clone()
        boxes[0, 2:4, 1] += shift                                              # only class 1
        logits = targets * 8 - 4
        matched = targets.any(-1)
        hit, dist = M.found_per_query(logits, boxes, targets, labels, matched, K)
        part = Slices()
        part.detection(Detection(logits, boxes, targets, labels, K, torch.ones(1, 6), matched, ~matched, hit, dist, T([True])))
        rows, host = closed(part, Batch(None, ["a"], ["a"], None, "cpu"))
        part.decode(rows, host, ["a"])
        os.makedirs(tmp_path / name)
        part.flush(1, 1, lambda rid: "manual", str(tmp_path / name))
        return {tuple(c[:3]): (c[3], c[5]) for c in slices_of(tmp_path / name)[0]["kinds"]["manual"]["c"]}

    good, moved = found(0.0, "a"), found(3.0, "b")
    assert good == {(0, 0, 1): (1, 1), (0, 1, 1): (1, 1), (1, 0, 2): (1, 1), (1, 1, 2): (1, 1), (2, 2, 0): (1, 1), (2, 3, 1): (1, 1)}
    assert {k: v for k, v in moved.items() if v != good[k]} == {(1, 0, 2): (1, 0), (1, 1, 2): (1, 0)}


def test_false_boxes_leave_out_what_the_ignore_mask_covers(tmp_path):
    targets = torch.zeros(1, 3, K)
    targets[0, 0, 0] = 1
    logits = torch.full((1, 3, K), 3.0)
    matched, none = targets.any(-1), torch.zeros(1, 3, dtype=torch.bool)
    part = Slices()
    part.detection(Detection(logits, torch.zeros(1, 3, 16), targets, torch.zeros(1, 3, 16), K, torch.zeros(1, 3), matched,
                             T([[False, True, False]]), none, torch.zeros(1, 3), T([True])))
    rows, host = closed(part, Batch(None, ["a"], ["a"], None, "cpu"))
    assert part.decode(rows, host, ["a"]) == [{"nc": [1, 0, 0], "ign": 1}]
    part.flush(1, 1, lambda rid: "auto", str(tmp_path))
    assert slices_of(tmp_path)[0]["kinds"]["auto"]["fb"] == [[0, 0, 1]]


def test_channel_names_come_from_the_label_classes_of_the_loss():
    class Labels(enum.IntEnum):
        LABEL, PASSENGER_CAR, PEDESTRIAN, BUS = range(4)
        label_offset = classmethod(lambda cls: 1)
        num_parent_classes = classmethod(lambda cls: 2)
        num_valid_classes = classmethod(lambda cls: 3)

    assert Slices(Labels)._names(3) == ["passenger car", "pedestrian", "bus"]
    assert Slices(Labels)._names(2) == ["passenger car", "pedestrian"]
    assert Slices(Labels)._names(5) == [f"class {i}" for i in range(5)]


def test_the_motion_and_the_time_of_each_frame(tmp_path):
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"), flush=3)])
    rows = read(tmp_path / "l")[2]
    first, later = rows[0]["f"][0][17], rows[3]["f"][1][17]
    assert (first["ts"], first["ff"], first["sw"]) == (None, 1, 0)
    assert (later["dt"], later["em"], later["ed"], later["ts"], later["ff"], later["sw"]) == (DT, 2.0, 0.0, DT, 0, 0)
    time_ = judged(rows)["time"]
    assert time_["frames"] == 16 and [time_[k] for k in ("bad_step", "mismatch", "too_fast", "no_reset")] == [0, 0, 0, 0]


def test_a_doubled_time_step_and_a_recording_switched_without_a_fresh_start_are_seen(tmp_path):
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"), flush=3)], data=Frames(gap_at=4, switch_at=6))
    rows = read(tmp_path / "l")[2]
    assert [(f[17]["dt"], f[17]["ts"]) for f in rows[4]["f"]] == [(2 * DT, 2 * DT)] * 2
    assert (rows[6]["f"][1][17]["sw"], rows[6]["f"][1][17]["ts"], rows[7]["f"][1][17]["sw"]) == (1, None, 0)
    time_ = judged(rows)["time"]
    assert (time_["bad_step"], time_["mismatch"], time_["no_reset"]) == (2, 0, 1)
    assert {(e["what"], e["value"]) for e in time_["examples"]} == {("bad_step", 2 * DT), ("no_reset", 7.0)}


def test_a_sensor_switched_off_is_exactly_zero_and_a_weak_one_stands_out(tmp_path):
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"), flush=3)], data=Frames(lidar_off=2, lidar_weak=5, lidar_empty=6))
    rows = read(tmp_path / "l")[2]
    assert list(rows[0]["f"][0][17]["sig"]) == ["camera", "radar", "lidar"]
    assert rows[2]["f"][0][17]["sig"]["lidar"] == 0 and rows[2]["f"][1][17]["sig"]["lidar"] > 0.5
    assert 0 < rows[5]["f"][1][17]["sig"]["lidar"] < 0.05
    assert rows[6]["f"][0][17]["sig"]["lidar"] == 1e-12                       # constant, but nobody switched it off
    signal = {r["sensor"]: (r["frames"], r["off"], r["silent"]) for r in judged(rows)["signal"]["rows"]}
    assert signal == {"camera 1 of 2": (16, 0, 0), "camera 2 of 2": (16, 0, 0), "radar": (16, 0, 0), "lidar": (16, 1, 2)}


def test_only_a_map_of_zeros_or_a_switched_off_sensor_is_exactly_0():
    constant = torch.stack([torch.full((9, 9), 0.1), torch.full((9, 9), -6.0)])[None]      # what an embedder makes of zeros
    assert spread([constant, constant]).tolist() == [1e-12]
    assert spread([constant], T([True])).tolist() == [0.0]
    assert spread([torch.zeros(1, 2, 9, 9)]).tolist() == [0.0] and spread([torch.zeros(1, 2, 9, 9)], T([False])).tolist() == [1e-12]
    assert float(spread([constant + torch.randn(1, 2, 9, 9)])) > 0.3


@pytest.mark.parametrize("layers,size", [(2, 32), (4, 64), (6, 128)])
def test_an_empty_lidar_is_far_below_the_usual_also_with_padded_convolutions(layers, size):
    torch.manual_seed(0)
    parts = []
    for i in range(layers):
        parts += [nn.Conv2d(4 if i == 0 else 8, 8, 3, padding=1), nn.ReLU()]
    net = nn.Sequential(*parts).eval()
    with torch.no_grad():
        for m in net:
            if isinstance(m, nn.Conv2d):
                m.bias.fill_(0.5)
        empty, usual = net(torch.zeros(1, 4, size, size)), net(torch.randn(1, 4, size, size))
    assert float(empty.std((-2, -1)).mean()) > 0.05 * float(usual.std((-2, -1)).mean())     # the border alone would hide it
    assert float(spread([empty])) < 0.05 * float(spread([usual]))


def test_a_batch_without_own_motion_time_gets_no_keys_for_it():
    part = TimeCheck()
    meta = NS(timestamp_ns=torch.tensor([5]), first_frame_in_sequence=torch.tensor([0]))
    rows, host = closed(part, Batch(meta, ["a"], ["a"], None, "cpu"))
    assert list(part.decode(rows, host, ["a"])[0]) == ["ts", "ff", "sw"]
    rows, host = closed(part, Batch(meta, ["a"], ["a"], (torch.eye(4)[None], T([float("nan")])), "cpu"))
    got = part.decode(rows, host, ["a"])[0]
    assert (got["dt"], got["em"]) == (None, 0.0)


def test_the_fingerprint_tells_the_start_weights_apart(tmp_path):
    def run(seed: int, name: str) -> dict:
        net = Net()
        pl.seed_everything(seed)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn_like(p))
        t = pl.Trainer(max_steps=1, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
                       enable_model_summary=False, callbacks=[GtTrainingLedger(str(tmp_path / name))])
        t.fit(net, torch.utils.data.DataLoader(Frames(), batch_size=None))
        return read(tmp_path / name)[0]["fingerprint"]

    a, b, c = run(1, "a"), run(1, "b"), run(2, "c")
    assert a == b
    assert a and all(len(a[k]) == 16 and a[k] != c[k] for k in a)


def test_a_part_that_fails_is_switched_off_alone(tmp_path, monkeypatch):
    plain = train(Net(), [])
    monkeypatch.setattr(ledger_signal, "spread", lambda *a: 1 / 0)
    seen = train(Net(), [GtTrainingLedger(str(tmp_path / "l"), flush=3)])
    assert all(torch.equal(plain[k], seen[k]) for k in plain)
    start, _, rows = read(tmp_path / "l")
    assert start["status"] == "finished" and start["extras"] == ["slices", "time", "print"] and len(rows) == 8
    assert own_problems(start) == ["signal switched off: ZeroDivisionError: division by zero"]
    assert "sig" not in rows[3]["f"][0][17] and "dt" in rows[3]["f"][0][17] and slices_of(tmp_path / "l")


def test_every_part_has_its_switch(tmp_path):
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"), slices=False, time_check=False, signal=False, fingerprint=False)], steps=2)
    start, _, rows = read(tmp_path / "l")
    assert start["extras"] == [] and "fingerprint" not in start and "classes" not in start
    assert all(len(f) == 17 for r in rows for f in r["f"]) and not (tmp_path / "l" / "slices.jsonl").exists()


def test_the_start_tool_turns_the_parts_off_by_name():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "training_recorder"))
    run = importlib.import_module("run")
    assert run.parts_off("all") == run.parts_off("") == []
    assert run.parts_off("none") == ["slices", "time_check", "signal", "fingerprint"]
    assert run.parts_off("slices, time") == ["signal", "fingerprint"]
    with pytest.raises(SystemExit):
        run.parts_off("slices,colour")


@pytest.mark.parametrize("workers", [1, 3])
def test_a_batch_slot_keeps_its_clip_with_several_workers(workers):
    """The project's meta batch, frames handed to the workers in turn as its producer does (needs the model project)."""
    it = pytest.importorskip("xtorch_extensions.datasets.loomy.iterator")
    batch, lengths = 2, [5, 3, 7, 2, 6, 4, 5, 3, 8, 2] * 6
    clips = iter([it.ConsecutiveFrames([((name, i), None) for i in range(n)]) for name, n in enumerate(lengths)])
    source = it.MetaBatchConstructionIterator(clips, batch, workers)
    queues: list[list] = [[] for _ in range(workers)]
    for i in range(workers * batch * 20):
        queues[i % workers].append(next(source)[0])
    batches = [queues[w % workers][w // workers * batch:(w // workers + 1) * batch] for w in range(20 * workers)]
    for slot in range(batch):
        column = [b[slot] for b in batches]
        for (clip, frame), (next_clip, next_frame) in itertools.pairwise(column):
            assert (next_clip, next_frame) == (clip, frame + 1) if frame + 1 < lengths[clip] else next_frame == 0


def test_the_data_seed_is_the_one_of_the_running_data_module_not_the_training_seed(tmp_path):
    assert data_seed(NS(datamodule=NS(train_dataset=NS(_iterable=NS(_frame_generator=NS(_seed=4711)))))) == 4711
    assert data_seed(NS(datamodule=NS(train_dataset=NS(_frame_generator=NS(_seed=None))))) is None
    assert data_seed(NS()) is None
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"))], steps=1)
    start = read(tmp_path / "l")[0]
    assert start["settings"]["data_seed"] is None and start["settings"]["seed"] == 11


def test_one_dead_camera_of_two_stands_out_beside_the_mean(tmp_path):
    train(Net(), [GtTrainingLedger(str(tmp_path / "l"), flush=3)], data=Frames(camera_empty=4))
    rows = read(tmp_path / "l")[2]
    usual, dead = rows[3]["f"][0][17], rows[4]["f"][0][17]
    assert len(usual["cam"]) == 2 and usual["sig"]["camera"] == pytest.approx(sum(usual["cam"]) / 2, rel=1e-3)
    assert dead["cam"][1] == 1e-12 and dead["cam"][0] > 0.5 and dead["sig"]["camera"] > 0.2


def test_a_training_seed_also_fixes_the_order_of_the_data(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "training_recorder"))
    run = importlib.import_module("run")
    base = ["--root", str(tmp_path), "--reference", "r", "--python", "p", "--config", "c"]
    seeded = run.overrides(run.parse([*base, "--seed", "7"]), tmp_path)
    assert "training_config.seed=7" in seeded and "loomy_data_config.seed=7" in seeded
    assert not [o for o in run.overrides(run.parse(base), tmp_path) if ".seed=" in o]
    with pytest.raises(SystemExit):
        run.overrides(run.parse([*base, "--seed", str(2**32)]), tmp_path)


@pytest.mark.parametrize("workers", [1, 3])
def test_the_order_of_the_batches_is_reproducible_with_several_workers(workers):
    """The project's task choice, meta batch and producer; the recordings are stand-ins that shuffle with the seed as the
    real ones do (needs the model project)."""
    it = pytest.importorskip("xtorch_extensions.datasets.loomy.iterator")
    producer = pytest.importorskip("xtorch_extensions.datasets.loomy.producer")
    batch = 2

    def batches(seed: int) -> list:
        def clips(task: str) -> Any:
            names = [(task, n) for n in range(40)]
            random.Random(seed).shuffle(names)
            return iter([it.ConsecutiveFrames([((name, i), None) for i in range(3 + name[1] % 5)]) for name in names])

        chosen = it.ChanceBasedBalancingIterator(chances_per_task={"a": 0.7, "b": 0.3}, seed=seed, iterate_through_all_frames=False,
                                                 consecutive_frames_iterator_per_task_id={"a": clips("a"), "b": clips("b")})
        source = it.MetaBatchConstructionIterator(chosen, batch, workers)
        count = itertools.count()
        queues: list[queue.Queue] = [queue.Queue() for _ in range(workers)]
        made = producer.LoomyProducer(progress_status=multiprocessing.Array("i", workers), task_queues=queues,
                                      generator_callback=lambda: (next(count), next(source)[0]), num_workers=workers)
        made.start()
        made.join()
        frames = [[q.get_nowait()[1] for _ in range(q.qsize())] for q in queues]
        return [frames[w % workers][w // workers * batch:(w // workers + 1) * batch] for w in range(20 * workers)]

    assert batches(5) == batches(5) and batches(5) != batches(6)
