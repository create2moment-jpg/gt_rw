"""Training ledger (adapters/capture/gtdebug_capture/train_stats/ledger*.py, start_check.py): the calculations, the
callback on a small stand-in of head and loss, and the promise that the training is not changed.
Needs torch + Lightning; skipped where they are missing."""
from __future__ import annotations

import importlib
import json
import os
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
from gtdebug_capture.train_stats import start_check  # noqa: E402
from gtdebug_capture.train_stats.ledger import GtTrainingLedger  # noqa: E402
from gtdebug_capture.train_stats.ledger_data import Sampler, clean, recording_of  # noqa: E402
from gtdebug_capture.train_stats.lightning import GtHeadRecorder  # noqa: E402

nn = torch.nn
T = torch.tensor
HASH_A, HASH_B = "a1" * 32, "b2" * 32
CLASS_WEIGHT, AVERAGE = 2.0, 1.5
Q, K, DT = 6, 3, 0.5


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


class Frames(torch.utils.data.Dataset):
    """Batch i: two frames. The second has no label in the third batch and is left out in the fourth."""

    def __init__(self, n: int = 20) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        g = torch.Generator().manual_seed(100 + i)
        labels = torch.zeros(2, 3, 16)
        labels[..., :2], labels[..., 11:13] = (torch.rand(2, 3, 2, generator=g) - 0.5) * 3, 3.0
        valid = torch.ones(2, 3, dtype=torch.bool)
        valid[1] = i != 2
        meta = Meta([f"{HASH_A}_rec_secret_1", f"{HASH_B}_rec_secret_2"], T([i, i + 50]), T([i == 0, i == 0], dtype=torch.int8))
        return {"frame_meta": {"valid": True, "data": meta}, "x": torch.randn(2, Q, 4, generator=g), "labels": labels,
                "cls": torch.randint(0, K, (2, 3), generator=g), "valid": valid,
                "mask": T([True, i != 3]), "weights": T([1.0, 0.5])}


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
        motion = NS(relative_ego_poses=pose, relative_ego_pose_timestamps_s=torch.full((2, 1), DT))
        logits, boxes = self.head(NS(x=x, rel_odometry=motion))
        self._sequence_index += 1
        loss, cls, box = self.loss(logits, boxes, batch)
        self.logged.append((float(cls), float(box)))
        if not self.automatic_optimization:
            o = self.optimizers()
            o.zero_grad()
            self.manual_backward(loss)
            o.step()
        return {"loss": loss}


def train(net: Any, callbacks: list, steps: int = 8, **kw: Any) -> dict:
    pl.seed_everything(1)
    for p in net.parameters():
        nn.init.normal_(p, 0.1, 0.3)
    t = pl.Trainer(max_steps=steps, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
                   enable_model_summary=False, callbacks=callbacks, **kw)
    t.fit(net, torch.utils.data.DataLoader(Frames(), batch_size=None))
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
