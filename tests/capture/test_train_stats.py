"""Training recorder (adapters/capture/gtdebug_capture/train_stats): calculations, hooks on a small stand-in of the head,
and the promise that the training is not changed. Needs torch + Lightning; skipped where they are missing."""
from __future__ import annotations

import json
import math
import os
import sys
from types import SimpleNamespace as NS
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "adapters", "capture"))

from gtdebug_capture.train_stats import stats as S  # noqa: E402
from gtdebug_capture.train_stats.collect import Averages, Collector, part_of  # noqa: E402
from gtdebug_capture.train_stats.lightning import GtHeadRecorder, GtStepCheckpoints  # noqa: E402

nn = torch.nn
T = torch.tensor


def val(p):
    return float(p[0]) / float(p[1]) if float(p[1]) else None


def box(x, y, yaw=0.0, lwh=(4.0, 2.0, 1.5)):
    return [x, y, 0.0, *(math.log(v) for v in lwh), math.sin(yaw), math.cos(yaw)]


# ---------------------------------------------------------------------------------------------------- calculations
def test_shares_and_means_count_what_they_say():
    assert [float(v) for v in S.share(T([True, False, True]))] == [2, 3]
    assert [float(v) for v in S.share(T([True, False, True]), T([True, True, False]))] == [1, 2]
    assert [float(v) for v in S.mean(T([1.0, float("nan"), 3.0]))] == [4, 2]


def test_heading_error_takes_the_short_way_round():
    assert float(S.heading_error(T(box(0, 0, math.radians(179))), T(box(0, 0, math.radians(-179))))) == pytest.approx(2, abs=1e-3)


def test_winners_tells_new_from_known_and_counts_only_later_frames():
    # frame 0: first frame, one label won by a learned query; frame 1: one known label (tracked query starts on it), one new
    labels, boxes = T([0, 0, 0]), T([box(0, 0), box(10, 0), box(-20, 0)])
    start = T([[[0., 0, 0], [30, 0, 0], [0, 0, 0]], [[-15, 0, 0], [30, 0, 0], [10.5, 0, 0]]])
    out = torch.tensor([[box(0.5, 0), box(30, 0), box(0, 40)], [box(-20, 1), box(30, 0), box(10, 0)]])
    score = T([[[.9], [.1], [.1]], [[.2], [.8], [.7]]])
    got, _ = S.winners(pred=T([[0, 2, 0]]), pred_free=T([0, 2, 0]), frame=T([0, 1, 1]), labels=labels, boxes=boxes, scores=[score],
                       outs=[out], start=start, kind=T([[S.LEARNED, S.LEARNED, S.TRACKED]] * 2), first=T([True, False]), limit=0.3)
    v = {k: val(p) for k, p in got.items()}
    assert (v["who/tracked"], v["who_known/tracked"], v["who_new/tracked"]) == (0.5, 1.0, 0.0)
    assert (v["found/first"], v["found/known"], v["found/new"]) == (1.0, 1.0, 0.0)      # the new one scores 0.2
    assert v["found/all"] == pytest.approx(2 / 3)
    assert v["unexplained/learned"] == 0.5                                              # 0.8 without a label, over 2 frames
    assert v["start_m/tracked"] == pytest.approx(0.5)


def test_a_memory_slot_without_a_track_makes_nothing_known():
    got, _ = S.winners(pred=T([[0]]), pred_free=None, frame=T([0]), labels=T([0]), boxes=T([box(0, 0)]), scores=[T([[[.9], [.9]]])],
                       outs=[T([[box(0, 0), box(0, 0)]])], start=T([[[9., 0, 0], [0, 0, 0]]]), kind=T([[S.LEARNED, S.CANDIDATE]]),
                       first=T([False]), limit=0.3)
    v = {k: val(p) for k, p in got.items()}
    assert (v["found/new"], v["found/known"], v["both"], v["unexplained/candidate"]) == (1.0, None, 0.0, 1.0)


def test_sensor_parts_add_up_to_the_whole_change():
    maps, w = torch.randn(2, 5, 3, 4), torch.randn(6, 4)
    got = S.sensor_parts(maps, w, maps.sum(2) @ w.T, torch.randn(2, 5, 6))
    assert torch.allclose(got["share"].sum(-1), torch.ones(2, 5), atol=1e-4)
    maps[:, :, 1] = 0
    assert torch.all(S.sensor_parts(maps, w, maps.sum(2) @ w.T, torch.ones(2, 5, 6))["share"][..., 1] == 0)


def test_denoising_leaves_far_starts_out_of_the_distance():
    target = T([box(0, 0), box(0, 0)])
    got = S.denoising(start=T([[1., 0, 0], [9, 0, 0]]), target=target, label=T([0, 2]), background=2,
                      preds=T([[box(0.5, 0), box(9, 0)]]), logits=torch.zeros(1, 2, 2))
    assert (val(got["denoise_m/start"]), val(got["denoise_m/layer0"])) == (1.0, 0.5)


def test_points_in_metres():
    got = S.points(T([[.5, .5, .5], [1.2, .5, .5]]), T([[.5, .5, .5], [1.0, .5, .5]]), T([-50., -50, -5]), T([50., 50, 5]))
    assert val(got["points/moved_m"]) == pytest.approx(10, abs=1e-3) and val(got["points/outside"]) == 0.5
    assert val(got["points/neighbour_m"]) == pytest.approx(70, abs=1e-3)


def test_averages_skip_broken_values():
    a = Averages()
    for v in (1.0, 3.0, float("inf")):
        a.add({"x": T(v)})
    assert a.take() == {"x": [2.0, 1.0, 2]} and a.take() == {}


def test_parts_have_readable_names():
    h = "m.head"
    assert part_of("m.head._transformer_decoder._layers.3._cross_attn._output_proj.weight", h) == "cross attention 3"
    assert part_of("m.head._reference_points", h) == "start points"
    assert part_of("m.encoders.lidar.conv.weight", h) == "lidar encoder"
    assert part_of("loss.log_sigmas.x", h) == "loss weights"


# ---------------------------------------------------------------------------------------------------- a small stand-in
Q, MEM, C = 6, 2, 8


class Pos(nn.Module):
    _num_pts = 1

    def __init__(self):
        super().__init__()
        self.f = nn.Linear(C, 3)

    def forward(self, query, reference_points):
        return (reference_points + self.f(query)).unsqueeze(1)


class Project(nn.Module):
    def forward(self, p, **_):
        return p[..., :2] / 50, p[..., :2] / 50


class Reduce(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2 * C, C, 1, bias=False)
        self.conv.weight.data = torch.cat([torch.eye(C)] * 2, 1)[..., None, None]
        self.conv.weight.requires_grad = False

    def forward(self, x):
        return self.conv(x)


class Cross(nn.Module):
    _compute_weights = False

    def __init__(self):
        super().__init__()
        self._position_predictor, self._position_projector, self._reducer, self._output_proj = Pos(), Project(), Reduce(), nn.Linear(C, C)

    def forward(self, query, query_pos, reference_points, inputs):
        self._position_projector(self._position_predictor(query=query, reference_points=reference_points))
        x = torch.cat([inputs.camera_inputs[0].features[0], inputs.lidar_input.features[0]], -1)[:, None].expand(-1, query.shape[1], -1)
        return self._output_proj(self._reducer(x.permute(0, 2, 1)[:, :, None]).squeeze(2).permute(0, 2, 1)) + query


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self._cross_attn, self._ffnn = Cross(), nn.Linear(C, C)

    def _run(self, q, pos, ref, inputs):
        return self._ffnn(self._cross_attn(q, pos, ref, inputs))

    def forward(self, *a):
        return torch.utils.checkpoint.checkpoint(self._run, *a, use_reentrant=False)      # as the real layers in a training


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self._layers = nn.ModuleList([Layer(), Layer()])

    def forward(self, q, ref, inputs):
        out = []
        for layer in self._layers:
            q = layer(q, q, ref, inputs)
            out.append(q)
        return tuple(out), None, None


class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        self.c, self.b = nn.Linear(C, 2), nn.Linear(C, 8)

    def forward(self, output_queries, reference_points):
        return [self.c(q) for q in output_queries], [torch.cat([reference_points + self.b(q)[..., :3], self.b(q)[..., 3:]], -1) for q in output_queries]


class FusionHead(nn.Module):
    _num_memory_tokens = MEM

    def __init__(self):
        super().__init__()
        self._reference_points = nn.Parameter(torch.rand(Q, 3))
        self._det_range_min, self._det_range_max = nn.Buffer(T([-50., -50, -5])), nn.Buffer(T([50., 50, 5]))
        self._transformer_decoder, self._prediction_head, self.q = Decoder(), Predict(), nn.Linear(3, C)

    def forward(self, inputs, memory_state):
        b = memory_state.track_indices.shape[0]
        ref = torch.cat([self._reference_points.expand(b, -1, -1), memory_state.reference_points], 1)
        metres = ref * (self._det_range_max - self._det_range_min) + self._det_range_min
        return self._prediction_head(self._transformer_decoder(self.q(ref), metres, inputs)[0], metres)


class FusionHeadLoss(nn.Module):
    _memory_query_cost_bias = -1.0

    def _prepare_gt_matching_context(self, labels, boxes, valid, cams):
        return NS(box_sizes=valid.sum(1).tolist(), boxes=boxes)

    def _project_and_match_decoder_layers(self, logits, boxes, ctx, cams, first):
        """Greedy, in label order; the labels come back in reversed order, as a matcher may do."""
        pred, target = [], []
        for bx in boxes:
            p, t = [], []
            for b, n in enumerate(ctx.box_sizes):
                d = torch.cdist(ctx.boxes[b, :n, :2], bx[b, :, :2])
                if first is not None and not first[b]:
                    d[:, -MEM:] -= 1.0
                taken: list[int] = []
                for i in range(n):
                    row = d[i].clone()
                    row[taken] = 1e9
                    taken.append(int(row.argmin()))
                p += taken[::-1]
                t += list(range(n))[::-1]
            pred.append(p)
            target.append(t)
        return {"pred": torch.tensor([pred], dtype=torch.long), "target": torch.tensor([target], dtype=torch.long)}, None

    def forward(self, preds, targets, is_first_frame=None, batch_mask=None):
        ctx = self._prepare_gt_matching_context(targets.label_ids, targets.bboxes, targets.valid_mask, None)
        m, _ = self._project_and_match_decoder_layers(preds.logits_per_decoder_layer, [b.detach() for b in preds.bboxes_per_decoder_layer], ctx, None, is_first_frame)
        frame = torch.arange(len(ctx.box_sizes)).repeat_interleave(T(ctx.box_sizes))
        return {f"d{i}_loss_bbox": (b[frame, m["pred"][0, i]] - targets.bboxes[frame, m["target"][0, i]]).abs().mean()
                for i, b in enumerate(preds.bboxes_per_decoder_layer)}


class Net(pl.LightningModule):
    def __init__(self, labels=3, fail=None, auto=True):
        super().__init__()
        self.head, self.loss, self.n, self.automatic_optimization = FusionHead(), FusionHeadLoss(), labels, auto
        if fail:
            setattr(self.loss, fail, None)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-2)

    def training_step(self, batch: Any, i: int) -> Any:
        torch.manual_seed(i)
        f = lambda: NS(features=[torch.randn(2, C)])   # noqa: E731
        state = NS(track_indices=T([[3, -1], [-1, -1]]), num_misses=T([[0, 0], [0, 0]]), reference_points=torch.rand(2, MEM, 3))
        logits, boxes = self.head(NS(camera_inputs=[f()], radar_input=None, lidar_input=f()), memory_state=state)
        gt = NS(label_ids=torch.zeros(2, 3, dtype=torch.long), bboxes=torch.randn(2, 3, 8), valid_mask=torch.arange(3).expand(2, 3) < self.n,
                camera_models=None, denoising=None)
        preds = NS(logits_per_decoder_layer=logits, bboxes_per_decoder_layer=boxes, denoising=None)
        loss = sum(self.loss(preds, gt, is_first_frame=T([False, True])).values())
        if not self.automatic_optimization:
            o = self.optimizers()
            o.zero_grad()
            self.manual_backward(loss)
            o.step()
        return loss


def train(net, callbacks, steps=6, **kw):
    pl.seed_everything(1)
    for n, p in net.named_parameters():
        if p.requires_grad and not (n.endswith("_prediction_head.c.bias") and p.abs().max() > 9):
            nn.init.normal_(p, 0.3, 0.1)
    t = pl.Trainer(max_steps=steps, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
                   enable_model_summary=False, callbacks=callbacks, **kw)
    t.fit(net, torch.utils.data.DataLoader(torch.zeros(20, 1), batch_size=2))
    return {k: v.clone() for k, v in net.state_dict().items()}


def read(path):
    meta = json.loads((path / "meta.json").read_text())
    return meta, [json.loads(x) for x in (path / "head_stats.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("auto", [True, False])
def test_the_weights_are_the_same_with_and_without_the_recorder(tmp_path, auto):
    kw = {"gradient_clip_val": 0.5} if auto else {}
    plain = train(Net(auto=auto), [], **kw)
    seen = train(Net(auto=auto), [GtHeadRecorder(str(tmp_path / "r"), every=2, write=3), GtStepCheckpoints(str(tmp_path / "c"), "0,2", min_free_gb=0)], **kw)
    assert all(torch.equal(plain[k], seen[k]) for k in plain)
    meta, rows = read(tmp_path / "r")
    assert meta["status"] == "finished" and meta["problems"] == [] and meta["looks"] == 3
    assert meta["clip"] == (0.5 if auto else None)
    assert not any("more than once" in s for s in meta["said"])          # the second run of a checkpointed layer is not counted
    look = [r for r in rows if r["kind"] == "look"][-1]["values"]
    assert look["sensor/camera/layer0"][1] == 6 and "who_free/tracked" in look and look["memory/used"] == [1, 2]
    assert look["move2/start points"][0] > 0
    assert sum(r["steps"] for r in rows if r["kind"] == "all") == 6
    assert sorted(os.listdir(tmp_path / "c")) == ["step_0000000.ckpt", "step_0000002.ckpt", "step_0000006.ckpt"]


def test_only_the_complete_gradient_of_an_update_counts(tmp_path):
    train(Net(), [GtHeadRecorder(str(tmp_path / "r"), every=1)], steps=2, accumulate_grad_batches=3)
    _, rows = read(tmp_path / "r")
    v = next(r for r in rows if r["kind"] == "all")["values"]
    assert v["grad_all"][2] == 2 and v["loss/d0_loss_bbox"][2] == 6


def test_scores_come_from_the_main_classes_and_skipped_frames_have_no_labels(tmp_path):
    class Sub(Net):
        def training_step(self, batch, i):
            self.loss.register_forward_pre_hook(lambda m, a, k: (a, {**k, "batch_mask": T([True, False])}), with_kwargs=True) if i == 0 else None
            return super().training_step(batch, i)
    net = Sub()
    net.head._num_parent_classes = 1
    net.head._prediction_head.c.bias.data = T([-50.0, 50.0])       # the sub class shouts, the main class is silent
    train(net, [GtHeadRecorder(str(tmp_path / "r"), every=1)], steps=1)
    meta, rows = read(tmp_path / "r")
    v = next(r for r in rows if r["kind"] == "look")["values"]
    assert v["labels"] == [3, 2] and v["unexplained/learned"][0] == 0 and meta["problems"] == []


def test_the_training_project_finds_the_callbacks_by_their_short_names():
    registry = pytest.importorskip("xtorch.config.registry.callback_registry").CallbackRegistry      # needs the model project on the path
    from gtdebug_capture.train_stats.lightning import register
    register()
    register()
    assert registry.get("GtHeadRecorder") is GtHeadRecorder and registry.get("GtStepCheckpoints") is GtStepCheckpoints


def test_a_broken_group_is_switched_off_and_named(tmp_path, monkeypatch):
    net = Net()
    recorder = GtHeadRecorder(str(tmp_path / "r"), every=1)
    net.head._transformer_decoder._layers[0]._cross_attn._reducer.conv = nn.Conv2d(2 * C, C, 1, bias=False)
    monkeypatch.setattr(Collector, "_cross_maps", lambda *a: 1 / 0)
    train(net, [recorder], steps=3)
    meta, rows = read(tmp_path / "r")
    assert any("sensors" in p and "ZeroDivision" in p for p in meta["problems"])
    assert "who/tracked" in rows[0]["values"] and meta["status"] == "finished"


def test_batches_without_labels_are_counted_not_guessed(tmp_path):
    class Empty(Net):
        def training_step(self, batch, i):
            return super().training_step(batch, i).nan_to_num() + 0 * self.head._reference_points.sum()
    train(Empty(labels=0), [GtHeadRecorder(str(tmp_path / "r"), every=1)], steps=2)
    meta, rows = read(tmp_path / "r")
    v = next(r for r in rows if r["kind"] == "look")["values"]
    assert v["frames_without_labels"] == [2, 2] and "who/tracked" not in v and meta["problems"] == []


def test_the_training_survives_a_recorder_that_cannot_write(tmp_path, capsys):
    (tmp_path / "r").mkdir()
    train(Net(), [GtHeadRecorder(str(tmp_path / "r")), GtStepCheckpoints(str(tmp_path / "c"), "1", min_free_gb=1e9)], steps=2)
    said = capsys.readouterr().out
    assert "stopped, the training goes on" in said and "NOT saved" in said
