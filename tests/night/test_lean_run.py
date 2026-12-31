"""The lighter main process: the project's own saver gives the same boxes, bit for bit, and whatever does not fit falls back to the usual way."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, NamedTuple

import pytest

WS = Path(__file__).resolve().parents[2]
PROJECT = Path(os.environ.get("NIGHT_TEST_PROJECT", str(WS.parent / "project")))
sys.path.insert(0, str(WS / "tools" / "sensor_state"))
import lean_run as LR  # noqa: E402  # pyrefly: ignore[missing-import]
import overnight as OV  # noqa: E402  # pyrefly: ignore[missing-import]


@pytest.fixture(scope="module")
def project():
    """The project's saver, its box structures and its metrics container. Helper packages that are not installed here are stood in for: they do not touch boxes."""
    pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    if not PROJECT.is_dir():
        pytest.skip("the project is not here")
    sys.path[:0] = [str(PROJECT / p / "src") for p in ("xtorch_extensions", "xtorch", "xcontract", "xtorch_common", "loomy")]

    class Anything(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__"):
                raise AttributeError(name)
            return lambda *a, **k: None

    stood_in: list[str] = []
    for _ in range(30):
        try:
            import xtorch.training.metric_handling as metrics  # pyrefly: ignore[missing-import]
            import xtorch_extensions.callbacks.savers.bbox3d_prediction_saver as saver  # pyrefly: ignore[missing-import]
            from xtorch.nn.heads.object_detection import box3d  # pyrefly: ignore[missing-import]
            return types.SimpleNamespace(saver=saver, box3d=box3d, metrics=metrics)
        except ModuleNotFoundError as e:
            name = str(e.name)
            if name.split(".")[0] in ("xtorch", "xtorch_extensions", "xcontract") or name in stood_in:
                pytest.skip(f"{name} cannot be loaded here")
            stood_in.append(name)
            mod = Anything(name)
            mod.__path__ = []
            sys.modules[name] = mod
        except Exception as e:
            pytest.skip(f"the project cannot be loaded here: {type(e).__name__}: {e}")
    pytest.skip("too many packages are missing")


def boxes(project, dtype, frames=3, n=60):
    import torch  # pyrefly: ignore[missing-import]

    g = torch.Generator().manual_seed(7)

    def r(k, scale=1.0):
        return (torch.randn(frames, n, k, generator=g) * scale).to(dtype)

    score = torch.rand(frames, n, 1, generator=g).to(dtype)
    score[0, :5] = torch.tensor([0.05, 0.0499, 0.0501, 0.0500488, float("nan")]).reshape(5, 1).to(dtype)  # at the threshold: the number format decides
    score[1] = 0  # a frame without boxes
    return project.box3d.TrackedBox3dInferenceDecoding(
        box3d=project.box3d.BevBox3dInferenceDecoding(center=r(3, 90), dimension=r(3, 4), quaternion=r(4), objectness=score,
                                                      labels=torch.randint(1, 4, (frames, n, 1), generator=g), vehicle_light_probs=r(9)),
        velocity_xy=r(2, 20), acceleration_xy=r(2), yaw_rate=r(1), track_id=torch.randint(0, 40_000_000, (frames, n, 1), generator=g))


def saver_of(project):
    s = object.__new__(project.saver.BBox3DPredictionAndGroundtruthSaver)
    s._confidence_threshold, s._id_to_class, s._all_frames, s._all_sequences = 0.05, {1: "PassengerCar", 2: "Pedestrian"}, {}, {}
    return s


@pytest.mark.parametrize("kind", ["float32", "bfloat16", "float16"])
def test_the_projects_saver_gives_the_same_boxes(project, kind, monkeypatch, capsys):
    import torch  # pyrefly: ignore[missing-import]

    cls = project.saver.BBox3DPredictionAndGroundtruthSaver
    name = "_decode_tracked_box3d_decoding"
    real = getattr(cls, name)
    data = boxes(project, getattr(torch, kind))
    meta = {"video_names": ["a", "b", "c"], "frame_ids": [1, 2, 3], "timestamps_ns": torch.tensor([10**18, 10**18 + 1, 10**18 + 2])}
    before, after = saver_of(project), saver_of(project)
    want = real(before, data, meta, ["x", "y", "z"])
    monkeypatch.setattr(cls, name, real)  # put back afterwards
    LR.lean_boxes(cls)
    got = getattr(after, name)(data, meta, ["x", "y", "z"])
    assert len(want) > 50 and [{k: (type(v), repr(v)) for k, v in w.items()} for w in want] == [{k: (type(v), repr(v)) for k, v in w.items()} for w in got]
    assert (before._all_frames, before._all_sequences) == (after._all_frames, after._all_sequences)
    assert "LEAN" not in capsys.readouterr().out, "it did not fall back"


def test_metrics_that_nobody_reads_are_not_updated(project, monkeypatch):
    c = project.metrics.InferenceMetricContainer
    monkeypatch.setattr(c, "update", c.update)
    monkeypatch.setattr(c, "compute", c.compute)
    LR.no_metrics(c)
    m = object.__new__(c)
    assert m.update("torch", None, None, 0) is None and m.compute("torch") == {}


def test_the_files_per_frame_are_not_written_and_every_other_callback_works(monkeypatch, tmp_path, capsys):
    pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")
    import torch  # pyrefly: ignore[missing-import]

    calls: list[str] = []

    class NumpyBevBox3DSaver(pl.Callback):
        def on_predict_batch_end(self, *a, **k):
            calls.append("files")

        def on_predict_end(self, *a, **k):
            calls.append("files end")

    class BoxSaver(pl.Callback):
        def on_predict_batch_end(self, *a, **k):
            calls.append("boxes")

        def on_predict_epoch_end(self, *a, **k):
            calls.append("boxes written")

    class Model(pl.LightningModule):
        def predict_step(self, batch, batch_idx):
            return batch

    monkeypatch.setattr(pl.Trainer, "predict", pl.Trainer.predict)
    LR.no_frame_files(pl.Trainer)
    t = pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False, default_root_dir=tmp_path,
                   callbacks=[NumpyBevBox3DSaver(), BoxSaver()])
    t.predict(Model(), torch.utils.data.DataLoader(torch.zeros(3, 1)))
    assert calls == ["boxes"] * 3 + ["boxes written", "files end"], "and our boxes are written before the project looks for its files"
    assert "are not written" in capsys.readouterr().out


class Boxes(NamedTuple):
    center: Any


def test_a_saver_that_reads_in_another_way_is_left_alone(capsys):
    pytest.importorskip("torch")
    import torch  # pyrefly: ignore[missing-import]

    class Saver:
        def decode(self, b):
            return torch.stack([b.center, b.center]).sum().item()  # wants a real tensor

    LR.lean_boxes(Saver, "decode")
    assert [Saver().decode(Boxes(torch.ones(2, 3))) for _ in range(2)] == [12.0, 12.0]
    assert capsys.readouterr().out.count("LEAN:") == 1, "said once"


def test_without_the_project_the_script_runs_as_always(tmp_path):
    (tmp_path / "other.py").write_text("NAME = 'beside the script'\n")
    (tmp_path / "script.py").write_text("import sys, other\nif __name__ == '__main__':\n    print(other.NAME, sys.argv[1:])\n    raise SystemExit(4)\n")
    r = subprocess.run([sys.executable, "-B", str(WS / "tools" / "sensor_state" / "lean_run.py"), str(tmp_path / "script.py"), "--a", "b"],
                       env={**os.environ, LR.ENV: "boxes,metrics", "PYTHONPATH": ""}, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 4 and "beside the script ['--a', 'b']" in r.stdout and r.stdout.count("not possible here") >= 2, r.stdout + r.stderr


def test_the_switch():
    cmd = ["python", "-B", "evaluate.py", "--x"]
    env: dict[str, str] = {}
    assert OV.lean(OV.Settings(lean=False), cmd, env) == cmd and not env
    assert OV.lean(OV.Settings(), cmd, env)[2:] == [str(WS / "tools" / "sensor_state" / "lean_run.py"), "evaluate.py", "--x"] and env[LR.ENV] == "boxes,metrics"
    OV.lean(OV.Settings(project_metrics=True), cmd, env)
    assert env[LR.ENV] == "boxes", "who wants the metrics gets them"
