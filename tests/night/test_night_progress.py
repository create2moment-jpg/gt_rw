"""Where a night stands (night_progress.py), and the count of finished sequences inside the evaluator (lean_run.py)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WS / "tools" / "sensor_state"), str(Path(__file__).parent)]
import lean_run as LR  # noqa: E402  # pyrefly: ignore[missing-import]
import night_progress as NP  # noqa: E402  # pyrefly: ignore[missing-import]
from test_overnight import SAMPLE, drive  # noqa: E402


def chunk(hashes, missing=(), frames=10, status="done", seconds=100.0, model="m"):
    return {"model": model, "hashes": list(hashes), "missing": list(missing), "frames": frames, "status": status, "seconds": seconds, "recordings": len(hashes), "timing": {"startup_s": 10.0, "predict_s": None}}


def test_a_sequence_counts_once_whatever_was_tried_again():
    chunks = {"m_c0": chunk("abcd", missing="d", status="incomplete"), "m_c1": chunk("ef", missing="ef", frames=0, status="failed"), "m_catch0": chunk("ab"), "m_c2": chunk("gh", status="stopped", frames=0)}
    assert NP.with_results(chunks) == (3, 3)
    assert NP.with_results({**chunks, "m_c0_retry": chunk("d")}) == (4, 2)
    assert NP.with_results({"a": chunk("x", model="1"), "b": chunk("x", model="2")}) == (2, 0)


def test_one_part_from_the_start_to_the_end(tmp_path):
    t = [1000.0]
    p = NP.Progress(tmp_path, clock=lambda: t[0])
    p.step("evaluate")
    assert not (tmp_path / NP.FILE).exists(), "before begin nothing is written"
    cdir = tmp_path / "c0"
    (cdir / "dump").mkdir(parents=True)
    timing = types.SimpleNamespace(t0=1000.0, start=None, first=None, written=None)

    def said():
        return json.loads((tmp_path / NP.FILE).read_text(encoding="utf-8"))

    p.begin(20)
    p.step("evaluate")
    p.counted({"m_c0": chunk("abcdefgh", seconds=80.0)}, kept=2)
    assert (said()["done"], said()["spent"]["start"], said()["spent"]["predict"]) == (10, 10.0, 0)
    p.part(2, 3, 8)
    t[0] = 1030.0
    p.look(timing, cdir)
    assert said()["part"]["phase"] == "start" and said()["part"]["phases"] == {"start": 30.0} and said()["to_go_s"] == 100, "10 left, 10 s each"
    timing.start, t[0] = 1040.0, 1100.0
    (cdir / NP.LIVE).write_text('{"done": 4, "first": 1050.0}')
    p.look(timing, cdir, 80)
    part = said()["part"]
    assert (part["phase"], part["done"], part["phases"]) == ("predict", 4, {"start": 40.0, "data": 10.0, "predict": 50.0}) and said()["to_go_s"] == 60
    (cdir / NP.LIVE).write_text('{"do')  # being written: no crash
    timing.written, t[0] = 1110.0, 1112.0
    p.look(timing, cdir)
    assert (said()["part"]["phase"], said()["part"]["done"]) == ("write", 8)
    p.ended()
    assert said()["part"] is None
    p.again(5)
    p.part(0, 3, 5, second=True)
    p.look(timing, cdir)
    p.ended()
    assert said()["again"] == {"done": 5, "total": 5} and said()["done"] == 10
    p.step("match")
    assert said()["step"] == "match" and not list(tmp_path.glob("*.tmp"))


def test_without_a_run_folder_nothing_is_written():
    p = NP.Progress(None)
    p.begin(3)
    p.part(1, 1, 3)
    p.ended()


def test_the_count_of_sequences_that_left_the_batch(tmp_path):
    t = [0.0]
    c = LR.Count(str(tmp_path / "live.json"), clock=lambda: t[0])
    a, b, d = "a" * 64, "b" * 64, "d" * 64
    for names in ([a + "_1", b], [a + "_1", b], [d, b], [d, a], [d, a]):  # a fills up the last batch again
        t[0] += 3
        c.batch(names)
    assert json.loads((tmp_path / "live.json").read_text()) == {"done": 2, "now": 2, "batches": 5, "first": 3.0}


@pytest.mark.parametrize("fits", [True, False])
def test_the_count_beside_the_real_lightning(tmp_path, monkeypatch, capsys, fits):
    pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")
    import torch  # pyrefly: ignore[missing-import]

    got = []

    class Saver(pl.Callback):
        def on_predict_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            got.append(float(outputs))

        def _extract_batch_metadata(self, batch):
            return {"video_names": [f"seq{int(batch) // 2}"]} if fits else {}

    class Model(pl.LightningModule):
        def predict_step(self, batch, batch_idx):
            return batch

    monkeypatch.setattr(pl.Trainer, "predict", pl.Trainer.predict)
    monkeypatch.setattr(LR, "LIVE_S", 0.0)
    LR.install("", str(tmp_path / "live.json"))
    pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False, default_root_dir=tmp_path, callbacks=[Saver()]).predict(
        Model(), torch.utils.data.DataLoader(torch.arange(6.0)))
    assert got == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "the saver gets everything as before"
    assert (json.loads((tmp_path / "live.json").read_text())["done"] == 2) if fits else capsys.readouterr().out.count("not counted") == 1


@pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
def test_a_whole_night_says_where_it_stands(tmp_path):
    said = tmp_path / "said"
    said.mkdir()
    r = drive(tmp_path, RUN_DIR=str(said), FAKE_SLOW="5")
    assert r.returncode in (0, 1), r.stdout + r.stderr
    p = json.loads((said / NP.FILE).read_text(encoding="utf-8"))
    assert (p["done"], p["total"], p["without"], p["step"], p["part"]) == (2, 2, 0, "report", None) and p["facts"]["done"] == p["facts"]["of"] == 2, p
