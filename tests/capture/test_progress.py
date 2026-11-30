"""Progress output of run_capture: timestamped lines and the data-source description (local vs remote)."""
import types

from gtdebug_capture import run_capture as rc


def test_progress_line_is_timestamped_and_flushed(capsys):
    rc.progress("hello")
    out = capsys.readouterr().out
    assert out.startswith("[capture ") and out.rstrip().endswith("hello")


def test_describe_data_source_local_and_remote():
    lc = types.SimpleNamespace(use_local_dataset=True, local_dataset_basepath="/data/local", local_dataset_name="d",
                               dataset_basepath="https://x/remote", dataset_name="dyo", dataset_version={"TEST": 14})
    cfg = types.SimpleNamespace(loomy_data_config=lc)
    assert "LOCAL /data/local" in rc.describe_data_source(cfg)
    lc.use_local_dataset = False
    d = rc.describe_data_source(cfg)
    assert "REMOTE https://x/remote" in d and "dyo" in d
    assert "no loomy_data_config" in rc.describe_data_source(types.SimpleNamespace())


def test_progress_every_option():
    a = rc.parse_args(["--checkpoint", "x.ckpt"])
    assert a.progress_every == 1
    assert rc.parse_args(["--checkpoint", "x.ckpt", "--progress_every", "10"]).progress_every == 10


def test_plan_and_frame_lines_show_totals():
    planned = rc.plan_total(2, 20, None)
    assert planned == 40 and rc.plan_total(2, 20, 25) == 25 and rc.plan_total(None, 20, None) is None
    assert rc.plan_text(2, 20, 40) == "plan: 2 sequence(s), up to 20 frames each = up to 40 frames"
    assert rc.plan_text(None, None, None) == "plan: all sequences of the split, all their frames"
    line = rc.frame_text(12, 40, "seqA", 11, 1, 2, 12, 20, 30.0)
    assert line.startswith("frame 12/40: seqA/11 (sequence 1/2, frame 12/20 of it;") and "~70 s left" in line
    assert rc.frame_text(5, None, "s", 4, 3, None, 5, None, 0.0).startswith("frame 5: s/4 (sequence 3, frame 5 of it;")
