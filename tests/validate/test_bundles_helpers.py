"""Stdlib analyzers and helpers: bundles (synthetic runs in artifacts/runs when present), Server-Timing, /proc/net
parsing, S1 data summaries, live baseline comparison, JSON extraction from logs."""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import pytest
from gpuval import bundles as B  # pyrefly: ignore[missing-import]
from gpuval import env as E  # pyrefly: ignore[missing-import]
from gpuval.stages import common as SC  # pyrefly: ignore[missing-import]
from gpuval.stages import data as SD  # pyrefly: ignore[missing-import]

RUNS = E.WS / "artifacts" / "runs"
EXPLAIN = RUNS / "synthetic_explain"         # schema 1.4 synthetic run with explain tensors + feature patches
needs_explain = pytest.mark.skipif(not (EXPLAIN / "manifest.json").is_file(), reason="synthetic_explain not generated")


def test_spearman():
    assert B.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert B.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert B.spearman([1, 1, 2, 3], [5, 5, 6, 7]) == pytest.approx(1.0)        # ties
    assert B.spearman([1, 2], [1, 2]) is None and B.spearman([1, 1, 1], [1, 2, 3]) is None


def test_compare_live_baseline():
    bundle = [{"slot": 1, "score": 0.9, "center": [1, 2, 0]}, {"slot": 2, "score": 0.5, "center": [5, 5, 0]},
              {"slot": 3, "score": 0.3005, "center": [0, 0, 0]}]
    live = [{"slot": 1, "score": 0.9004, "center": [1.005, 2, 0]}, {"slot": 2, "score": 0.5, "center": [5, 5, 0]},
            {"slot": 3, "score": 0.2999, "center": [0, 0, 0]}]
    ok = B.compare_live_baseline(live, bundle, score_tol=1e-3, threshold=0.3)
    assert ok["ok"] and ok["common"] == 2 and ok["max_abs_dscore"] == pytest.approx(4e-4, abs=1e-6)
    far = B.compare_live_baseline([{**live[0], "center": [1.2, 2, 0]}, live[1]], bundle, score_tol=1e-3,
                                  threshold=0.3)
    assert not far["ok"] and far["max_center_m"] == pytest.approx(0.2)
    missing = B.compare_live_baseline(live[1:], bundle, score_tol=1e-3, threshold=0.3)
    assert not missing["ok"] and missing["only_bundle"] == [1]


def test_png_writer_roundtrip_header():
    png = B.png_bytes([[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (1, 2, 3)]])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (2, 2)
    idat = png[png.index(b"IDAT") + 4:]
    raw = zlib.decompress(idat[: struct.unpack(">I", png[png.index(b"IDAT") - 4: png.index(b"IDAT")])[0]])
    assert raw == b"\0" + bytes([255, 0, 0, 0, 255, 0]) + b"\0" + bytes([0, 0, 255, 1, 2, 3])


@needs_explain
def test_contact_sheet_and_patch_checks_on_the_synthetic_run(tmp_path):
    out = tmp_path / "sheet.png"
    cs = B.contact_sheet(EXPLAIN, out, max_tiles=10, cols=5, max_frames=1)
    assert cs["ok"] and cs["tiles"] == 10 and out.read_bytes()[:4] == b"\x89PNG"
    legend = json.loads(Path(cs["legend"]).read_text())
    assert len(legend["tiles"]) == 10 and {"slot", "camera", "score"} <= set(legend["tiles"][0])
    pc = B.patch_correlation(EXPLAIN, max_frames=1)
    assert pc["frames"] == 1 and pc["min_spearman"] is not None and pc["min_spearman"] > 0.9
    off = B.recorder_off(EXPLAIN, max_frames=2)
    assert not off["ok"] and "manifest.model.patches present" in off["problems"]
    o = B.open_with_store(EXPLAIN)
    assert o["ok"] and o["frames"] == len(B.frame_refs(B.manifest(EXPLAIN))) and o["read"]
    seq, i = B.frame_refs(B.manifest(EXPLAIN))[3]
    rows = B.ablation_rows(EXPLAIN, seq, i)
    assert rows and all(any(k.startswith("drop:") for k in v) for v in rows.values())
    dets = B.bundle_detections(EXPLAIN, seq, i)
    assert B.compare_live_baseline(dets, dets, score_tol=1e-3)["ok"]


def test_contact_sheet_without_patches(tmp_path):
    run = tmp_path / "run"
    (run / "frames" / "s").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"model": {}, "sequences": [{"id": "s", "frames": [{"index": 0}]}]}))
    (run / "frames" / "s" / "000000.json").write_text(json.dumps({"detections": []}))
    cs = B.contact_sheet(run, tmp_path / "x.png")
    assert not cs["ok"] and "no valid camera crops" in cs["reason"]
    assert B.recorder_off(run)["ok"]
    assert B.bytes_per_frame(run)["frames"] == 1


def test_ego_summary_on_a_crafted_run(tmp_path):
    run = tmp_path / "run"
    (run / "frames" / "s").mkdir(parents=True)
    ident = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    moved = [row[:] for row in ident]
    moved[0][3] = 2.0
    frames = []
    for i in range(3):
        fr = {"ego_pose": ident if i == 0 else moved, "ego_motion": {"source": "loomy_odometry", "yaw_rate": 0.0},
              "rel_ego": {"curr_T_prev": ident, "dt_s": 0.5, "source": "model_input"},
              "capture_checks": {"ego": {"translation_err_m": 0.0001 if i else 0.0}}}
        (run / "frames" / "s" / f"{i:06d}.json").write_text(json.dumps(fr))
        frames.append({"index": i})
    (run / "manifest.json").write_text(json.dumps({"model": {}, "sequences": [{"id": "s", "frames": frames}]}))
    e = B.ego_summary(run)
    assert e["ego_motion_source"] == {"loomy_odometry": 3} and e["rel_ego_source"] == {"model_input": 3}
    assert e["first_frame_identity"] is True and e["non_identity_later_frames"] == 2
    assert e["yaw_rate_diff_deg_s"]["median"] == 0.0


def test_server_timing_and_headers():
    st = E.parse_server_timing('compute;dur=12.5;desc="x", nvme_read;dur=3, compute;dur=1.5, gpu_h2d;dur=0.25, bad')
    assert st == {"compute": 14.0, "nvme_read": 3.0, "gpu_h2d": 0.25, "bad": 0.0}
    assert E.parse_server_timing(None) == {}
    assert E.header({"server-timing": "a;dur=1"}, "Server-Timing") == "a;dur=1"


def test_proc_net_hex_addresses():
    assert E._hex_addr("0100007F", False) == "127.0.0.1"
    assert E._hex_addr("00000000", False) == "0.0.0.0"
    assert E._hex_addr("00000000000000000000000001000000", True) == "::1"
    assert E._hex_addr("00000000000000000000000000000000", True) == "::"


def test_child_pythonpath_adds_reference_src_dirs_once(tmp_path):
    ref = tmp_path / "ref"
    for s in ("xtorch/src", "loomy/src"):
        (ref / s).mkdir(parents=True)
    pp = E.child_pythonpath(str(ref), str(ref / "xtorch" / "src")).split(__import__("os").pathsep)
    assert pp[0] == str(ref / "xtorch" / "src") and pp.count(str(ref / "xtorch" / "src")) == 1
    assert str(ref / "loomy" / "src") in pp and pp[-3].endswith("capture") and pp[-2].endswith("live") and pp[-1].endswith("perfkit")
    env = E.child_env(str(ref), base={"PATH": "x"})
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["GTDEBUG_REFERENCE_PATH"] == str(ref)


def test_reference_config_sources(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reference_project.toml").write_text("[reference]\npath = ''\n")
    r = E.reference_config(tmp_path, env={})
    assert not r["exists"] and "not configured" in r["problems"][0]
    ref = tmp_path / "checkout"
    ref.mkdir()
    r = E.reference_config(tmp_path, env={"GTDEBUG_REFERENCE_PATH": str(ref)})
    assert r["exists"] and r["source"] == "GTDEBUG_REFERENCE_PATH"
    (tmp_path / "config" / "reference_project.local.toml").write_text(f"[reference]\npath = {str(ref)!r}\n")
    assert E.reference_config(tmp_path, env={})["source"] == "config/reference_project.local.toml"


def test_last_json_from_a_log():
    log = 'noise\n{"a": 1}\nmore {not json}\n{\n "b": {"c": 2}\n}\ntrailing text\n'
    assert SC.last_json(log) == {"b": {"c": 2}}
    assert SC.last_json("no json here") is None


def test_s1_summaries():
    doc = {"rows": [{"seq": "a", "idx": i, "ego": i != 2, "gt": 250 if i == 3 else 10, "gt_capacity": 250}
                    for i in range(5)], "dts": [0.467, 0.466, 0.468, 4.0], "iterate_seconds": 2.0, "sequences": 1}
    s = SD.summarise_data(doc)
    assert s["frames"] == 5 and s["ego_present"] == 4 and s["frames_at_cap"] == 1 and s["gt_capacity"] == 250
    assert s["rate_hz"] == pytest.approx(1 / 0.4675, abs=1e-3) and s["frames_per_s"] == 2.5
    assert s["dt_hist"]["0.4-0.6 s (~2 Hz)"] == 3 and s["dt_hist"][">=3 s (0.25 Hz legacy)"] == 1
    assert SD.F58_EXIT[0][1] == "NOT_REPRODUCED" and SD.F58_EXIT[2][0] == "WARN"


def test_capture_command_shape():
    from val_helpers import runner  # pyrefly: ignore[missing-import]

    r = runner(Path("."), checkpoint="/c.ckpt", data_root="/d", overrides=["a.b=1"], python="/venv/python")
    r.shared["work_dir"] = "/ws/artifacts/runs/x"
    cmd = SC.capture_cmd(r, Path("/ws/artifacts/runs/x/cap"), "--level", "standard")
    assert cmd[:4] == ["/venv/python", "-B", "-m", "gtdebug_capture.run_capture"]
    i = cmd.index("--overrides")
    assert cmd[i + 1] == "a.b=1" and cmd[i + 2] == "--out"          # positional extras after the nargs list
    assert "--checkpoint" in cmd and "/c.ckpt" in cmd and cmd[-2:] == ["--level", "standard"]
    assert "--checkpoint" not in SC.capture_cmd(r, Path("/o"), checkpoint=False)


BASELINE = RUNS / "synthetic_baseline"
LONG_SEQ = "00fc5a5c1854ec22099e8187260a6359cb7ae0451cbd27c7d4f41e893912eef8_4183afcd64acb67"  # real Loomy-style id


def _long_seq_bundle(tmp_path: Path) -> Path:
    """synthetic_baseline's first sequence, renamed to an 80-char hash id, frames only (no tensors / images)."""
    man = json.loads((BASELINE / "manifest.json").read_text(encoding="utf-8"))
    seq = man["sequences"][0]
    old = seq["id"]
    seq["id"] = LONG_SEQ
    man["sequences"] = [seq]
    out = tmp_path / "runs" / "cap_standard"
    (out / "frames" / LONG_SEQ).mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    for f in (BASELINE / "frames" / old).glob("*.json"):
        fr = json.loads(f.read_text(encoding="utf-8"))
        fr["seq_id"] = LONG_SEQ
        fr.pop("tensors", None)
        for c in fr.get("cameras") or []:
            c["image"] = None
        (out / "frames" / LONG_SEQ / f.name).write_text(json.dumps(fr), encoding="utf-8")
    return out


@pytest.mark.skipif(not (BASELINE / "manifest.json").is_file(), reason="synthetic_baseline not generated")
def test_schema_scan_names_the_failing_rule_for_long_sequence_ids(tmp_path):
    run = _long_seq_bundle(tmp_path)
    assert B.open_with_store(run)["ok"], "an 80-char hash sequence id is valid"
    assert B.schema_scan(run)["bad_frames"] == 0
    frames = sorted((run / "frames" / LONG_SEQ).glob("*.json"))
    for f in frames[:2]:  # break two frames the same way
        fr = json.loads(f.read_text(encoding="utf-8"))
        fr["detections"] = [{"id": 1}]
        f.write_text(json.dumps(fr), encoding="utf-8")
    o = B.open_with_store(run)
    assert not o["ok"]
    msg = o["problems"][0]
    assert msg.startswith("SchemaError: detections[0]."), msg   # the rule first, not the 140-char path
    assert "…" in msg and LONG_SEQ not in msg
    scan = B.schema_scan(run)
    assert scan["bad_frames"] == 2 and scan["frames"] == len(frames)
    rules = {g["rule"]: g for g in scan["rules"]}
    assert rules["detections[i].query"]["frames"] == 2
    assert "2 of" in B.scan_text(scan)
