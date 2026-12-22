"""The standalone Sensor Player (tools/dev/product_export.py --set player): the exported folders alone build a store from a synthetic recording,
start the player on 127.0.0.1 with nothing else switched on, and serve the page, the recording and its facts."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mini_dataset  # noqa: E402


def _export(dest: Path) -> None:
    spec = importlib.util.spec_from_file_location("product_export", WS / "tools" / "dev" / "product_export.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["product_export"] = mod
    spec.loader.exec_module(mod)
    assert mod.main([str(dest), "--set", "player", "--allow-dirty"]) == 0


class Player:
    def __init__(self, copy: Path, tmp: Path, env: dict[str, str]) -> None:
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("GTWB_", "GTDEBUG_", "PYTHONPATH"))}, "GTWB_SETTINGS_FILE": str(tmp / "user.toml"),
               "GTWB_CACHE_ROOT": str(tmp / "cache"), "PYTHONDONTWRITEBYTECODE": "1", **env}
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", str(copy / "backend" / "run_player.py"), "--port", "0", "--ephemeral"], cwd=tmp, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.lines: list[str] = []
        self.port = 0
        threading.Thread(target=self._pump, daemon=True).start()
        end = time.time() + 90
        while not self.port and time.time() < end and self.proc.poll() is None:
            time.sleep(0.1)
        assert self.port, "".join(self.lines)[-3000:]

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line)
            m = re.search(r"on http://127\.0\.0\.1:(\d+)", line)
            if m and not self.port:
                self.port = int(m.group(1))

    def request(self, path: str, method: str = "GET", body: dict | None = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)
        try:
            c.request(method, path, body=None if body is None else json.dumps(body), headers={"Content-Type": "application/json"} if body is not None else {})
            r = c.getresponse()
            raw = r.read()
            return r.status, json.loads(raw) if "json" in (r.getheader("Content-Type") or "") else raw
        finally:
            c.close()

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait(20)


def test_the_exported_player_runs_alone(tmp_path):
    copy, data, store = tmp_path / "p", mini_dataset.write(tmp_path / "d"), tmp_path / "s"
    _export(copy)
    for gone in ("adapters/capture", "commands", "docs", "tools", "tests", "artifacts", "modules/sensor_state/tests"):
        assert not (copy / gone).exists(), gone
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(copy / "modules" / m / "src") for m in ("sensor_state", "sensor_state_loomy")), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-B", "-m", "sensor_state", "build", "--plugin", "sensor_state_loomy", "--reader", "loomy", "--data", str(data), "--out", str(store), "--json"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    p = Player(copy, tmp_path, {})
    try:
        st, page = p.request("/")
        assert st == 200 and b"js/main.js" in page
        for f in ("js/main.js", "js/tabs/ext/player.js", "js/tabs/ext/sensor_state_layer.js", "js/components/ext/boxDraw.js"):
            assert p.request(f"/static/{f}")[0] == 200, f
        rows = {x["key"]: x["value"] for x in p.request("/api/settings")[1]["settings"]}
        assert rows["ui.single_tab"] == "player" and rows["solution.active"] == "player"
        plugins = {x["id"]: x["state"] for x in p.request("/api/plugins")[1]["plugins"]}
        assert plugins["sensor.player"] == plugins["task.sensor_state"] == plugins["integ.ref"] == "active" and plugins["app.aeb"] == plugins["task.insights"] == "disabled"
        assert p.request("/api/runs")[1] == [] and p.request("/api/x/sensor_state")[1]["store"]["state"] == "problem"          # the first start: ask for the folders
        st, saved = p.request("/api/settings", "PUT", {"values": {"sensor_state.store_folder": str(store), "sensor_state.dataset_folder": str(data), "sensor_state.split": "train"}})
        assert st == 200, saved
        assert p.request("/api/x/sensor_state")[1]["store"]["state"] == "ok"
        (run,) = p.request("/api/runs")[1]
        assert run["run_id"] == "original.train" and run["num_frames"] == 3
        seq = p.request("/api/runs/original.train/manifest")[1]["sequences"][0]["id"]
        st, frame = p.request(f"/api/runs/original.train/frames/{seq}/1")
        assert st == 200 and len(frame["gt"]) == 4
        assert p.request(f"/artifacts/original.train/{frame['cameras'][0]['image']}")[1].startswith(b"\xff\xd8\xff")
        assert p.request(f"/api/x/player/runs/original.train/frames/{seq}/1/points?sensor=lidar&fields=x,y,z")[1][:4] == b"GTPC"
        link = p.request(f"/api/x/sensor_state/link?run=original.train&seq={seq}")[1]
        assert link["ok"] and [f["index"] for f in link["frames"]] == [0, 1, 2] and link["lane"]["width_m"] == 3.5
        facts = p.request(f"/api/x/sensor_state/bundle?recording_key={link['recording_key']}&cols=camera_visibility,hidden_by_object_key,road_place")[1]
        by = {(r[facts["columns"].index("frame_index")], str(r[facts["columns"].index("track_id")])): dict(zip(facts["columns"], r, strict=True)) for r in facts["rows"]}
        assert by[(0, "22")]["camera_visibility"] == "hidden_by_traffic" and by[(0, "22")]["hidden_by_object_key"] == by[(0, "11")]["object_key"]
        assert by[(0, "33")]["road_place"] == "beside"
    finally:
        p.stop()


def test_the_player_listens_on_this_computer_only():
    r = subprocess.run([sys.executable, "-I", "-B", str(WS / "backend" / "run_player.py"), "--host", "0.0.0.0"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "127.0.0.1" in r.stderr


@pytest.mark.parametrize("option", ["--hos", "--ho", "--hos=0.0.0.0"])
def test_an_abbreviated_host_option_is_not_accepted_either(option):
    """argparse would read --hos as --host: the player would then listen on the network. It must exit at once instead of starting."""
    args = [option] if "=" in option else [option, "0.0.0.0"]
    r = subprocess.run([sys.executable, "-I", "-B", str(WS / "backend" / "run_player.py"), *args, "--port", "0", "--ephemeral"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "unrecognized arguments" in r.stderr
