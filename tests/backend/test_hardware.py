"""Hardware detector + policy (W29): nvidia-smi parsing, cgroup limits, tiers, recommendation math, precision rules,
CLI. Everything runs on fakes (captured nvidia-smi outputs, fake /proc and /sys files)."""
from __future__ import annotations

import io
import json
import subprocess
from contextlib import redirect_stdout

import pytest
from gtdebug_backend import hardware as H
from gtdebug_backend.hardware import __main__ as CLI
from gtdebug_backend.hardware import detect as D
from gtdebug_backend.hardware import policy as P

GiB = 1024 ** 3
MiB = 1024 ** 2

A6000 = "0, NVIDIA RTX A6000, 49140, 3060, 46080, 8.6, 3, 550.54.14, 4, 16\n"
A3000 = "0, NVIDIA RTX A3000 12GB Laptop GPU, 12288, 688, 11600, 8.6, 0, 536.25, 4, 8\n"
M40 = "0, Tesla M40 24GB, 22945, 0, 22945, 5.2, 0, 470.82.01, 3, 16\n"
GTX980_OLD = "0, GeForce GTX 980, 4096, 300, 3796, 5, 390.48\n"     # fallback query (no compute_cap)
MULTI = ("0, NVIDIA RTX A6000, 49140, 40000, 9140, 8.6, 97, 550.54.14, 4, 16\n"
         "1, NVIDIA RTX A6000, 49140, 1000, 48140, 8.6, 0, 550.54.14, 4, 16\n")
GARBLED = ("0, NVIDIA RTX A6000, 49140, 3060\n"            # too few fields
           "x, ???, , , , , , , ,\n"                          # no index
           "1, NVIDIA RTX A6000, [N/A], 0, 0, 8.6, 0, 550, 4, 16\n"   # no memory.total
           "2, NVIDIA RTX A6000, 49140, [N/A], 46080, [N/A], [N/A], [N/A], [N/A], [N/A]\n")


class FakeProbe(D.Probe):
    def __init__(self, *, platform="linux", files=None, smi=None, smi_rc=0, smi_err="", fallback=None, env=None,
                 cpus=32, affinity=None, disk=(2000 * GiB, 1500 * GiB), dev=(259, 1), real="", winmem=None,
                 wincores=None, which=True, smi_exc=None):
        super().__init__(env or {})
        self._platform, self.files, self.smi, self.smi_rc, self.smi_err = platform, files or {}, smi, smi_rc, smi_err
        self.fallback, self.cpus, self.aff, self.disk, self.dev, self.real = fallback, cpus, affinity, disk, dev, real
        self.winmem, self.wincores, self._which, self.smi_exc = winmem, wincores, which, smi_exc
        self.calls: list[list[str]] = []

    @property
    def platform(self):
        return self._platform

    def read(self, path):
        return self.files.get(path)

    def which(self, name):
        return "/usr/bin/nvidia-smi" if self._which else None

    def run(self, argv, timeout):
        self.calls.append(argv)
        if self.smi_exc:
            raise self.smi_exc
        if "compute_cap" not in argv[1] and self.fallback is not None:
            return 0, self.fallback, ""
        return self.smi_rc, self.smi or "", self.smi_err

    def cpu_count(self):
        return self.cpus

    def affinity(self):
        return self.aff

    def disk_usage(self, path):
        return self.disk

    def stat_dev(self, path):
        return self.dev

    def realpath(self, path):
        return self.real or path

    def windows_memory(self):
        return self.winmem

    def windows_physical_cores(self):
        return self.wincores

    def windows_cpu_model(self):
        return "Intel(R) N95"

    def release(self):
        return "test"


def meminfo(total_gib: float, avail_gib: float) -> str:
    return f"MemTotal: {int(total_gib * 1024 * 1024)} kB\nMemFree: 1000 kB\nMemAvailable: {int(avail_gib * 1024 * 1024)} kB\n"


def cpuinfo(physical: int, threads: int) -> str:
    out = []
    for i in range(threads):
        out.append(f"processor\t: {i}\nmodel name\t: AMD Ryzen Threadripper PRO 5955WX\nphysical id\t: 0\n"
                   f"core id\t\t: {i % physical}\ncpu cores\t: {physical}\n")
    return "\n".join(out) + "\n"


def workstation(**kw) -> FakeProbe:
    files = {"/proc/meminfo": meminfo(128, 120), "/proc/cpuinfo": cpuinfo(16, 32), "/proc/version": "Linux 6.8 ubuntu",
             "/sys/dev/block/259:1/queue/rotational": "0\n", "/sys/dev/block/259:1/queue/hw_sector_size": "512\n",
             "/proc/mounts": "/dev/nvme0n1p2 / ext4 rw 0 0\n"}
    files.update(kw.pop("files", {}))
    kw.setdefault("real", "/sys/devices/pci0000:00/nvme/nvme0/nvme0n1/nvme0n1p2")
    return FakeProbe(files=files, smi=kw.pop("smi", A6000), **kw)


def mini_pc_windows() -> FakeProbe:
    return FakeProbe(platform="win32", cpus=4, winmem=(16946995200, 3 * GiB), wincores=4, which=False,
                     disk=(330 * GiB, 128 * GiB))


POLICY = P.load_policy(measured=False)   # the repo's config/hardware.toml (placeholder estimates, any machine)


def report(probe: FakeProbe, env=None) -> dict:
    prof = D.detect(probe, cache_root="/home/u/.cache/gt_workbench")
    return {"profile": prof, **P.recommend(prof, POLICY, env=env or {})}


def val(rep: dict, key: str):
    return rep["recommendations"][key]["value"]


# ---------------------------------------------------------------------------------------------------- nvidia-smi


def test_parse_a6000():
    gpus, probs = D.parse_nvidia_smi(A6000)
    assert probs == []
    g = gpus[0]
    assert (g["index"], g["name"], g["memory_total_mb"], g["memory_free_mb"]) == (0, "NVIDIA RTX A6000", 49140, 46080)
    assert g["compute_cap"] == 8.6 and g["compute_cap_source"] == "nvidia-smi"
    assert (g["utilization_pct"], g["driver_version"], g["pcie_gen"], g["pcie_width"]) == (3, "550.54.14", 4, 16)


def test_parse_laptop_and_maxwell():
    g = D.parse_nvidia_smi(A3000)[0][0]
    assert g["memory_total_mb"] == 12288 and g["compute_cap"] == 8.6
    m = D.parse_nvidia_smi(M40)[0][0]
    assert m["compute_cap"] == 5.2


def test_old_driver_falls_back_and_infers_cc_from_name():
    pr = FakeProbe(smi="", smi_rc=2, smi_err='Field "compute_cap" is not a valid field to query.', fallback=GTX980_OLD)
    out = D.detect_gpus(pr)
    assert len(pr.calls) == 2 and "fallback" in out["gpu_source"]
    g = out["gpus"][0]
    assert g["name"] == "GeForce GTX 980" and g["compute_cap"] == 5.2 and g["compute_cap_source"] == "name"
    assert g["pcie_gen"] is None and out["gpu_error"] is None


def test_multi_gpu_and_visible_devices():
    out = D.detect_gpus(FakeProbe(smi=MULTI))
    assert [g["index"] for g in out["gpus"]] == [0, 1]
    out = D.detect_gpus(FakeProbe(smi=MULTI, env={"CUDA_VISIBLE_DEVICES": "1"}))
    assert [g["index"] for g in out["gpus"]] == [1] and out["gpus"][0]["cuda_index"] == 0
    assert D.detect_gpus(FakeProbe(smi=MULTI, env={"CUDA_VISIBLE_DEVICES": ""}))["gpus"] == []
    assert D.detect_gpus(FakeProbe(smi=MULTI, env={"CUDA_VISIBLE_DEVICES": "-1"}))["gpus"] == []
    uu = D.detect_gpus(FakeProbe(smi=MULTI, env={"CUDA_VISIBLE_DEVICES": "GPU-abc"}))
    assert len(uu["gpus"]) == 2 and "UUID" in uu["visible_devices"]
    # the best GPU is the one with the most free memory
    prof = D.detect(workstation(smi=MULTI))
    best = P.best_gpu(prof, POLICY)
    assert best is not None and best["index"] == 1


def test_no_gpu_and_failures():
    assert D.detect_gpus(FakeProbe(which=False))["gpus"] == []
    assert "not found" in D.detect_gpus(FakeProbe(which=False))["gpu_error"]
    to = D.detect_gpus(FakeProbe(smi_exc=subprocess.TimeoutExpired("nvidia-smi", 5)))
    assert to["gpus"] == [] and "timed out" in to["gpu_error"]
    drv = D.detect_gpus(FakeProbe(smi="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver",
                                  smi_rc=9))
    assert drv["gpus"] == [] and "exit 9" in drv["gpu_error"]


def test_garbled_lines_are_skipped():
    gpus, probs = D.parse_nvidia_smi(GARBLED)
    assert [g["index"] for g in gpus] == [2]
    assert gpus[0]["memory_used_mb"] == 49140 - 46080 and gpus[0]["compute_cap"] == 8.6   # cc from the name
    assert len(probs) == 3
    g, _ = D.parse_nvidia_smi("0, NVIDIA RTX A6000, with, commas, 49140, 0, 49140, 8.6, 0, 550, 4, 16")
    assert g[0]["name"] == "NVIDIA RTX A6000, with, commas"


# ---------------------------------------------------------------------------------------------------- CPU / RAM / disk


def test_cgroup_limits():
    pr = workstation(files={"/sys/fs/cgroup/cpu.max": "200000 100000\n", "/sys/fs/cgroup/memory.max": str(8 * GiB),
                            "/sys/fs/cgroup/memory.current": str(1 * GiB)}, affinity=12)
    cpu = D.detect_cpu(pr)
    assert cpu["cgroup_quota"] == 2.0 and cpu["effective"] == 2 and cpu["affinity"] == 12 and cpu["physical"] == 16
    ram = D.detect_ram(pr)
    assert ram["total_bytes"] == 8 * GiB and ram["available_bytes"] == 7 * GiB and ram["cgroup_limit_bytes"] == 8 * GiB
    unl = workstation(files={"/sys/fs/cgroup/cpu.max": "max 100000\n", "/sys/fs/cgroup/memory.max": "max\n"})
    assert D.detect_cpu(unl)["effective"] == 32 and D.detect_ram(unl)["cgroup_limit_bytes"] is None
    v1 = workstation(files={"/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "150000", "/sys/fs/cgroup/cpu/cpu.cfs_period_us":
                            "100000"})
    assert D.detect_cpu(v1)["effective"] == 2


def test_disk_classes():
    prof = D.detect(workstation())
    assert prof["disk"]["speed_class"] == "nvme" and prof["disk"]["hw_sector_size"] == 512
    sata = workstation(real="/sys/devices/pci/ata1/host0/target0/0:0:0:0/block/sda/sda1",
                       files={"/sys/dev/block/259:1/queue/rotational": None,
                              "/sys/dev/block/259:1/../queue/rotational": "0"})
    sata.files = {k: v for k, v in sata.files.items() if v is not None}
    d = D.detect(sata)["disk"]
    assert d["speed_class"] == "ssd" and d["device"] == "sda1" and d["rotational"] is False
    hdd = workstation(real="/sys/block/sdb", files={"/sys/dev/block/259:1/queue/rotational": "1"})
    assert D.detect(hdd)["disk"]["speed_class"] == "hdd"
    nfs = workstation(files={"/proc/mounts": "srv:/x /data nfs4 rw 0 0\n"})
    assert D.detect(nfs, cache_root="/data/cache")["disk"]["speed_class"] == "network"
    wsl = workstation(files={"/proc/version": "Linux 5.15 microsoft-standard-WSL2"})
    p = D.detect(wsl, cache_root="/mnt/c/Users/u/cache")
    assert p["os"]["wsl"] and p["disk"]["speed_class"] == "network"
    assert D.detect(mini_pc_windows())["disk"]["speed_class"] == "unknown"


def test_windows_mini_pc_profile():
    p = D.detect(mini_pc_windows())
    assert p["os"]["name"] == "windows" and p["cpu"]["physical"] == 4 and p["cpu"]["effective"] == 4
    assert p["ram"]["total_bytes"] == 16946995200 and p["gpus"] == []


# ---------------------------------------------------------------------------------------------------- tiers + rules


def test_tier_selection():
    assert report(workstation())["tier"] == "workstation_gpu"
    lap = FakeProbe(files={"/proc/meminfo": meminfo(32, 24), "/proc/cpuinfo": cpuinfo(8, 16)}, smi=A3000, cpus=16)
    assert report(lap)["tier"] == "laptop_gpu"
    assert report(mini_pc_windows())["tier"] == "light"
    nogpu = FakeProbe(files={"/proc/meminfo": meminfo(64, 50), "/proc/cpuinfo": cpuinfo(8, 16)}, which=False, cpus=16)
    assert report(nogpu)["tier"] == "cpu_only"
    small = workstation(files={"/proc/meminfo": meminfo(32, 30)})   # A6000 but only 32 GB RAM: not a workstation
    assert report(small)["tier"] == "laptop_gpu"
    assert report(workstation(), env={"GTWB_HARDWARE_TIER": "light"})["tier"] == "light"


def test_a6000_128gb_recommendations():
    r = report(workstation())
    assert r["tier"] == "workstation_gpu"
    assert val(r, "gpu.vram_budget_mb") == 36864
    assert "48 GB VRAM, 45 GB free -> budget 36 GB (80%)" in r["recommendations"]["gpu.vram_budget_mb"]["reason"]
    assert val(r, "gpu.replay_batch") == 32
    assert val(r, "gpu.resident_frames") == (36864 - 32 * 768) // 96
    assert val(r, "gpu.precision") == "bf16" and val(r, "gpu.torch_compile") is True and val(r, "gpu.streams") == 2
    assert val(r, "gpu.pinned_host_mb") == int(128 * 1024 * 0.15)
    assert val(r, "resources.ram.max_mb") == 65536
    assert val(r, "server.workers") == 24 and val(r, "studies.workers") == 8
    # data on the local NVMe: shallow RAM read-ahead, many parallel readers, mmap, no copy of local sources
    assert (val(r, "resources.prefetch.frames_ahead"), val(r, "resources.prefetch.frames_behind")) == (2, 1)
    assert val(r, "resources.prefetch.workers") == 8
    assert val(r, "resources.io.prefer_mmap") is True and val(r, "resources.sources.cache_local_sources") is False
    assert val(r, "synth.default_scale") == "real" and val(r, "player.warm.depth") == 2
    assert all(v["reason"] for v in r["recommendations"].values())


def test_mini_pc_light_recommendations():
    r = report(mini_pc_windows())
    assert r["tier"] == "light"
    mb = val(r, "resources.ram.max_mb")
    assert mb == ((3 * 1024 - 1024) // 64) * 64 and mb <= 3072          # available - 1 GB headroom
    assert val(r, "server.workers") == 2 and val(r, "server.process_workers") == 1
    assert val(r, "gpu.vram_budget_mb") == 0 and val(r, "gpu.precision") == "fp32" and val(r, "gpu.replay_batch") == 1
    assert val(r, "synth.default_scale") == "tiny" and val(r, "player.warm.depth") == 1
    assert val(r, "resources.prefetch.workers") == 1
    assert any("could not be confirmed to be on an SSD" in w for w in r["warnings"])


def test_rotational_cache_keeps_deep_prefetch_and_warns():
    hdd = workstation(real="/sys/block/sdb", files={"/sys/dev/block/259:1/queue/rotational": "1"})
    r = report(hdd)
    assert val(r, "resources.prefetch.frames_ahead") == 8 and val(r, "resources.prefetch.workers") == 1
    assert val(r, "resources.io.prefer_mmap") is False
    assert any("not on an SSD (hdd)" in w for w in r["warnings"])


def test_laptop_and_old_gpus():
    lap = FakeProbe(files={"/proc/meminfo": meminfo(32, 24), "/proc/cpuinfo": cpuinfo(8, 16)}, smi=A3000, cpus=16)
    r = report(lap)
    assert val(r, "gpu.vram_budget_mb") == int(11600 * 0.7) and val(r, "gpu.replay_batch") == 8
    m40 = FakeProbe(files={"/proc/meminfo": meminfo(64, 60), "/proc/cpuinfo": cpuinfo(8, 16)}, smi=M40, cpus=16)
    r = report(m40)
    assert r["tier"] == "laptop_gpu" and val(r, "gpu.precision") == "fp32" and val(r, "gpu.torch_compile") is False
    assert any("fp32" in w for w in r["warnings"])
    # fp32 rows count double
    assert val(r, "gpu.replay_batch") == min(8, int(22945 * 0.7) // (768 * 2))


@pytest.mark.parametrize("cc,want", [(9.0, "bf16"), (8.0, "bf16"), (7.5, "fp16"), (7.0, "fp16"), (6.1, "fp32"),
                                     (5.2, "fp32"), (None, "fp32")])
def test_precision_rules(cc, want):
    assert P.precision_for(cc)[0] == want


def test_clamp_precision():
    assert P.clamp_precision("bf16-mixed", 8.6)[0] == "bf16"
    assert P.clamp_precision("bf16-mixed", 7.5)[0] == "fp16"
    assert P.clamp_precision("16-mixed", 6.1)[0] == "fp32"
    assert P.clamp_precision("32", 8.6)[0] == "fp32"
    assert P.clamp_precision("16-mixed", 8.6)[0] == "fp16"


def test_compile_needs_linux():
    win = FakeProbe(platform="win32", cpus=16, winmem=(128 * GiB, 120 * GiB), wincores=16, smi=A6000)
    r = report(win)
    assert val(r, "gpu.torch_compile") is False and val(r, "gpu.precision") == "bf16"


def test_resident_frames_helper():
    assert P.resident_frames(36864, None, POLICY) == 384
    assert P.resident_frames(36864, 48 * MiB) == 768


def test_public_api_and_cli(monkeypatch):
    monkeypatch.setattr(D, "Probe", lambda env=None: workstation())
    D.clear_cache()
    try:
        recs = H.recommendations(refresh=True)
        assert recs["gpu.vram_budget_mb"]["value"] == 36864
        assert H.effective("gpu.replay_batch") == 32 and H.effective("gpu.replay_batch", explicit=4) == 4
        assert H.effective("no.such.key", default=7) == 7
        gs = H.gpu_status()
        assert gs["available"] and gs["gpus"][0]["memory_free_mb"] == 46080
        sd = H.synth_defaults()
        assert sd["scale"] == "real" and sd["frames"] == 450
        buf = io.StringIO()
        with redirect_stdout(buf):
            CLI.main(["--json"])
        doc = json.loads(buf.getvalue())
        assert doc["tier"] == "workstation_gpu" and doc["schema"] == "gtwb.hardware.report/1"
        buf = io.StringIO()
        with redirect_stdout(buf):
            CLI.main([])
        assert "Tier      workstation_gpu" in buf.getvalue()
        monkeypatch.setenv("GTWB_HARDWARE", "0")
        assert H.recommendations() == {}
    finally:
        D.clear_cache()


def test_detection_cache_ttl(monkeypatch):
    n = {"calls": 0}

    def factory():
        n["calls"] += 1
        return workstation()
    D.clear_cache()
    D.cached(60, probe_factory=factory)
    D.cached(60, probe_factory=factory)
    assert n["calls"] == 1
    D.cached(60, probe_factory=factory, refresh=True)
    assert n["calls"] == 2
    D.clear_cache()


def test_registry_ram_default_from_hardware(tmp_path, monkeypatch):
    from gtdebug_backend.resources import registry as R
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "hardware.toml").write_text("[apply]\nenabled = true\n")
    monkeypatch.setattr(H, "recommendations", lambda refresh=False: {
        "resources.ram.max_mb": {"value": 1234, "reason": "test"}, "resources.ram.min_free_mb": {"value": 600}})
    cfg = R.ResourceRegistry().configure(str(tmp_path))
    assert cfg["max_mb"] == 1234 and cfg["min_free_mb"] == 600 and cfg["source"] == "hardware (auto)"
    # an explicit cache.toml value wins over the hardware layer
    (tmp_path / "config" / "cache.toml").write_text("[ram]\nmax_mb = 77\nmin_free_mb = 100\n")
    assert R.ResourceRegistry().configure(str(tmp_path))["max_mb"] == 77
    st = R.registry.status()
    assert "gpu" in st and "guard" in st and st["guard"]["level"] in ("ok", "soft", "high", "shed")


def test_settings_layer_picks_up_recommendations():
    """The Settings registry (W25, another module) reads gtdebug_backend.hardware.recommendations() as its
    hardware layer; keys must match its declarations."""
    from gtdebug_backend.settings import registry as SR
    recs = report(workstation())["recommendations"]
    reg = SR.SettingsRegistry()
    reg.hardware_provider = lambda: recs
    schema = reg.schema()
    hw, note = reg.hardware()
    assert note is None
    for k in ("gpu.vram_budget_mb", "gpu.replay_batch", "gpu.precision", "gpu.torch_compile", "resources.ram.max_mb"):
        assert k in schema and k in hw, k
    assert reg.resolve()["gpu.vram_budget_mb"]["layers"]["hardware"] == 36864


# ---------------------------------------------------------------------------------------------------- measured values (W28)


def _measured_doc(**est) -> str:
    return json.dumps({"schema": P.MEASURED_SCHEMA, "measured_at": "2026-12-01T10:00:00", "estimates": est})


def test_measured_values_replace_placeholders(tmp_path, monkeypatch):
    monkeypatch.delenv("GTWB_HARDWARE_MEASURED", raising=False)
    toml = tmp_path / "hardware.toml"
    toml.write_text("[estimates]\nhead_input_mb_per_frame = 96\nreplay_mb_per_row = 768\n")
    assert "_measured" not in P.load_policy(toml)                       # no file: unchanged, no entry
    (tmp_path / P.MEASURED_FILE).write_text(_measured_doc(head_input_mb_per_frame=48.5, replay_mb_per_row=512,
                                                          unknown_key=3, frame_points_mb=-1))
    pol = P.load_policy(toml)
    assert pol["estimates"]["head_input_mb_per_frame"] == 48.5 and pol["estimates"]["replay_mb_per_row"] == 512
    assert pol["estimates"]["frame_points_mb"] == 48                     # invalid value ignored, placeholder kept
    m = pol["_measured"]
    assert sorted(m["keys"]) == ["head_input_mb_per_frame", "replay_mb_per_row"]
    assert sorted(m["ignored"]) == ["frame_points_mb", "unknown_key"] and m["error"] is None
    prof = D.detect(workstation(), cache_root="/home/u/.cache/gt_workbench")
    r = P.recommend(prof, pol)
    rec = r["recommendations"]
    assert rec["gpu.replay_batch"]["value"] == 32                        # 36864 / 512 -> capped at 32
    assert rec["gpu.resident_frames"]["value"] == int((36864 - 32 * 512) // 48.5)
    assert "measured 2026-12-01" in rec["gpu.resident_frames"]["reason"]
    assert r["measured"]["file"].endswith(P.MEASURED_FILE)
    # opt-outs: the keyword and the environment variable; the variable can also name another file
    assert P.load_policy(toml, measured=False)["estimates"]["head_input_mb_per_frame"] == 96
    monkeypatch.setenv("GTWB_HARDWARE_MEASURED", "off")
    assert P.load_policy(toml)["estimates"]["head_input_mb_per_frame"] == 96
    other = tmp_path / "other.json"
    other.write_text(_measured_doc(head_input_mb_per_frame=10))
    monkeypatch.setenv("GTWB_HARDWARE_MEASURED", str(other))
    assert P.load_policy(toml)["estimates"]["head_input_mb_per_frame"] == 10


@pytest.mark.parametrize("content", ["{not json", json.dumps({"schema": "other/1", "estimates": {}}),
                                     json.dumps({"schema": P.MEASURED_SCHEMA, "estimates": [1]})])
def test_measured_values_bad_file_is_reported_not_applied(tmp_path, monkeypatch, content):
    monkeypatch.delenv("GTWB_HARDWARE_MEASURED", raising=False)
    toml = tmp_path / "hardware.toml"
    toml.write_text("")
    (tmp_path / P.MEASURED_FILE).write_text(content)
    pol = P.load_policy(toml)
    assert pol["estimates"] == P.BUILTIN["estimates"] and pol["_measured"]["error"]
