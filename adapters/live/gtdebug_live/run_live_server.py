"""Live what-if replay server (model machine). Run from the workspace root, never inside the reference::

    PYTHONPATH=adapters/capture:adapters/live python -B -m gtdebug_live.run_live_server \\
        --checkpoint /path/model.ckpt --sequences seq_a --max_frames 40 [--port 8790] [--output-root artifacts/live]

All ``run_capture`` options apply (config, data, device, precision); the live options are listed below. The server
binds 127.0.0.1 only (``--allow-remote-bind`` is the explicit override), writes only below ``--output-root`` (inside
the workspace, never in the reference) and checks the model weights after every intervention.
Defaults for host / port / output root come from ``config/live.toml`` ``[server]``.
"""
from __future__ import annotations

import argparse
import os
import sys
import tomllib
from pathlib import Path


def live_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(prog="gtdebug_live.run_live_server", add_help=False)
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--allow-remote-bind", dest="allow_remote_bind", action="store_true")
    p.add_argument("--output-root", dest="output_root", default=None)
    p.add_argument("--cache-device", dest="cache_device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="where cached FusionHeadInputs live between replays: auto = GPU within the hardware VRAM "
                        "budget, LRU to pinned host RAM, then disk (W29); cpu saves GPU memory; cuda = all on GPU")
    p.add_argument("--live-precision", dest="precision_mode", choices=["auto", "config", "bf16", "fp16", "fp32"],
                   default="auto", help="autocast: auto = the config's precision lowered to what the GPU supports")
    p.add_argument("--request-timeout", dest="request_timeout", type=float, default=None,
                   help="per-request timeout in s (default config/hardware.toml [live] request_timeout_s)")
    p.add_argument("--live-config", dest="live_config", default=None, help="default config/live.toml")
    p.add_argument("--verbose", action="store_true")
    return p.parse_known_args(argv)


def server_defaults(path: Path) -> dict:
    d = {"host": "127.0.0.1", "port": 8790, "output_root": "artifacts/live", "allow_remote_bind": False}
    if path.is_file():
        with open(path, "rb") as f:
            d.update((tomllib.load(f).get("server") or {}))
    return d


def main(argv: list[str] | None = None) -> int:
    from gtdebug_capture import safety as cap_safety
    from gtdebug_capture.run_capture import parse_args

    la, rest = live_args(argv)
    layout = cap_safety.resolve_layout()
    ws = layout.output_root
    d = server_defaults(Path(la.live_config) if la.live_config else ws / "config" / "live.toml")
    host = la.host or d["host"]
    port = la.port if la.port is not None else int(d["port"])
    allow_remote = bool(la.allow_remote_bind or d.get("allow_remote_bind") is True)
    out = Path(la.output_root or d["output_root"])
    out = out if out.is_absolute() else ws / out

    from .safety import OutputRoot, check_bind_host

    check_bind_host(host, allow_remote)  # refuse before loading anything
    root = OutputRoot(out, reference=layout.reference, workspace_root=ws)
    root.root.mkdir(parents=True, exist_ok=True)
    args = parse_args(rest)
    if "--max_frames" in rest and not (args.max_frames and args.max_frames > 0):   # -1 = all frames is a capture option only
        raise SystemExit("--max_frames must be a positive number here (the server caches that many frames; -1 = all frames is "
                         "an eval-capture option)")
    from gtdebug_capture.scene_source import is_scene

    if is_scene(args):   # decision 0005: the server caches dataset sessions; scenes are a capture-only source for now
        raise SystemExit("--source scene is not supported by the What-if model server yet (use a capture with "
                         "--save-head-inputs and gtdebug_live.head_replay instead)")
    args.output_root_path = root.root
    args.cache_device = la.cache_device
    args.precision_mode = la.precision_mode
    if not args.checkpoint and not args.random_weights:
        raise SystemExit("--checkpoint is required (or --random_weights for plumbing tests)")

    from .model_engine import build_engine
    from .server import LiveServer
    from .sessions import SessionStore

    engine, meta = build_engine(args)
    timeout = la.request_timeout or float(engine.hw.get("request_timeout_s", 120))
    srv = LiveServer(SessionStore({"model": engine}), output_root=root, allow_remote=allow_remote, verbose=la.verbose,
                     request_timeout_s=timeout)
    httpd = srv.bind(host, port)
    print(f"gtdebug live server ({meta['task_id']}) on http://{host}:{httpd.server_address[1]}/v1/  "
          f"output root {root.root}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())
