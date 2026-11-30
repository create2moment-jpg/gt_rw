"""Prototype: what the HTTP layer itself costs, and what a CPU-heavy request does to interactive latency.
Not wired into the product (uvicorn / FastAPI / hypercorn are not installed; nothing is installed).

Servers (both on 127.0.0.1, ports --port and --port + 1, never 8765):
  * ``threaded``  - stdlib ThreadingHTTPServer, HTTP/1.1 keep-alive, like backend/gtdebug_backend/server.py
  * ``asyncio``   - a minimal asyncio-streams HTTP/1.1 server (the event-loop model of uvicorn, without its C parser)

Measurements:
  1. small JSON (50 kB) and point payload (9.7 MB) latency with 6 concurrent keep-alive clients (a browser's
     per-host connection pool) and 32 clients;
  2. GIL contention: latency of the small JSON route while a pure-Python CPU job (a study-like loop) runs
     (a) in a thread of the same server process and (b) in a separate process (what parallel.py's pool does);
  3. wire size of the lidar payload: raw, zlib-1, byte-shuffled + zlib-1 (Blosc-like, stdlib + numpy).

    python -I -B tools/bench/proto_http.py [--port 8810] [--seconds 4]
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import http.client
import json
import multiprocessing as mp
import os
import statistics
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SMALL = json.dumps({"rows": [{"id": i, "score": i / 7, "center": [i, i * 2, 0.5]} for i in range(900)]}).encode()
BIG = os.urandom(16) * (9_683_616 // 16)


def burn(seconds: float) -> int:
    """Pure-Python loop (like the per-point study loops)."""
    t_end = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < t_end:
        for j in range(2000):
            n += j * j % 7
    return n


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # quiet
        pass

    def do_GET(self):
        if self.path.startswith("/burn"):
            burn(float(self.path.split("=")[1]))
            body = b"{}"
        else:
            body = BIG if self.path.startswith("/big") else SMALL
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            path = line.split()[1].decode()
            while (await reader.readline()) not in (b"\r\n", b""):
                pass
            body = BIG if path.startswith("/big") else SMALL
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: "
                         + str(len(body)).encode() + b"\r\n\r\n")
            writer.write(body)
            await writer.drain()
    except (ConnectionError, IndexError):
        pass
    finally:
        writer.close()


def _asyncio_server(port: int, ready: threading.Event, stop: threading.Event) -> None:
    async def main() -> None:
        srv = await asyncio.start_server(_handle, "127.0.0.1", port, backlog=128)
        ready.set()
        while not stop.is_set():
            await asyncio.sleep(0.1)
        srv.close()
        await srv.wait_closed()
    asyncio.run(main())


def load(port: int, path: str, clients: int, seconds: float) -> dict:
    lat: list[float] = []
    lock = threading.Lock()
    t_end = time.perf_counter() + seconds

    def worker() -> None:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        mine = []
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            c.request("GET", path)
            c.getresponse().read()
            mine.append((time.perf_counter() - t0) * 1000)
        c.close()
        with lock:
            lat.extend(mine)

    th = [threading.Thread(target=worker) for _ in range(clients)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    lat.sort()
    return {"requests": len(lat), "rps": round(len(lat) / seconds, 1), "p50_ms": round(lat[len(lat) // 2], 2),
            "p95_ms": round(lat[int(len(lat) * 0.95)], 2)}


def probe_latency(port: int, seconds: float) -> dict:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    lat = []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        c.request("GET", "/small")
        c.getresponse().read()
        lat.append((time.perf_counter() - t0) * 1000)
        time.sleep(0.02)
    c.close()
    return {"n": len(lat), "p50_ms": round(statistics.median(lat), 2), "p95_ms": round(sorted(lat)[int(len(lat) * 0.95)], 2),
            "max_ms": round(max(lat), 2)}


def wire_sizes() -> dict:
    try:
        import numpy as np
    except ImportError:
        return {}
    rng = np.random.default_rng(7)
    n = 400_000
    r = rng.uniform(2, 80, n)
    az = rng.uniform(-np.pi, np.pi, n)
    pts = np.stack([r * np.cos(az), r * np.sin(az), rng.normal(0, 1, n), rng.integers(0, 255, n)], 1).astype("<f4")
    raw = pts.tobytes()
    t0 = time.perf_counter()
    z = zlib.compress(raw, 1)
    tz = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    sh = np.frombuffer(raw, np.uint8).reshape(-1, 4).T.copy().tobytes()   # byte shuffle per float
    zs = zlib.compress(sh, 1)
    tzs = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    zlib.decompress(zs)
    tdz = (time.perf_counter() - t0) * 1000
    q = np.round(pts[:, :3] * 100).astype("<i2")   # 1 cm quantised xyz (+-327 m) as a lossy wire option
    return {"points": n, "raw_bytes": len(raw), "zlib1_bytes": len(z), "zlib1_ms": round(tz, 1),
            "shuffle_zlib1_bytes": len(zs), "shuffle_zlib1_ms": round(tzs, 1), "shuffle_unzlib_ms": round(tdz, 1),
            "i16_cm_xyz_bytes": int(q.nbytes + pts[:, 3:].astype(np.uint8).nbytes),
            "note": "synthetic xyz; real lidar (structured rings) compresses better than uniform noise"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument("--seconds", type=float, default=4.0)
    a = ap.parse_args()
    if 8765 in (a.port, a.port + 1):
        raise SystemExit("never 8765")
    out: dict = {"python": sys.version.split()[0], "platform": sys.platform, "cpus": os.cpu_count()}
    ts = TServer(("127.0.0.1", a.port), H)
    threading.Thread(target=ts.serve_forever, daemon=True).start()
    ready, stop = threading.Event(), threading.Event()
    th = threading.Thread(target=_asyncio_server, args=(a.port + 1, ready, stop), daemon=True)
    th.start()
    ready.wait(10)
    for name, port in (("threaded", a.port), ("asyncio", a.port + 1)):
        out[name] = {"small_c6": load(port, "/small", 6, a.seconds), "small_c32": load(port, "/small", 32, a.seconds),
                     "big_c6": load(port, "/big", 6, a.seconds)}
        print(name, json.dumps(out[name]), file=sys.stderr, flush=True)
    # GIL contention on the threaded server
    gil: dict = {"idle": probe_latency(a.port, a.seconds)}
    with cf.ThreadPoolExecutor(1) as ex:
        fut = ex.submit(lambda: http.client.HTTPConnection("127.0.0.1", a.port, timeout=120).request(
            "GET", f"/burn?s={a.seconds + 1}") or None)
        time.sleep(0.3)
        gil["cpu_job_in_server_thread"] = probe_latency(a.port, a.seconds)
        fut.result()
    time.sleep(1.5)
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=burn, args=(a.seconds + 1,))
    p.start()
    time.sleep(0.3)
    gil["cpu_job_in_other_process"] = probe_latency(a.port, a.seconds)
    p.join()
    out["gil"] = gil
    out["wire"] = wire_sizes()
    stop.set()
    ts.shutdown()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
