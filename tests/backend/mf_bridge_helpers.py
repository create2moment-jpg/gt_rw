"""Fixtures of the Model Forensic bridge tests: a fake MF folder and a fake ``mf`` program (a small python script). MF itself is never run."""
from __future__ import annotations

import json
import os
import sys

import helpers

WS = helpers.WS

# What the real ``mf download`` prints (cli/runs.py): "<n> files (<m> already cached, <k> failed)" and "run folder: <root>"; exit 2 + "error [code]: message"
# on a MF error. FAKE_MF_MODE: ok | fail | partial | noop | hang | hangchild (spawns a sleeping grandchild, pid in child.pid) | leak | flood.
FAKE_MF = r'''
import json, os, sys, time
args = sys.argv[1:]
mode = os.environ.get("FAKE_MF_MODE", "ok")
here = os.getcwd()
with open(os.path.join(here, "argv.log"), "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"argv": args, "cwd": here, "bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE")}) + "\n")
if args[:1] == ["--help"]:
    print("Usage: mf [OPTIONS] COMMAND [ARGS]...")
    sys.exit(1 if mode == "badhelp" else 0)
if args[:1] == ["doctor"]:
    print("doctor ok", " ".join(args[1:]))
    sys.exit(1 if mode == "baddoctor" else 0)
if args[:1] == ["download"] and "--plan" in args:
    print("  checkpoint_only      21 files       2012.3 MB  cached 3")
    print("  configs               2 files          0.1 MB (+1 unknown size)  cached 0")
    sys.exit(1 if mode == "badplan" else 0)
if args[:1] != ["download"]:
    print("error [usage]: only download is expected here", file=sys.stderr)
    sys.exit(2)
run, profile = args[1], args[args.index("--profile") + 1]
backend, _, rid = run.rpartition(":")
backend = backend or "ws1"
art = os.environ.get("FAKE_MF_ARTIFACTS") or os.path.join(here, ".mf", "artifacts")
root = os.path.join(art, "runs", backend, rid)
if mode == "hangchild":
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    with open(os.path.join(here, "child.pid"), "w", encoding="utf-8") as fh:
        fh.write(str(child.pid))
    print("child started", flush=True)
    time.sleep(120)
if mode == "hang":
    print("starting", flush=True)
    time.sleep(120)
if mode == "fail":
    print("INFO model_forensic: connecting", file=sys.stderr)
    print("error [not_found]: run not found in the workspace", file=sys.stderr)
    sys.exit(2)
if mode == "leak":
    print("Authorization: Bearer abcdefghijklmnop12345")
    print("token=supersecretvalue1 and sig=abcdef123456")
    print("env value is " + os.environ["FAKE_SECRET_TOKEN"])
if mode == "flood":
    for i in range(30000):
        print("x" * 100 + str(i))
files = []
if mode != "noop":
    if profile == "checkpoint_only":
        files = [("stage_output/checkpoints/last.ckpt", b"CKPT")]
        for i in range(int(os.environ.get("FAKE_MF_EPOCHS", "0"))):      # a pipeline run: every epoch, under its stage
            files.append(("stages/train/stage_output/checkpoints/epoch=%d-step=%d.ckpt" % (i, (i + 1) * 100), b"CKPT" * (i + 1)))
    elif profile == "configs":
        files = [("summaries/train/composed_config.yaml", b"a: 1\n"), ("summaries/evaluate_torch_offline/composed_config.yaml", b"b: 2\n")]
mpath = os.path.join(root, "download_manifest.json")
os.makedirs(root, exist_ok=True)
doc = {"run": backend + ":" + rid, "updated_at": "2026-12-20T10:00:00+00:00", "files": []}
if os.path.exists(mpath):
    with open(mpath, encoding="utf-8") as fh:
        doc = json.load(fh)
for rel, data in files:
    full = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "wb") as fh:
        fh.write(data)
    doc["files"].append({"remote": {"run": backend + ":" + rid, "stage": None, "path": rel}, "local_path": "/some/other/machine/" + rel,
                         "rel_path": rel, "sha256": "0" * 64, "size_bytes": len(data), "kind": "x", "from_cache": False})
with open(mpath, "w", encoding="utf-8") as fh:
    json.dump(doc, fh)
print(str(len(files)) + " files (0 already cached, " + ("1" if mode == "partial" else "0") + " failed)")
print("run folder: " + root + "   (paths below are relative to it)")
sys.exit(0)
'''


def make_mf_folder(parent: str, name: str = "model_forensic_pipeline_v2", version: str = "9.9.9") -> str:
    """A folder that looks like a Model Forensic checkout (backend/pyproject.toml, backend/src/model_forensic)."""
    root = os.path.join(parent, name)
    os.makedirs(os.path.join(root, "backend", "src", "model_forensic"), exist_ok=True)
    with open(os.path.join(root, "backend", "pyproject.toml"), "w", encoding="utf-8") as fh:
        fh.write(f'[project]\nname = "model-forensic"\nversion = "{version}"\n')
    return root


def make_fake_mf(folder: str) -> str:
    """The JSON-list ``mf.command`` that runs the fake program with this python (works on Windows and Linux)."""
    script = os.path.join(os.path.dirname(folder), "fake_mf.py")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(FAKE_MF)
    return json.dumps([sys.executable, "-I", "-B", script])


def argv_log(folder: str) -> list[dict]:
    p = os.path.join(folder, "argv.log")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]
