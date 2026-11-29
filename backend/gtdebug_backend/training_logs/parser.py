"""Training-log parser: Lightning CSV / generic CSV / JSONL -> one per-step table with classified columns.

Lightning (``xtorch/src/xtorch/training/runner.py:462-464``: ``CSVLogger(log_dir / "csv", name=...)``) writes
``<log_dir>/csv/<name>/version_<n>/metrics.csv`` with the columns ``epoch``, ``step`` and one column per logged
metric; different ``log()`` calls of the same step may land in separate rows with empty cells, so rows are
merged by ``step``. Metric names follow ``<stage>_<name>`` (``xtorch/src/xtorch/training/metric_handling.py:22-49``)
with the UW loss names ``<task>/<subloss>/{unweighted_loss, weighted_loss, weighted_loss_no_reg,
uncertainty_weight_log_sigma}`` (``uncertainty_weighted_task_loss.py:203-206``), epoch means get ``_epoch``
(``training_module.py:413-427``), the LR monitor logs ``lr-<Optimizer>`` (``MM/configs/run.py:522``).

Robust to: missing columns, empty cells, ``nan``/``inf`` strings, non-numeric cells, rows without ``step``
(row index used), several ``version_N`` folders (concatenated, later wins), extra columns (kept as ``other``).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from dataclasses import dataclass, field

UW_KINDS = ("unweighted_loss", "weighted_loss_no_reg", "weighted_loss", "uncertainty_weight_log_sigma")
_KIND_ALIAS = {"unweighted_loss": "L", "weighted_loss": "weighted", "weighted_loss_no_reg": "no_reg",
               "uncertainty_weight_log_sigma": "s"}
_UW_RE = re.compile(r"^(?:(?P<stage>train|val|validation|test)_)?(?P<task>[^/]+)/(?P<sub>[^/]+)/"
                    r"(?P<kind>unweighted_loss|weighted_loss_no_reg|weighted_loss|uncertainty_weight_log_sigma)"
                    r"(?:_step)?$")
_TOTALS = {"total_loss": "total", "weighted_total_loss": "total", "unweighted_total_loss": "total_unweighted",
           "weighted_total_loss_no_reg": "total_no_reg"}
_TASK_TOTAL_RE = re.compile(r"^(?:train_)?(?P<task>[^/]+)/(?P<kind>weighted_task_loss_no_reg|unweighted_task_loss)$")
_STEP_KEYS = ("step", "global_step", "trainer/global_step", "iteration", "iter", "Step")
_LR_RE = re.compile(r"^(?:train[_/])?(lr(-[\w./-]+)?|learning_rate|lr_\w+)$", re.I)
_GRAD_RE = re.compile(r"grad(ient)?[_./-]?(2\.0_)?norm", re.I)
_NAN_RE = re.compile(r"(nan|non_?finite|invalid)[_/]?(grad|skip)|skipped_steps|nan_skip", re.I)
_GEN_SIGMA_RE = re.compile(r"^(?:train[_/])?(?:(?P<a>.+?)[/_](?:uw_)?log_?sigma|log_?sigma[/_](?P<b>.+))$", re.I)
_GEN_LOSS_RE = re.compile(r"^(?:train[_/])?(?:loss[/_](?P<a>.+)|(?P<b>.+?)_loss)$", re.I)
NAN_WARNING = "There are invalid gradients for"  # MM/modules/training.py:266-269


def _num(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)  # accepts nan, inf, -inf
    except ValueError:
        return None


@dataclass
class TrainingLog:
    name: str
    path: str
    files: list[str] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    cols: dict[str, list] = field(default_factory=dict)          # per-step columns aligned with steps
    epoch_cols: dict[str, list] = field(default_factory=dict)    # "<name>_epoch" -> [(step, value)]
    meta: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    nan_warnings: int | None = None                               # text-log count of NAN_WARNING lines
    skipped_cells: int = 0
    classification: dict = field(default_factory=dict)

    def series(self, col: str) -> tuple[list[int], list[float]]:
        """Finite (step, value) pairs of one column."""
        vals = self.cols.get(col) or []
        st, vs = [], []
        for s, v in zip(self.steps, vals):
            if v is not None and math.isfinite(v):
                st.append(s)
                vs.append(v)
        return st, vs

    def summary(self) -> dict:
        c = self.classification
        return {"name": self.name, "rows": len(self.steps), "columns": len(self.cols),
                "first_step": self.steps[0] if self.steps else None, "last_step": self.steps[-1] if self.steps else None,
                "sublosses": len(c.get("sublosses", {})), "tasks": sorted({v["task"] for v in c.get("sublosses", {}).values()}),
                "has_log_sigma": any("s" in v["cols"] for v in c.get("sublosses", {}).values()),
                "has_lr": bool(c.get("lr")), "has_grad_norm": bool(c.get("grad_norm")),
                "has_epoch": "epoch" in self.cols, "profile": (self.meta or {}).get("profile"),
                "description": (self.meta or {}).get("description"), "synthetic": bool((self.meta or {}).get("synthetic")),
                "files": [os.path.relpath(f, self.path) for f in self.files], "notes": self.notes[:20]}


# ---------------------------------------------------------------------------------------------- reading
def _read_csv(path: str):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rd = csv.DictReader(f)
        for row in rd:
            yield {k.strip(): v for k, v in row.items() if k is not None}


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _read_jsonl(path: str, notes: list[str]):
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                notes.append(f"{os.path.basename(path)}:{i + 1}: not JSON, skipped")
                continue
            if isinstance(obj, dict):
                yield _flatten(obj)


def find_files(log_dir: str, max_depth: int = 6) -> dict[str, list[str]]:
    """{'metrics': [...metrics.csv], 'csv': [...], 'jsonl': [...], 'text': [...]} under log_dir."""
    out: dict[str, list[str]] = {"metrics": [], "csv": [], "jsonl": [], "text": []}
    base = os.path.abspath(log_dir)
    for root, dirs, files in os.walk(base):
        depth = os.path.relpath(root, base).count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
        dirs.sort()
        for fn in sorted(files):
            p = os.path.join(root, fn)
            low = fn.lower()
            if low == "metrics.csv":
                out["metrics"].append(p)
            elif low.endswith(".csv"):
                out["csv"].append(p)
            elif low.endswith((".jsonl", ".ndjson")):
                out["jsonl"].append(p)
            elif low.endswith((".log", ".txt")) and low not in ("readme.txt",):
                out["text"].append(p)
    def vkey(p):  # version_2 after version_10? sort numerically
        m = re.search(r"version_(\d+)", p)
        return (int(m.group(1)) if m else -1, p)
    out["metrics"].sort(key=vkey)
    return out


def is_log_dir(path: str) -> bool:
    f = find_files(path, max_depth=6)
    return bool(f["metrics"] or f["csv"] or f["jsonl"])


def load_log(log_dir: str, name: str | None = None) -> TrainingLog:
    """Parse every metrics file under ``log_dir`` into one TrainingLog."""
    log = TrainingLog(name=name or os.path.basename(os.path.normpath(log_dir)), path=os.path.abspath(log_dir))
    meta_p = os.path.join(log_dir, "training_meta.json")
    if os.path.isfile(meta_p):
        try:
            with open(meta_p, encoding="utf-8") as f:
                log.meta = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            log.notes.append(f"training_meta.json unreadable: {e}")
    files = find_files(log_dir)
    sources = files["metrics"] or (files["csv"] + files["jsonl"])
    if files["metrics"] and (files["csv"] or files["jsonl"]):
        log.notes.append("metrics.csv found; other CSV/JSONL files ignored")
    if len(files["metrics"]) > 1:
        log.notes.append(f"{len(files['metrics'])} metrics.csv files (resumed run?) merged by step, later wins")
    rows_by_step: dict[int, dict] = {}
    epoch_cols: dict[str, dict[int, float]] = {}
    auto_step = 0
    for p in sources:
        log.files.append(p)
        it = _read_jsonl(p, log.notes) if p.lower().endswith((".jsonl", ".ndjson")) else _read_csv(p)
        try:
            for raw in it:
                step = None
                for k in _STEP_KEYS:
                    if k in raw:
                        v = _num(raw[k])
                        if v is not None and math.isfinite(v):
                            step = int(v)
                            break
                if step is None:
                    step = auto_step
                    if auto_step == 0:
                        log.notes.append(f"{os.path.basename(p)}: no step column, row index used")
                auto_step = step + 1
                row = rows_by_step.setdefault(step, {})
                for k, v in raw.items():
                    if k in _STEP_KEYS or not k:
                        continue
                    x = _num(v)
                    if x is None:
                        if v not in (None, ""):
                            log.skipped_cells += 1
                        continue
                    if k.endswith("_epoch") and k != "epoch":
                        epoch_cols.setdefault(k, {})[step] = x
                        continue
                    row[k] = x
        except (OSError, csv.Error, UnicodeDecodeError) as e:
            log.notes.append(f"{os.path.basename(p)}: read error {type(e).__name__}: {e}")
    for p in files["text"]:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                n = sum(1 for line in f if NAN_WARNING in line)
            log.nan_warnings = (log.nan_warnings or 0) + n
            log.files.append(p)
        except OSError:
            pass
    # drop rows that only carry epoch-level values
    steps = sorted(s for s, r in rows_by_step.items() if r)
    keys: list[str] = sorted({k for s in steps for k in rows_by_step[s]})
    log.steps = steps
    log.cols = {k: [rows_by_step[s].get(k) for s in steps] for k in keys}
    log.epoch_cols = {k: sorted(v.items()) for k, v in epoch_cols.items()}
    if log.skipped_cells:
        log.notes.append(f"{log.skipped_cells} non-numeric cells skipped")
    if not steps:
        log.notes.append("no per-step rows found")
    log.classification = classify(list(log.cols))
    return log


# ---------------------------------------------------------------------------------------------- classify
def classify(columns: list[str]) -> dict:
    """Classify column names.

    Returns {"sublosses": {sid: {"task", "name", "cols": {"L"|"weighted"|"no_reg"|"s": col}, "stage"}},
    "totals": {"total"|...: col}, "task_totals": {task: {kind: col}}, "lr": [cols], "grad_norm": [cols],
    "nan": [cols], "epoch": col|None, "generic": bool, "other": [cols], "val": [cols]}.
    """
    sub: dict[str, dict] = {}
    totals: dict[str, str] = {}
    task_totals: dict[str, dict] = {}
    lr, grad, nan, other, val = [], [], [], [], []
    used: set[str] = set()
    for c in columns:
        m = _UW_RE.match(c)
        if m:
            stage = m.group("stage") or "train"
            if stage != "train":
                val.append(c)
                used.add(c)
                continue
            sid = f"{m.group('task')}/{m.group('sub')}"
            d = sub.setdefault(sid, {"task": m.group("task"), "name": m.group("sub"), "cols": {}, "stage": stage})
            d["cols"][_KIND_ALIAS[m.group("kind")]] = c
            used.add(c)
            continue
        bare = c[6:] if c.startswith("train_") else c
        if bare in _TOTALS and (c.startswith("train_") or c == bare):
            totals.setdefault(_TOTALS[bare], c)
            used.add(c)
            continue
        m2 = _TASK_TOTAL_RE.match(c)
        if m2 and not c.startswith(("val_", "test_")):
            task_totals.setdefault(m2.group("task"), {})[m2.group("kind")] = c
            used.add(c)
            continue
        if c.startswith(("val_", "validation_", "test_", "val/")):
            val.append(c)
            used.add(c)
            continue
        if c == "epoch":
            used.add(c)
            continue
        if _LR_RE.match(c):
            lr.append(c)
            used.add(c)
        elif _NAN_RE.search(c):
            nan.append(c)
            used.add(c)
        elif _GRAD_RE.search(c):
            grad.append(c)
            used.add(c)
    generic = False
    if not sub:
        # generic layout: loss/<name> or <name>_loss, log_sigma/<name> or <name>/log_sigma
        for c in columns:
            if c in used:
                continue
            ms = _GEN_SIGMA_RE.match(c)
            if ms:
                n = ms.group("a") or ms.group("b")
                sub.setdefault(f"task/{n}", {"task": "task", "name": n, "cols": {}, "stage": "train"})["cols"]["s"] = c
                used.add(c)
        for c in columns:
            if c in used:
                continue
            ml = _GEN_LOSS_RE.match(c)
            if ml:
                n = ml.group("a") or ml.group("b")
                if n in ("total", "train", "weighted_total", "unweighted_total"):
                    totals.setdefault("total", c)
                    used.add(c)
                    continue
                d = sub.setdefault(f"task/{n}", {"task": "task", "name": n, "cols": {}, "stage": "train"})
                d["cols"].setdefault("L", c)
                used.add(c)
        if "loss" in columns and "total" not in totals:
            totals["total"] = "loss"
            used.add("loss")
        generic = bool(sub)
        # drop sigma-only generic entries that never got a loss
    # grad-norm preference: before_clip / total first; per-module norms are 'other'
    grad_sorted = sorted(grad, key=lambda c: (0 if ("before" in c or "total" in c) else 1 if c.count("/") == 0 else 2, c))
    grad_main = [c for c in grad_sorted if "before" in c or "total" in c or c.count("/") == 0][:1] or grad_sorted[:1]
    other = [c for c in columns if c not in used and c not in grad]
    return {"sublosses": sub, "totals": totals, "task_totals": task_totals, "lr": sorted(lr), "grad_norm": grad_main,
            "grad_norm_all": grad_sorted, "nan": sorted(nan), "epoch": "epoch" if "epoch" in columns else None,
            "generic": generic, "other": other, "val": sorted(val)}


# ---------------------------------------------------------------------------------------------- discovery
def discover_logs(root: str) -> list[str]:
    """Log folders directly under ``root`` (each immediate sub-folder that contains metrics files)."""
    if not os.path.isdir(root):
        return []
    out = []
    for n in sorted(os.listdir(root)):
        p = os.path.join(root, n)
        if os.path.isdir(p) and not n.startswith((".", "_")) and is_log_dir(p):
            out.append(n)
    return out
