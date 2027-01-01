"""The search for missing labels (``sensor_state missing-labels``): objects that several models see and no label explains. It may take minutes, so nothing but ``start`` begins it;
it runs in the background, one at a time with the other calculations, under a name of its own: another question of the same browser tab does not stop it.

Which models are asked is decided here: of every config the newest match set that fits, at most ``MOST`` configs. Two checkpoints of one config are one opinion.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound, StoreError
from . import linked as LK
from . import metrics_cli as CLI
from . import results as R
from .catalog import default_version, set_stamp
from .metrics_run import AnswerCache, Cancelled, Runner, TooSlow
from .settings import value

CLIENT = "missing_labels"
LEAST, MOST = 2, 5
DISTANCE_M = 2.0
LIMIT = "sensor_state.missing_labels_timeout_s"


@dataclass(frozen=True)
class Model:
    """One opinion: a config with its newest result. ``config``: its name, or the run family where the run does not name one."""

    config: str
    name: str
    match_set_id: str

    def doc(self) -> dict[str, str]:
        return {"name": self.name, "config": self.config}


@dataclass(frozen=True)
class Choice:
    """``match_again``: models that would count, but whose match set does not fit: run_id, name, reason."""

    version: str | None
    models: tuple[Model, ...]
    match_again: tuple[dict[str, str], ...]

    @property
    def digest(self) -> str:
        """The set of models, whatever the order, the night or the checkpoint: a new night of the same configs asks the same question."""
        return hashlib.sha256("|".join(["models/1", *sorted(m.config for m in self.models)]).encode("utf-8")).hexdigest()


def choose(root: Path) -> Choice:
    version = default_version(root)
    catalog = R._catalog(root)
    runs = {e["id"]: e for e in R._entries(root, "run", catalog)}
    fits: dict[str, Model] = {}
    old: dict[str, dict[str, str]] = {}
    for e in reversed(R._entries(root, "match", catalog)):
        try:
            match = R.brief(root, e, "match")
            run = R.brief(root, runs[str(match["run_id"])], "run")
            distances = R.distances(match)
        except (BadRequest, NotFound, KeyError, TypeError, ValueError):
            continue          # one damaged run hides only itself
        config = str(run.get("config_name") or run.get("run_family_id") or run["id"])
        name = " ".join(str(run.get("run_name") or "").split()) or run["id"][:12]
        reason = ("older_scene_facts" if match.get("dataset_version") != version else "ignore_areas" if match.get("ignore_areas") != "out"
                  else "distance" if not any(abs(d - DISTANCE_M) < 1e-9 for d in distances) else "")
        if reason:
            old.setdefault(config, {"run_id": run["id"], "name": name, "reason": reason})
        else:
            fits.setdefault(config, Model(config, name, e["id"]))
    return Choice(version, tuple(fits.values())[:MOST], tuple(d for c, d in old.items() if c not in fits))


class MissingLabels:
    """``root``: the store folder of the settings; runner and answers are those of all metrics."""

    def __init__(self, root: Callable[[], Path], runner: Runner, answers: AnswerCache) -> None:
        self._root, self._runner, self._answers = root, runner, answers
        self._lock = threading.Lock()
        self._chosen: tuple[tuple, Choice] | None = None
        self._job: dict[str, Any] = {"state": "idle"}

    def choice(self) -> Choice:
        root = self._root()
        stamp = (str(root), set_stamp(root), LK.link_stamp(root))
        with self._lock:
            if self._chosen is not None and self._chosen[0] == stamp:
                return self._chosen[1]
        got = choose(root)
        with self._lock:
            self._chosen = (stamp, got)
        return got

    def key(self) -> tuple:
        """Changes with the models asked and the scene facts, not with everything that is added to the store: the answer took minutes."""
        root, c = self._root(), self.choice()
        return ("missing_labels", str(root), LK.link_stamp(root), c.version, *(m.match_set_id for m in c.models))

    def answer(self) -> dict[str, Any] | None:
        """The last answer, when it still is the one; never calculates."""
        return self._answers.get(self.key())

    def state(self) -> dict[str, Any]:
        """``state``: needs_two_models | not_calculated | calculating (``seconds``, ``limit_s``) | ready | failed (``message``); always ``models`` and ``match_again``."""
        c, key = self.choice(), self.key()
        with self._lock:
            job = dict(self._job)
        about = {"models": [m.doc() for m in c.models], "match_again": list(c.match_again)}
        if job["state"] == "calculating":
            return {"state": "calculating", "seconds": round(time.monotonic() - job["began"], 1), "limit_s": job["limit_s"], **about}
        if len(c.models) < LEAST:
            return {"state": "needs_two_models", **about}
        if self._answers.get(key) is not None:
            return {"state": "ready", **about}
        if job["state"] == "failed" and job["key"] == key:
            return {"state": "failed", "message": job["message"], **about}
        return {"state": "not_calculated", **about}

    def start(self) -> dict[str, Any]:
        """Begin, unless it runs, is there already or cannot be asked; the answer is the state."""
        if self.state()["state"] not in ("not_calculated", "failed"):
            return self.state()
        CLI.module_source()          # refused here, not in the background
        root, c, key = self._root(), self.choice(), self.key()
        args = [*LK.store_args(root), *(f"--model={m.match_set_id}={m.name}" for m in c.models), "--json"]
        limit = float(value(LIMIT))
        with self._lock:
            if self._job["state"] != "calculating":
                self._job = {"state": "calculating", "began": time.monotonic(), "limit_s": int(limit)}
                threading.Thread(target=self._work, args=(key, args, limit), name="sensor-state-missing-labels", daemon=True).start()
        return self.state()

    def cancel(self) -> dict[str, Any]:
        self._runner.cancel(CLIENT)
        return self.state()

    def _work(self, key: tuple, args: list[str], limit: float) -> None:
        end: dict[str, Any] = {"state": "idle"}
        try:
            self._answers.put(key, self._runner.run(CLIENT, CLI.command(CLI.MISSING_LABELS, *args), limit))
        except Cancelled:
            pass
        except TooSlow:
            end = {"state": "failed", "key": key, "message": f"Stopped after {limit:g} s without an answer. Raise the time limit of the search for missing labels in the settings ({LIMIT}), then start it again."}
        except StoreError as e:
            end = {"state": "failed", "key": key, "message": e.message}
        except Exception as e:          # a thread: the page must learn that it ended
            end = {"state": "failed", "key": key, "message": f"{type(e).__name__}: {e}"}
        with self._lock:
            self._job = end
