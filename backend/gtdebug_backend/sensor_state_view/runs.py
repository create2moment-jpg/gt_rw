"""The original dataset as a run of the workbench (data module ``runs``, contract ``api.protocols.RunProvider``).

One run per dataset split (``original.<split>``), made by ``store_virtual.VirtualRun`` from the integration's ``RecordingSource``. It is
on offer while the feature is on and a dataset folder is set; a folder that cannot be read shows up in the run list with the reason.
A changed dataset (``RecordingSource.version``, looked at every few seconds) gives a new run, so no cache can serve old data.
"""
from __future__ import annotations

import threading
import time

from ..api.errors import SchemaError, StoreError
from ..api.protocols import RecordingSource
from ..store_virtual import VirtualRun, set_points_budget
from . import scene as S
from .settings import MIN_CACHE_MB, value

PREFIX = "original."
CHECK_S = 5.0                 # at most this often the dataset is asked for its version
SOURCE = S.SourceHolder()
_lock = threading.Lock()
_open: dict[str, tuple[tuple[str, str], str, VirtualRun]] = {}     # run key -> (folder and split, version, run)
_checked: dict[str, float] = {}


def _config() -> tuple[str, str] | None:
    """(folder, split) while the run is on offer."""
    folder, split = str(value("sensor_state.dataset_folder") or "").strip(), str(value("sensor_state.split") or "").strip()
    return (folder, split) if value("sensor_state.enabled") and folder and split else None


def run_keys() -> list[str]:
    cfg = _config()
    return [PREFIX + cfg[1]] if cfg is not None and S.provider() is not None else []


def get(run_key: str) -> VirtualRun | None:
    cfg = _config()
    if cfg is None or run_key != PREFIX + cfg[1]:
        return None
    set_points_budget(max(MIN_CACHE_MB, int(value("sensor_state.cache_mb"))) * 2**20)
    now = time.monotonic()
    with _lock:
        hit = _open.get(run_key)
        fresh = now - _checked.get(run_key, -CHECK_S) < CHECK_S
        if hit is not None and hit[0] == cfg and fresh:
            return hit[2]
    try:
        source = SOURCE.get(*cfg)
        if not isinstance(source, RecordingSource):
            raise S.NoSource("the integration of this dataset offers single frames only, no recordings")
        version = source.version()
        if hit is not None and hit[0] == cfg and hit[1] != version:
            SOURCE.drop()                                       # new or corrected data: read the tables again
            source = SOURCE.get(*cfg)
            assert isinstance(source, RecordingSource)          # the same integration as a moment ago
    except S.NoSource as e:
        raise SchemaError("original data", [str(e)]) from e
    except StoreError:
        raise                                                   # Busy (503) and DeadlineExceeded (504) keep their meaning: try again
    except Exception as e:                                      # a reader that fails in its own way: one plain row, not a broken run list
        raise SchemaError("original data", [f"{type(e).__name__}: {str(e)[:300]}"]) from e
    if hit is None or hit[0] != cfg or hit[1] != version:
        data: RecordingSource = source

        def build() -> VirtualRun:
            from .. import workspace
            return VirtualRun(run_key, data, f"original data, split {cfg[1]}", str(workspace.root() / "artifacts" / "runs"))
        try:
            run = S.FLIGHTS.do(("run", *cfg, version), build)
        except StoreError:
            raise
        except Exception as e:
            raise SchemaError("original data", [f"{type(e).__name__}: {str(e)[:300]}"]) from e
        with _lock:
            _open[run_key] = (cfg, version, run)
        if hit is not None and hit[2] is not run:
            hit[2].release()
    with _lock:
        _checked[run_key] = now
        return _open[run_key][2]
