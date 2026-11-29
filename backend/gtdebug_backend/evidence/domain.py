"""Domain model and interfaces of the evidence platform (brief §3, §14).

Everything here is storage-agnostic: dataclasses for configurations and results, and
``typing.Protocol`` interfaces that the bundle adapter, the extractor, the engines and the stores
implement. Analysis code (analysis.py) only talks SQL through a ``QueryEngine``; the SQLite
implementation lives in stores.py and can be replaced by DuckDB/Parquet without touching domain
or analysis logic (brief §11, §15 "Portability").
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

from . import MATCHER_VERSION

DATASET_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
COHORT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


class EvidenceError(Exception):
    """Base error; `status` follows the HTTP API (400 bad request, 404 not found, 409 conflict, 422 invalid)."""
    status = 400
    code = "bad_request"

    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(EvidenceError):
    status = 404
    code = "not_found"


class ConflictError(EvidenceError):
    """An immutable dataset version would change (different GT/scene sources)."""
    status = 409
    code = "conflict"


class QueryRejected(EvidenceError):
    """A user query is not allowed (not read-only, too long, multiple statements, ...)."""
    status = 400
    code = "query_rejected"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fingerprint(*parts: Any) -> str:
    """Content/version cache key of a stage: sha256 over the canonical JSON of its inputs."""
    return sha256_text(canonical_json(list(parts)))


def check_dataset_version(dv: str) -> str:
    if not isinstance(dv, str) or not DATASET_VERSION_RE.match(dv):
        raise EvidenceError(f"invalid dataset version {dv!r} (allowed: {DATASET_VERSION_RE.pattern})")
    return dv


# ---------------------------------------------------------------- configurations


@dataclass(frozen=True)
class MatchConfig:
    """A versioned GT-to-prediction matching configuration (brief §6).

    strategy: a key of matching.STRATEGIES (``greedy_center_bev`` mirrors the reference `_match_boxes`).
    class_aware: match only same-class pairs (reference behaviour) or ignore classes.
    dist_thr_m: a pair is a TP iff the BEV centre distance is < dist_thr_m (strict).
    score_thr: predictions below are BELOW (not matched, not counted).
    """
    strategy: str = "greedy_center_bev"
    dist_thr_m: float = 2.0
    score_thr: float = 0.3
    class_aware: bool = True
    matcher_version: str = MATCHER_VERSION

    @property
    def id(self) -> str:
        return (f"{self.strategy}-d{_num(self.dist_thr_m)}-s{_num(self.score_thr)}-"
                f"{'ca' if self.class_aware else 'cag'}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["match_config_id"] = self.id
        return d

    @staticmethod
    def parse(spec: str) -> "MatchConfig":
        """'dist=2,score=0.3,class_aware=1,strategy=greedy_center_bev' (any subset, any order)."""
        kw: dict[str, Any] = {}
        for part in [p.strip() for p in (spec or "").split(",") if p.strip()]:
            if "=" not in part:
                raise EvidenceError(f"match config item {part!r}: expected key=value")
            k, v = (x.strip() for x in part.split("=", 1))
            if k in ("dist", "dist_thr", "dist_thr_m"):
                kw["dist_thr_m"] = float(v)
            elif k in ("score", "score_thr"):
                kw["score_thr"] = float(v)
            elif k in ("class_aware", "ca"):
                kw["class_aware"] = v.lower() in ("1", "true", "yes", "on")
            elif k == "strategy":
                kw["strategy"] = v
            else:
                raise EvidenceError(f"match config: unknown key {k!r} (dist, score, class_aware, strategy)")
        return MatchConfig(**kw).validated()

    @staticmethod
    def from_dict(d: dict) -> "MatchConfig":
        return MatchConfig(strategy=str(d.get("strategy", "greedy_center_bev")),
                           dist_thr_m=float(d.get("dist_thr_m", d.get("dist_thr", 2.0))),
                           score_thr=float(d.get("score_thr", 0.3)),
                           class_aware=bool(d.get("class_aware", True))).validated()

    def validated(self) -> "MatchConfig":
        from .matching import STRATEGIES
        if self.strategy not in STRATEGIES:
            raise EvidenceError(f"unknown match strategy {self.strategy!r} (available: {sorted(STRATEGIES)})")
        if not 0.0 < self.dist_thr_m <= 100.0:
            raise EvidenceError(f"dist_thr_m {self.dist_thr_m} out of range (0, 100]")
        if not 0.0 <= self.score_thr <= 1.0:
            raise EvidenceError(f"score_thr {self.score_thr} out of range [0, 1]")
        return self


def _num(x: float) -> str:
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s or "0"


@dataclass(frozen=True)
class ExtractionParams:
    """Parameters of the state extraction (recorded in the manifest; part of the cache key)."""
    density_radius_m: float = 10.0          # nearby_gt_count_<r>m
    pred_evidence_min_score: float = 0.1    # sensor evidence in predicted boxes only for score >= this
    point_grid_cell_m: float = 4.0          # spatial hash cell for point-in-box tests


@dataclass(frozen=True)
class EnrichmentParams:
    """FP forensics parameters (brief §8). Category precedence: duplicate > ghost_track > persistent > instantaneous."""
    dup_dist_m: float = 1.0          # duplicate: a same-class TP within this BEV distance
    loc_max_m: float = 4.0           # localization hypothesis upper bound
    bg_dist_m: float = 4.0           # background hypothesis radius
    ghost_min_frames: int = 3        # ghost track: a predicted track never TP, alive >= this many frames
    persistent_min_frames: int = 3   # persistent: FP run of >= this many consecutive frames
    chain_assoc_dist_m: float = 2.0  # FP chains without track ids: same-class FP in the previous frame within this


# ---------------------------------------------------------------- cohorts


@dataclass
class CohortDefinition:
    """A logical dataset: a predicate over an immutable physical dataset version (brief §10), never a copy.

    `where` is an SQL boolean expression over object_state columns (GT side). `fp_where` is an optional
    expression over the prediction-side view `pred_as_object` used to restrict FPs; when absent the
    cohort predicate itself is applied to predictions where it can be (fp_mode 'auto').
    """
    id: str
    dataset_version: str
    where: str
    title: str = ""
    description: str = ""
    fp_where: str | None = None
    created: str | None = None
    population_size: int | None = None
    population_sha256: str | None = None
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        from . import COHORT_SCHEMA
        return {"schema": COHORT_SCHEMA, "id": self.id, "dataset_version": self.dataset_version,
                "title": self.title, "description": self.description, "where": self.where,
                "fp_where": self.fp_where, "created": self.created, "population_size": self.population_size,
                "population_sha256": self.population_sha256, "extra": self.extra}

    @staticmethod
    def from_json(d: dict) -> "CohortDefinition":
        return CohortDefinition(id=d["id"], dataset_version=d["dataset_version"], where=d["where"],
                                title=d.get("title") or "", description=d.get("description") or "",
                                fp_where=d.get("fp_where"), created=d.get("created"),
                                population_size=d.get("population_size"),
                                population_sha256=d.get("population_sha256"), extra=d.get("extra") or {})


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    elapsed_ms: float
    limit: int

    def dicts(self) -> list[dict]:
        return [dict(zip(self.columns, r)) for r in self.rows]

    def to_json(self) -> dict:
        return {"columns": self.columns, "rows": self.rows, "row_count": len(self.rows),
                "truncated": self.truncated, "limit": self.limit, "elapsed_ms": round(self.elapsed_ms, 2)}


# ---------------------------------------------------------------- source data


@dataclass
class SensorPoints:
    """One sensor's points of one frame (schema 1.2 tensor ``s0.<sensor>.points`` [K, F])."""
    sensor_id: str
    kind: str                  # lidar | radar | other
    fields: list[str]
    data: Sequence[float]      # flat K*F
    count: int
    mounts: dict = field(default_factory=dict)   # device_role -> (x, y) sensor position (radar line of sight)

    def column(self, *names: str) -> int | None:
        low = [f.lower() for f in self.fields]
        for n in names:
            if n in low:
                return low.index(n)
        return None


@runtime_checkable
class SourceBundle(Protocol):
    """One bundle (one model run over a set of frames) as seen by the extractor."""
    model_id: str
    path: str

    def manifest(self) -> dict: ...
    def classes(self) -> list[str]: ...
    def camera_ids(self) -> list[str]: ...
    def sequences(self) -> list[str]: ...
    def frame_indices(self, seq: str) -> list[int]: ...
    def frame(self, seq: str, index: int) -> dict: ...
    def sensor_points(self, seq: str, index: int) -> list[SensorPoints]: ...
    def slot_kind(self, slot: int) -> str: ...
    def content_hash(self) -> dict: ...
    def scene_hash(self, seq: str, index: int) -> str: ...
    def hypothesis_inputs(self, seq: str, index: int) -> dict: ...


@runtime_checkable
class DatasetAdapter(Protocol):
    """Registers datasets: resolves run references (ids or directories) to source bundles."""
    name: str

    def resolve(self, refs: Sequence[str]) -> list[SourceBundle]: ...


@runtime_checkable
class StateExtractor(Protocol):
    """Dataset-derived state (independent of any model) and structured predictions (brief §2-§5)."""
    version: str

    def extract_dataset(self, src: SourceBundle) -> dict[str, list[dict]]:
        """{'scene_state': rows, 'frame_state': rows, 'object_state': rows, 'track_state': rows}."""
        ...

    def extract_predictions(self, src: SourceBundle, gt_classes: list[str]) -> list[dict]: ...


@runtime_checkable
class MatchingEngine(Protocol):
    """Frame-level GT-to-prediction matching for one MatchConfig (brief §6)."""
    config: MatchConfig

    def match(self, gts: list[dict], preds: list[dict]) -> Any: ...


@runtime_checkable
class EvaluationEngine(Protocol):
    """Canonical evaluation records from matches (TP/FP/FN, errors, association)."""
    version: str

    def evaluate_sequence(self, frames: Iterable[dict]) -> list[dict]: ...


# ---------------------------------------------------------------- stores (brief §11)


@runtime_checkable
class SensorStateStore(Protocol):
    def write_scene_state(self, rows: list[dict]) -> None: ...
    def write_frame_state(self, rows: list[dict]) -> None: ...
    def frame_hashes(self) -> dict[tuple[str, int], str]: ...


@runtime_checkable
class ObjectStateStore(Protocol):
    def write_object_state(self, rows: list[dict]) -> None: ...
    def write_track_state(self, rows: list[dict]) -> None: ...
    def object_keys(self) -> dict[tuple[str, int, int], int]: ...


@runtime_checkable
class PredictionStore(Protocol):
    def write_model(self, row: dict) -> None: ...
    def replace_predictions(self, model_id: str, rows: list[dict], frames: list[dict]) -> None: ...
    def prediction_keys(self, model_id: str) -> dict[tuple[str, int, int], int]: ...


@runtime_checkable
class EvaluationStore(Protocol):
    def write_match_config(self, cfg: MatchConfig) -> None: ...
    def replace_evaluation(self, model_id: str, match_config_id: str, matches: list[dict],
                           records: list[dict], forensics: list[dict]) -> None: ...


@runtime_checkable
class QueryEngine(Protocol):
    """Read-only SQL over the evidence tables. The only dependency of analysis.py."""

    def execute(self, sql: str, params: Sequence[Any] = (), limit: int | None = None,
                timeout_s: float | None = None) -> QueryResult: ...
    def tables(self) -> list[dict]: ...


ProgressFn = Callable[[str], None]
