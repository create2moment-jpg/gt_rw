"""``add-run``: import saved predictions as a run (primary data), or add recordings to a run of the same model."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from sensor_state.core.errors import Problem, UsageError
from sensor_state.core.eval_range import EvalRange
from sensor_state.core.redact import safe_error
from sensor_state.ports import FactStore
from sensor_state.runs import class_names, run_store
from sensor_state.runs.model import LIMIT_NAMES
from sensor_state.runs.port import PredictionReader
from sensor_state.store import read_unit
from sensor_state.store.eval_range import note_range, noted


def parse_limits(items: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for text in items:
        name, sep, raw = text.partition("=")
        if not sep:
            raise UsageError(f"--limit '{text}' is not NAME=VALUE; names: {', '.join(LIMIT_NAMES)}")
        try:
            out[name.strip()] = float(raw)
        except ValueError as exc:
            raise UsageError(f"--limit {name.strip()}: '{raw}' is not a number") from exc
    return out


def range_problems(wanted: EvalRange | None, classes: Sequence[str] | None) -> list[Problem]:
    """A range for a class the model does not have changes nothing: say so instead of leaving a typing mistake unseen."""
    wrong = wanted.unknown_classes(classes) if wanted is not None else []
    return [Problem("RANGE_CLASS_UNKNOWN", "", f"--evaluation-range names {', '.join(wrong)}, which the model does not have, so that part changes nothing; "
                                               f"its classes are {', '.join(sorted(classes or []))}")] if wrong else []


def add_run(store: FactStore, reader: PredictionReader, *, run_name: str = "", model_family: str | None = None,
            config_name: str | None = None, checkpoint_sha256: str | None = None, change_note: str = "",
            given_limits: Mapping[str, float] | None = None, append: str | None = None,
            only: set[str] | None = None, evaluation_range: EvalRange | None = None) -> tuple[dict[str, Any], list[Problem]]:
    """Write the objects of every recording of ``reader``, then the run manifest. ``append``: ``"latest"`` or a run id of
    the same model (same reader, settings, limits and model facts): the new run lists its recordings too. ``evaluation_range``: how the model is judged (DR-45); no part of the run
    id. A run that is there already gets it as a catalog entry when nothing is known about it; what was set or imported before stays (``match`` changes it)."""
    info = reader.describe()
    limits = info.limits.with_given(dict(given_limits or {}))
    source = {n: ("source" if getattr(info.limits, n) is not None else "given" if n in (given_limits or {}) else "unknown")
              for n in (*LIMIT_NAMES, "classes")}
    model = {"model_family": model_family, "config_name": config_name, "checkpoint_sha256": checkpoint_sha256, **info.model}
    family = run_store.family_id(info, limits, model)
    model_known = any(v not in (None, "") for v in model.values())
    if append == "latest" and not model_known:  # before anything is written: "latest" would pick the newest run of ANY unnamed model
        raise UsageError("--append latest: no fact names the model (model family, config name, checkpoint hash), so the newest run may be "
                         "another model's. Give --checkpoint-sha256 (or --config-name / --model-family), or name the run to append to by its id")
    problems: list[Problem] = range_problems(evaluation_range, limits.classes)
    objects: dict[str, dict[str, Mapping[str, Any]]] = {}
    for key in reader.recordings():
        if only is not None and key not in only:
            continue
        try:
            objects[key] = dict(run_store.import_recording(store, family, reader, key))
        except Exception as exc:
            problems.append(Problem("RECORDING_FAILED", f"recording {key[:12]}", safe_error(exc)))
    issues = getattr(reader, "issues", None)
    problems += [Problem(code, "", text) for code, text in (issues() if issues else [])]
    appended: list[str] = []
    names_right = True
    if append is not None:
        loc = store.loc  # type: ignore[attr-defined]
        same = run_store.earlier_runs(store, family)
        if append == "latest":
            target = same[-1]["id"] if same else None
        else:
            target = append if any(e["id"] == append for e in same) else None
            if target is None:
                raise UsageError(f"--append {append}: no run of the same model (reader, settings, limits, model facts) has that id")
        if target is not None:
            _, old = read_unit(loc, "run", target)  # type: ignore[misc]
            names_right = old.get(class_names.FIELD) == class_names.RULE
            # a run from before the rule on subclasses: its boxes have other class names now, so the new ones take their place (match corrects the rest)
            for table in ("prediction", "prediction_frame") if names_right else ():
                for rec, e in old["files"][table]["recordings"].items():
                    if rec in objects and objects[rec][table]["fp"] != e["fp"]:
                        raise UsageError(f"--append: recording {rec[:12]} is in the run with other content; nothing was changed")
            for rec in old["files"]["prediction"]["recordings"]:
                if rec not in objects:
                    objects[rec] = {t: old["files"][t]["recordings"][rec] for t in ("prediction", "prediction_frame")}
            appended = [target]
            if not model_known:
                problems.append(Problem("MODEL_UNKNOWN", "", "appended by run id, but no fact names the model (model family, config name, checkpoint "
                                                             "hash): the recordings are taken to be of the same model on your word"))
    if not objects:
        raise UsageError("the source has no recording that could be imported" + "".join(f"; {p.code}: {p.text}" for p in problems))
    new_id = run_store.run_id_of(family, {r: o["prediction"]["fp"] for r, o in objects.items()})
    if store.catalog_has("run", new_id):
        before = noted(store.loc, new_id)  # type: ignore[attr-defined]
        if evaluation_range is not None and before.range is None and not before.differing:
            note_range(store.loc, new_id, evaluation_range)  # type: ignore[attr-defined]
        return {"status": "nothing_to_do", "run_id": new_id, "run_family_id": family, "recordings": len(objects), **_judged(store, new_id, evaluation_range)}, problems
    run_id, manifest = run_store.write_run(store, family=family, info=info, limits=limits, limits_source=source, model=model,
                                           run_name=run_name, change_note=change_note, objects=objects, appended_from=appended,
                                           problems=problems,
                                           notes=[*info.notes, *(p.text for p in problems if p.code == "MODEL_UNKNOWN")],
                                           evaluation_range=evaluation_range, more={class_names.FIELD: class_names.RULE} if names_right else None)
    files = manifest["files"]
    result = {
        "status": "appended" if appended else "added", "run_id": run_id, "run_family_id": family, "appended_from": appended,
        "run_name": run_name, "source_kind": info.source_kind, "recordings": len(objects),
        "evaluated_frames": files["prediction_frame"]["rows"], "predictions": files["prediction"]["rows"],
        "limits": manifest["limits"], "limits_source": source, "unknown_limits": manifest["unknown_limits"],
        "store": manifest["store"],
    }
    judged = _judged(store, run_id, evaluation_range)
    result |= {**judged, "notes": [*manifest["notes"], *judged.get("notes", [])]}
    return result, problems


def _judged(store: FactStore, run_id: str, given: EvalRange | None) -> dict[str, Any]:
    """The range that holds for the run (``evaluation_range``), and a note when it is not the one given now."""
    now = noted(store.loc, run_id)  # type: ignore[attr-defined]
    out: dict[str, Any] = {"evaluation_range": None if now.range is None else now.range.doc()}
    if now.differing:
        out["notes"] = [now.why_unknown]
    elif given is not None and now.range is not None and not now.range.agrees(given if given.grid is not None else replace(given, grid=now.range.grid)):
        out["notes"] = [f"the evaluation range {now.range.words()} of this model stays, not {given.words()}: it was {'set' if now.source == 'set' else 'imported'} before. "
                        f"To change it use `match --run RUN {shlex.join(given.arguments())}`"]
    return out
