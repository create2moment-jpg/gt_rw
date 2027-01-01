"""Turn the results of the check ``label_quality`` into records for the library ``split_quality`` (not a check itself).

    python tools/dataset_checks/_to_records.py --results <report folder>/label_quality --out <new folder>

Writes ``records.jsonl`` (what was measured) and ``population.jsonl`` (every split of the dataset version, measured or not).
Of the dataset only the list of recordings is read, no label and no point cloud. Both files hold split ids: they stay on this machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import label_quality
import run
from _labels import label_rules

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "split_quality" / "src"))

from split_quality import Count, Expected, InputError, Measurement, Source, Status, to_line, write_text

CHECK = "label_quality"
GROUPS = ("time_of_day", "precipitation", "road_type")


def rules_digest() -> str:
    """The rule file as it is now, the same on Windows and Linux. The results do not store which one they used."""
    return hashlib.sha256(Path(label_rules.__file__).read_text(encoding="utf-8").encode()).hexdigest()


def read_settings(folder: Path) -> dict[str, Any]:
    """The settings of a finished run. Raises ``InputError`` with the way out when the folder cannot be used."""
    if folder.name.endswith("_try"):
        raise InputError("this is the result of a Try, which reads only a few recordings. Start the check with mode Run first")
    try:
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise InputError("no readable settings.json there. Choose the folder label_quality inside the report folder of the check") from e
    if settings["check"] != CHECK:
        raise InputError(f"these are results of the check {settings['check']}, only {CHECK} can be used")
    if settings["version"] != label_quality.VERSION:
        raise InputError(f"the results are from version {settings['version']} of the check, this is version {label_quality.VERSION}. Run the check again")
    if not (folder / "report.json").is_file():
        raise InputError("the check is not finished (no report.json). Start it again, it continues")
    if not settings["dataset_version"] or not settings["dataset_name"]:
        raise InputError("the check ran without a dataset name or without a version number (0 = newest can change). Run it again with both")
    return settings


def outcome(row: dict[str, Any]) -> tuple[Status, dict[str, Count], str | None]:
    """Status, counts and reason of one line of ``results.jsonl``; the distance bands are added up."""
    if "failed" in row:
        return "failed", {}, row["failed"]
    if "why" in row:
        return "not_measurable", {}, row["why"]
    return "ok", {name: Count(sum(c for c, _ in bands), sum(f for _, f in bands)) for name, bands in row["rules"].items()}, None


def convert(results: dict[str, dict[str, Any]], reader: Any, settings: dict[str, Any], rules_sha256: str) -> tuple[list[Measurement], list[Expected]]:
    """Records and expected splits. A recording without a result gets no record, so the library counts it as missing."""
    source = Source(settings["dataset_name"], settings["dataset_version"], settings["label_stream"])
    usage = settings["split"]
    labelled = reader.labelled_recordings()
    if source.label_stream not in labelled:
        raise InputError(f"unknown label stream {source.label_stream}, known are {', '.join(labelled)}")
    concerned = set(labelled[source.label_stream])
    kinds: dict[str, Any] = {}
    for r in reader.recordings():
        if kinds.setdefault(r.recording_key, r.label_kind) != r.label_kind:
            raise InputError("the dataset lists a recording twice with different kinds of labels")
    keys = {run.tag(key): key for key in kinds}
    if len(keys) < len(kinds):
        raise InputError("two recordings have the same short id, so their results cannot be told apart")
    if foreign := sum(short not in keys for short in results):
        raise InputError(f"{foreign} results belong to recordings that are not in this dataset. Choose the dataset that the check has read")

    records: list[Measurement] = []
    population: list[Expected] = []
    for short, key in keys.items():
        fields = reader.metadata(key).fields
        groups = {g: tuple(sorted({str(v) for v in fields.get(g) or () if v not in (None, "")})) for g in GROUPS}
        population.append(Expected(key, usage, kinds[key], source, groups))
        row = results.get(short)
        status: Status = "not_applicable"
        counts: dict[str, Count] = {}
        why: str | None = "no labels of this task"
        if key in concerned:
            if row is None:
                continue
            if row["labels"] != (kinds[key] or "none"):
                raise InputError("the check and the dataset disagree on the kind of labels. Was the dataset changed after the check?")
            status, counts, why = outcome(row)
        records.append(Measurement(key, usage, kinds[key], CHECK, label_quality.VERSION, rules_sha256, status, source, counts, why))
    return records, population


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the folder label_quality inside the report folder of the check")
    ap.add_argument("--data", help="the dataset folder; only needed when it has moved since the check")
    ap.add_argument("--out", type=Path, required=True, help="a folder outside the dataset")
    a = ap.parse_args(argv)
    try:
        settings = read_settings(a.results.resolve())
        settings["data"] = str(Path(a.data or settings["data"]).resolve())
        out = a.out.resolve()
        if out.is_relative_to(settings["data"]):
            raise InputError("the output folder must be outside the dataset (the dataset stays read only)")
        try:
            reader = run.open_reader(settings)
        except (OSError, ValueError) as e:
            raise InputError(f"cannot read the list of recordings ({type(e).__name__}). Is the dataset still in the same folder? Else name it with --data") from e
        records, population = convert(run.read_results(a.results / "results.jsonl"), reader, settings, rules_digest())
    except InputError as e:
        print(f"CONVERSION FAILED: {e}. Nothing was written.")
        return 2
    status = Counter(r.status for r in records)
    if len(records) == status["not_applicable"]:
        print("CONVERSION FAILED: the check has no result for any split of this task. Run the check first. Nothing was written.")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("records.jsonl", records), ("population.jsonl", population)):
        write_text(out / name, "".join(to_line(x) + "\n" for x in items))
    missing = len(population) - len(records)
    print(f"RESULT: {'PARTIAL, ' if missing or status['failed'] else ''}{status['ok']} of {len(population)} splits have measurements.")
    for words, n in (("cannot be judged", status["not_measurable"]), ("not applicable (no labels of this task)", status["not_applicable"]), ("failed to read", status["failed"]), ("not measured yet", missing)):
        print(f"  {words:<42}{n:>8}")
    print(f"records: {out} (with split ids, only for this machine)")
    if missing or status["failed"]:
        print("next: start the check again with the same settings, it continues. Or go on: the report will say PARTIAL.")
    else:
        print(f'next: python -m split_quality decide --records "{out / "records.jsonl"}" --population "{out / "population.jsonl"}" --out <new folder>')
    return 0


if __name__ == "__main__":
    sys.exit(main())
