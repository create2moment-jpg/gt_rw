"""Turn the results of the check ``label_quality`` into records for the library ``split_quality`` (not a check itself).

    python tools/dataset_checks/_to_records.py --results <report folder>/label_quality --out <new folder>

Writes ``records.jsonl`` (what was measured) and ``population.jsonl`` (every split of the dataset version, measured or not).
Of the dataset only the list of recordings is read, no label and no point cloud. Both files hold split ids: they stay on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import label_quality
import run

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "split_quality" / "src"))

from split_quality import Count, Expected, InputError, Measurement, Source, Status, to_line, write_text

CHECK = "label_quality"
GROUPS = ("time_of_day", "precipitation", "road_type")
NEEDED = ("data", "split", "label_stream", "dataset_name", "dataset_version", "check", "version")  # of settings.json
NOT_LISTED = "measured, but the dataset lists no labels of this task for it"
NOT_RECORDED = "not recorded"


def rules_of(settings: dict[str, Any], results: Path) -> str:
    """Which rules made the results: the digest in the settings. A run from before it was stored gets ``not recorded`` and a mark of its own
    results, so the library still refuses to mix it with any other run."""
    return settings.get("rules_sha256") or f"{NOT_RECORDED}, results {run.text_digest(results)[:16]}"


def rules_state(rules_sha256: str) -> str:
    """"today", "older" or "not_recorded": what is known about the rules behind some results, against the rule file of today."""
    if rules_sha256.startswith(NOT_RECORDED):
        return "not_recorded"
    return "today" if rules_sha256 == run.text_digest(Path(label_quality.RULES_FILE)) else "older"


RULES_NOTES = {  # said in the log, in the report and on the page GT quality
    "today": "",
    "older": "Measured with an older version of the rules. Run the label check again in a new folder for today's rules.",
    "not_recorded": "The label check did not record which rules it used (it is from before that was stored). The numbers can be used, but not mixed with another run. "
                    "If it was continued after an update, it may hold results of two versions of the rules.",
}


def read_settings(folder: Path) -> dict[str, Any]:
    """The settings of a finished run. Raises ``InputError`` with the way out when the folder cannot be used."""
    if folder.name.endswith("_try"):
        raise InputError("this is the result of a Try, which reads only a few recordings. Start the check with mode Run first")
    try:
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise InputError("no readable settings.json there. Choose the folder label_quality inside the report folder of the check") from e
    if not isinstance(settings, dict) or (gone := [n for n in NEEDED if n not in settings]):
        raise InputError(f"settings.json there is not complete ({', '.join(gone) if isinstance(settings, dict) else 'not a table'}), so it is not from this check. Choose the folder label_quality inside the report folder of the check")
    if settings["check"] != CHECK:
        raise InputError(f"these are results of the check {settings['check']}, only {CHECK} can be used")
    if settings["version"] != label_quality.VERSION:
        raise InputError(f"the results are from version {settings['version']} of the check, this is version {label_quality.VERSION}. Run the check again")
    if not ((folder / "report.json").is_file() and (folder / "results.jsonl").is_file()):
        raise InputError("the check is not finished (no report.json or no results.jsonl). Start it again, it continues")
    if not settings["dataset_version"] or not settings["dataset_name"]:
        raise InputError("the check ran without a dataset name or without a version number (0 = newest can change). Run it again with both")
    return settings


def check_source(settings: dict[str, Any], name: str, version: int) -> None:
    """The dataset somebody asked for must be the one the check has read; "" and 0 = not asked."""
    for what, asked, read in (("dataset", name, settings["dataset_name"]), ("dataset version", version, settings["dataset_version"])):
        if asked and asked != read:
            raise InputError(f"the check has read {what} {read}, asked for is {asked}. Leave the field empty, or run the check on {asked} first")


def chosen_by(folder: Path) -> int:
    """How many recordings the check was asked to read (``report.json``; the settings do not hold the selection)."""
    try:
        return int(json.loads((folder / "report.json").read_text(encoding="utf-8"))["recordings_chosen"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise InputError("report.json there cannot be read. Start the check again with the same settings, it writes the report anew") from e


def outcome(row: dict[str, Any]) -> tuple[Status, dict[str, Count], str | None]:
    """Status, counts and reason of one line of ``results.jsonl``; the distance bands are added up."""
    if "failed" in row:
        return "failed", {}, row["failed"]
    if "why" in row:
        return "not_measurable", {}, row["why"]
    return "ok", {name: Count(sum(c for c, _ in bands), sum(f for _, f in bands)) for name, bands in row["rules"].items()}, None


def convert(results: dict[str, dict[str, Any]], reader: Any, settings: dict[str, Any], rules_sha256: str, chosen: int) -> tuple[list[Measurement], list[Expected]]:
    """Records and expected splits. A recording without a result gets no record, so the library counts it as missing.
    ``chosen``: how many recordings the check was asked to read; a selection is refused, because starting it again never fills the gap."""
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

    unread = sum(run.tag(key) not in results for key in concerned & set(kinds))
    if unread and chosen < len(concerned):
        raise InputError(f"the check ran on a selection ({chosen} recordings, this task has {len(concerned)}). Run it over all labels and all recordings; in the same result folder it keeps what is there")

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
        elif row is not None and "why" not in row:
            why = NOT_LISTED
        records.append(Measurement(key, usage, kinds[key], CHECK, label_quality.VERSION, rules_sha256, status, source, counts, why))
    return records, population


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the folder label_quality inside the report folder of the check")
    ap.add_argument("--data", help="the dataset folder; only needed when it has moved since the check")
    ap.add_argument("--dataset-name", default="", help="only to make sure: refused when the check has read another one")
    ap.add_argument("--dataset-version", type=int, default=0, help="the same for the version")
    ap.add_argument("--out", type=Path, required=True, help="a folder outside the dataset")
    a = ap.parse_args(argv)
    try:
        settings = read_settings(a.results.resolve())
        check_source(settings, a.dataset_name, a.dataset_version)
        settings["data"] = str(Path(a.data or settings["data"]).resolve())
        out = a.out.resolve()
        if out.is_relative_to(settings["data"]):
            raise InputError("the output folder must be outside the dataset (the dataset stays read only)")
        try:
            reader = run.open_reader(settings)
        except (OSError, ValueError) as e:
            raise InputError(f"cannot read the list of recordings ({type(e).__name__}). Is the dataset still in the same folder? Else name it with --data") from e
        rules = rules_of(settings, a.results / "results.jsonl")
        records, population = convert(run.read_results(a.results / "results.jsonl"), reader, settings, rules, chosen_by(a.results))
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
    if unlisted := sum(r.why == NOT_LISTED for r in records):
        print(f"not used: {unlisted} splits were {NOT_LISTED} (they count as not applicable). Was the dataset changed after the check?")
    state = rules_state(rules)
    if RULES_NOTES[state]:
        print(f"rules: {RULES_NOTES[state]}")
    print(f"records: {out} (with split ids, only for this machine)")
    if missing or status["failed"]:
        again = "run the check again in a new folder (with today's rules it cannot continue here)" if state == "older" else "start the check again with the same settings, it continues"
        print(f"next: {again}. Or go on: the report will say PARTIAL.")
    else:
        print(f'next: python -m split_quality decide --records "{out / "records.jsonl"}" --population "{out / "population.jsonl"}" --out <new folder>')
    return 0


if __name__ == "__main__":
    sys.exit(main())
