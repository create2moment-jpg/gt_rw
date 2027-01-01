"""From a finished label check to the answer "what would we lose?" (``commands/68_data_quality.sh``; not a check itself).

    python tools/dataset_checks/_data_quality.py --results <report folder>/label_quality --run-dir <folder of this run>

Two steps, each with its own command line: ``_to_records.py`` turns the results into records, ``split_quality decide`` decides in a new folder.
Nothing is measured again. In the folder of the run:

    records/, decision/            with split ids: they stay on this machine, and no page reads them
    report/data_quality.json, .txt what the page "GT quality" shows, without split ids
    outcome.json                   the first line, for the list of runs
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # python -I leaves the folder of the script out
    sys.path.insert(0, str(HERE))

import _to_records  # noqa: E402  (puts split_quality on the path)
from split_quality.__main__ import NO_LIST, WRONG_INPUT  # noqa: E402
from split_quality.__main__ import main as split_quality  # noqa: E402


def step(main: Callable[[list[str]], int], argv: list[str]) -> tuple[int, list[str]]:
    """Exit code and lines of one command; its hint for the terminal is left out, the next step comes at the end."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = main(argv)
    return code, [line for line in text.getvalue().splitlines() if not line.startswith("next: python")]


def write_outcome(run_dir: Path, kind: str, headline: str) -> None:
    (run_dir / "outcome.json").write_text(json.dumps({"kind": kind, "headline": headline}), encoding="utf-8")


def write_for_page(run_dir: Path) -> None:
    """The report once more where Run Control serves files from, with the first and the last line of ``report.txt``."""
    decision, report = run_dir / "decision", run_dir / "report"
    text = (decision / "report.txt").read_text(encoding="utf-8")
    doc = json.loads((decision / "report.json").read_text(encoding="utf-8"))
    checks = json.loads((decision / "decision.json").read_text(encoding="utf-8"))["checks"]
    rules = _to_records.rules_state(checks[_to_records.CHECK]["rules_sha256"])
    note = _to_records.RULES_NOTES[rules]
    lines = text.rstrip("\n").splitlines()
    page = {"schema": "gtwb.data_quality/1", "headline": lines[0].removeprefix("RESULT: "), "next": lines[-1].removeprefix("next: "),
            "rules": rules, "rules_note": note, "list": "decision/selection.txt" if doc["list_written"] else "", "report": doc}
    report.mkdir(exist_ok=True)
    (report / "data_quality.json").write_text(json.dumps(page, indent=1), encoding="utf-8")
    (report / "data_quality.txt").write_text(f"{text}\n{note}\n" if note else text, encoding="utf-8")
    write_outcome(run_dir, "ok" if doc["list_written"] or doc["mode"] == "report" else "warning", page["headline"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the folder label_quality inside the report folder of the check")
    ap.add_argument("--run-dir", type=Path, required=True, help="a folder of this run, outside the dataset")
    ap.add_argument("--data", default="", help="the dataset folder; empty = the one the check has read")
    ap.add_argument("--dataset-name", default="", help="empty = what the check has read; another one is refused")
    ap.add_argument("--dataset-version", default="0", help="the same for the version")
    ap.add_argument("--policy", default="", help="a policy file; empty = report only, nothing is left out")
    a = ap.parse_args(argv)
    records, decision = a.run_dir / "records", a.run_dir / "decision"
    steps: list[tuple[str, Callable[[list[str]], int], list[str]]] = [
        ("1 of 2: read the results and the list of recordings", _to_records.main,
         ["--results", str(a.results), "--out", str(records), "--dataset-name", a.dataset_name, "--dataset-version", a.dataset_version or "0", *(["--data", a.data] if a.data else [])]),
        ("2 of 2: decide", split_quality,
         ["decide", "--records", str(records / "records.jsonl"), "--population", str(records / "population.jsonl"), "--out", str(decision), *(["--policy", a.policy] if a.policy else [])]),
    ]
    code = 0
    for words, command, args in steps:
        print(f"step {words}", flush=True)
        code, lines = step(command, args)
        print("\n".join(lines), flush=True)
        if code not in (0, NO_LIST):
            write_outcome(a.run_dir, "failed", lines[0] if lines else "stopped without a reason")
            return code or WRONG_INPUT
    write_for_page(a.run_dir)
    if (decision / "selection.txt").is_file():
        print(f"list: {decision / 'selection.txt'} (with split ids, only for this machine)")
    print("The same numbers are on the page GT quality > Training data.")
    return code


if __name__ == "__main__":
    sys.exit(main())
