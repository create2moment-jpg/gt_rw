"""Command line: ``python -m split_quality decide`` and ``verify``. The output is made for a log: result, table, next step."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import report
from ._version import __version__
from .decide import DecisionError, join, judge
from .policy import load_policy
from .records import SCHEMAS, InputError, read_population, read_records, schema
from .store import check_target, compare, read_decision, write_comparison, write_decision

DONE, WRONG_INPUT, NO_LIST, DIFFERENT = 0, 2, 3, 4


def _record_files(named: list[Path], population: Path) -> list[Path]:
    """A folder stands for its ``*.jsonl`` files, without the list of expected splits when that is there too."""
    out: list[Path] = []
    for path in named:
        found = [p for p in sorted(path.glob("*.jsonl")) if p.resolve() != population.resolve()] if path.is_dir() else [path]
        if not found:
            raise InputError(f"the folder {path} has no files with records (*.jsonl)")
        out += found
    return out


def _decide(a: argparse.Namespace) -> int:
    a.out = a.out.resolve()
    check_target(a.out)
    policy = load_policy(a.policy)
    evidence = join(read_records(_record_files(a.records, a.population)), read_population(a.population))
    decision = judge(evidence, policy)
    doc = report.build(evidence, policy, decision)
    write_decision(decision, a.out, {"report.json": json.dumps(doc, indent=1) + "\n", "report.txt": report.text(doc)})
    print(f"RESULT: {report.headline(doc)}")
    print("\n".join(report.summary(doc)))
    print(f"\nreport: {a.out / 'report.txt'} (what each limit would leave out by group; no split ids inside)")
    print(report.next_step(doc))
    return NO_LIST if policy.mode == "select" and not decision.has_list else DONE


def _verify(a: argparse.Namespace) -> int:
    a.decision = a.decision.resolve()
    decision = read_decision(a.decision)
    try:
        actual = [line.strip() for line in a.actual.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"cannot read {a.actual.name}: {type(e).__name__}") from e
    if not actual:
        raise InputError(f"{a.actual.name} has no ids")
    result = compare(decision, actual)
    target = a.decision / "verify.json"
    write_comparison(result, decision, actual, target)
    print(f"RESULT: {'THE SAME' if result.same else 'DIFFERENT'}: {result.listed} splits on the list, {result.actual} in use.")
    print(f"  on the list, not in use  {len(result.missing):>8}\n  in use, not on the list  {len(result.extra):>8}\n  in use more than once    {len(result.twice):>8}")
    print(f"ids: {target}")
    print("next: nothing to do." if result.same else "next: look at the ids in that file before a training uses this dataset.")
    return DONE if result.same else DIFFERENT


def main(argv: list[str] | None = None) -> int:
    version = f"split_quality {__version__}\nschemas: {', '.join(map(schema, SCHEMAS))}\nlocation: {Path(__file__).resolve().parent}"
    parser = argparse.ArgumentParser(prog="split_quality", description="Which splits of a dataset meet a quality policy?",
                                     epilog="exit codes: 0 done, 2 wrong input, 3 no list was written although the policy asks for one, 4 verify found a difference",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=version)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("decide", help="records and a policy -> verdicts, report and, if asked for, a list")
    p.add_argument("--records", type=Path, nargs="+", required=True, help="files with measurements in any order, or a folder with such files (*.jsonl)")
    p.add_argument("--population", type=Path, required=True, help="the file with all splits of the dataset version")
    p.add_argument("--policy", type=Path, help="a policy file; without it nothing is left out")
    p.add_argument("--out", type=Path, required=True, help="a new folder for this decision")
    p.set_defaults(run=_decide)
    p = commands.add_parser("verify", help="compare the list of a decision with the train splits really in use")
    p.add_argument("--decision", type=Path, required=True, help="the folder of the decision")
    p.add_argument("--actual", type=Path, required=True, help="a text file with one split id per line")
    p.set_defaults(run=_verify)
    a = parser.parse_args(argv)
    try:
        return a.run(a)
    except (InputError, DecisionError) as e:
        print(f"SPLIT QUALITY FAILED: {e}. Nothing was written.")
    except OSError as e:
        print(f"SPLIT QUALITY FAILED: cannot write the result ({type(e).__name__}). Look at the folder and the free space.")
    return WRONG_INPUT


if __name__ == "__main__":
    sys.exit(main())
