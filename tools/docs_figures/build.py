"""Draw the figures of our documents into docs/figures/.

    python tools/docs_figures/build.py            write the files
    python tools/docs_figures/build.py --check    fail for a stale file, a layout problem or a picture that a document names but that is not there
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.docs_figures.figures import FIGURES  # noqa: E402

OUT = ROOT / "docs" / "figures"
PICTURE = re.compile(r"^!\[[^\]]*\]\(([^)\s]+)\)\s*$", re.M)


def problems() -> list[str]:
    """What is wrong with the figures of this repository, one line each."""
    bad = []
    for make in FIGURES:
        f = make()
        bad += [f"{f.name}: {p}" for p in f.problems]
        file = OUT / f"{f.name}.svg"
        if not file.is_file() or file.read_text(encoding="utf-8") != f.svg():
            bad.append(f"{f.name}.svg is not up to date: run python tools/docs_figures/build.py")
    for doc in sorted((ROOT / "docs").rglob("*.md")):
        bad += [f"{doc.relative_to(ROOT).as_posix()} names a picture that is not there: {t}" for t in PICTURE.findall(doc.read_text(encoding="utf-8"))
                if "://" not in t and not (doc.parent / t).is_file()]
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--check", action="store_true", help="write nothing, report what is wrong")
    if not ap.parse_args(argv).check:
        OUT.mkdir(parents=True, exist_ok=True)
        for make in FIGURES:
            f = make()
            (OUT / f"{f.name}.svg").write_text(f.svg(), encoding="utf-8", newline="\n")
    bad = problems()
    print("\n".join(bad) or f"{len(FIGURES)} figures up to date")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
