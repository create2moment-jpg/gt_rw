"""The last words of an overnight run: what went wrong, what solved itself, what to do now and what the exit code means.

Pure text, standard library only. ``overnight.py`` prints it as the very last thing and notes the headline in ``outcome.json`` of the run
folder, so that the Runs table can say "finished, 1 warning" where the exit code alone would look like a failure.

    end = closing(1, finished=True, complete=True, open_=["match failed: ..."], solved=[])
    end.kind, end.headline   # "warning", "finished, 1 warning"
    end.lines                # the block for the log
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SHOWN = 12  # points of one kind; the rest is in summary.txt
WENT_WRONG = "WHAT WENT WRONG"  # overnight_logic.js (firstProblem) looks for it


@dataclass(frozen=True)
class Closing:
    kind: str  # ok | warning | problems | stopped
    headline: str
    lines: list[str]


def _points(title: str, texts: Sequence[str], mark: str = "") -> list[str]:
    if not texts:
        return []
    out = [title, *(f"  {mark or f'{i}.'} {x}" for i, x in enumerate(texts[:SHOWN], 1))]
    return [*out, f"  and {len(texts) - SHOWN} more: see summary.txt"] if len(texts) > SHOWN else out


def closing(rc: int, *, finished: bool, complete: bool, open_: Sequence[str] = (), solved: Sequence[str] = ()) -> Closing:
    """``finished``: the run came to its end; ``complete``: every part has its result; ``open_``: warnings that still hold; ``solved``: those the run
    dealt with itself. Texts that come twice count once."""
    wrong, past = list(dict.fromkeys(open_)), [x for x in dict.fromkeys(solved) if x not in set(open_)]
    count = f"{len(wrong)} warning{'' if len(wrong) == 1 else 's'}"
    if rc == 0:
        kind, head, todo, means = "ok", "finished, everything is complete", "", "finished without an open problem"
    elif rc in (130, 143):
        kind, head, means = "stopped", "stopped before the end", "stopped"
        todo = "Start the same command again: it goes on and repeats nothing that is finished."
    elif rc == 2:
        kind, head, means = "problems", "not started: a check failed", "a setting is wrong, nothing was evaluated"
        todo = "Correct it in the form, then Start."
    elif finished and complete:
        kind, head, means = "warning", f"finished, {count}", "finished, but not without a warning. It is not a crash"
        todo = "Every part was evaluated. Read the points above: each names what it affects and how to correct it. The evaluation need not run again unless one says so."
    else:
        kind, head, means = "problems", "finished with problems: some parts have no result" if finished else "ended before it was finished", "not complete"
        todo = "Correct the cause above, then start the same command again: it goes on and repeats nothing that is finished."
    lines = [f"==== RESULT: {head} ====", *_points(WENT_WRONG, wrong), *_points("SOLVED BY THE RUN ITSELF, nothing to do", past, "-"),
             *([f"WHAT TO DO: {todo}"] if todo else []), f"EXIT CODE {rc}: {means}"]
    return Closing(kind, head, lines)
