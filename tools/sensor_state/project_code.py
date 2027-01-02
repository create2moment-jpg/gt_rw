"""Which version of the project (xflow) evaluated a model: the branch, the commit and whether files were changed. Only read, never fetched or switched.

``read(folder)`` -> ``Code("branch feature/yaw at 3f9a12c", "3f9a12c...")``; without git or a folder ``Code("", "", why)``. The night writes the text into the
change note of the run, so that two nights of the same config can be told apart later. No import of the driver."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

KEY = "project_code"  # in state.json: [{"text": ..., "ident": ...}], one entry per version that evaluated parts, in their order
TIMEOUT_S = 60  # a large checkout on a spinning disk


@dataclass(frozen=True)
class Code:
    text: str = ""
    ident: str = ""  # equal = the same code: the commit, and the content of the changes to tracked files
    why: str = ""  # why it is not known


def read(folder: str) -> Code:
    if not folder:
        return Code(why="no xflow folder is set")

    def git(*args: str) -> bytes:
        return subprocess.run(["git", "--no-optional-locks", "-C", folder, *args], capture_output=True, timeout=TIMEOUT_S, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").decode().strip()
        branch = git("rev-parse", "--abbrev-ref", "HEAD").decode("utf-8", "replace").strip()
        files = [f for f in git("diff", "--name-only", "-z", "HEAD").split(b"\0") if f]
        changes = hashlib.sha256(git("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD")).hexdigest()[:12] if files else ""
    except subprocess.CalledProcessError as e:
        said = e.stderr.decode("utf-8", "replace").strip().splitlines()
        return Code(why=f"git says: {said[0][:200]}" if said else f"git ended with {e.returncode}")
    except (OSError, subprocess.TimeoutExpired) as e:
        return Code(why=f"git did not answer ({type(e).__name__})")
    name = "no branch" if branch == "HEAD" else f"branch {branch}"
    edited = f" with {len(files)} changed file{'' if len(files) == 1 else 's'}" if files else ""
    return Code(f"{name} at {commit[:7]}{edited}", f"{commit}+{changes}" if changes else commit)


def differs(known: Sequence[dict[str, Any]], now: Code) -> bool:
    """The last parts came from other code. Not known on one side: no claim."""
    return bool(known and now.ident and known[-1]["ident"] != now.ident)


def add(known: list[dict[str, Any]], now: Code) -> list[dict[str, Any]]:
    """With ``now``, when it is known and not the last one already."""
    return [*known, {"text": now.text, "ident": now.ident}] if now.ident and (not known or differs(known, now)) else known


def words(known: Sequence[dict[str, Any]]) -> str:
    """For the change note and the summary: ``xflow branch a at 1111111, then branch b at 2222222``; "" = not known."""
    texts = list(dict.fromkeys(k["text"] for k in known))
    if len(texts) < len(known) and len(texts) == 1:
        return f"xflow {texts[0]}, changed in between"
    return "xflow " + ", then ".join(texts) if texts else ""
