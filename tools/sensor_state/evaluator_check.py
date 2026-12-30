"""Would the project's evaluate.py start with these options? Run by the model python: ``evaluator_check.py <evaluate.py> <its options...>``.

The real script runs with the real command line, so its own parser and its own config code judge the options. Only the decorator ``load_config`` is
replaced: the config is composed and completed as always, then the check ends instead of loading the model. The script is loaded under another name
than ``__main__``, so nothing of it starts by itself. No GPU, no data, no checkpoint is read.
It writes what composing writes (outputs/composed_config.yaml in the working folder). Exit 0 and the line ``OK_LINE`` = it would start.
"""

from __future__ import annotations

import os
import runpy
import sys
from collections.abc import Callable
from typing import Any

OK_LINE = "EVALUATOR CHECK: options and config are accepted"
NOT_CHECKED = "EVALUATOR CHECK: not possible with this version of the project"


def main() -> int:
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    sys.path[0] = os.path.dirname(script)  # as python itself does it for a script
    from xtorch_common.config import config_manager  # pyrefly: ignore[missing-import]

    real: Callable[..., Any] | None = getattr(config_manager, "load_config", None)
    if real is None:
        print(NOT_CHECKED, flush=True)
        return 0

    def accepted(_config: object) -> None:
        print(OK_LINE, flush=True)
        sys.stderr.flush()
        os._exit(0)  # what the project imported may have started threads that would keep this alive

    starts: list[Callable[[], None]] = []

    def load_config(*args: Any, **kwargs: Any) -> Callable[..., Any]:
        def decorator(_main: object) -> Callable[[], None]:
            starts.append(real(*args, **kwargs)(accepted))
            return starts[-1]

        return decorator

    config_manager.load_config = load_config
    runpy.run_path(script, run_name="evaluator_check")
    if starts:
        starts[-1]()
    print(NOT_CHECKED, flush=True)  # its main does not go through load_config
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
