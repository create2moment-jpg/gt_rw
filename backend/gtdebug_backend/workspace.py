"""Where the workspace is: the one place that decides (card P7.1). Stdlib only.

The workspace root is the folder that holds ``config/``, ``artifacts/``, ``sessions/``, ``plugins/`` and the tracked
``integrations/``. In order:

1. the environment variable ``GTWB_WORKSPACE``: an absolute path to an existing folder, read once when this module is
   imported (a value that is not one is ignored and logged);
2. the checkout this file is in (recognised by ``config/`` and ``backend/`` next to each other);
3. the current folder (an installed workbench keeps its data where it is started).

In a checkout the answer is the repository root, as before. The browser files (``frontend/``) are looked up in the
workspace first and then in the copy that an installed package ships next to ``gtdebug_backend``.

The default data the core reads (``config/*.toml``, ``config/layouts``, ``config/aeb``, ``solutions/``) is shipped the same way, in
``gtwb_data/`` next to the package; :func:`data_path` is the one function that decides which copy is read (card P7.2).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("gtdebug.workspace")

ENV = "GTWB_WORKSPACE"
PACKAGE_DIR = Path(__file__).resolve().parent
PACKAGED_FRONTEND = PACKAGE_DIR.parent / "gtwb_frontend"      # where the wheel of ``gtwb`` puts frontend/
PACKAGED_DATA = PACKAGE_DIR.parent / "gtwb_data"              # where it puts config/ and solutions/ (defaults only)


def _find(env: str | None, here: Path = PACKAGE_DIR, cwd: Path | None = None) -> Path:
    if env:
        p = Path(env)
        if p.is_absolute() and p.is_dir():
            return p.resolve()
        log.warning("%s=%r is not an absolute path to an existing folder; ignored", ENV, env[:200])
    checkout = here.parents[1]
    if (checkout / "config").is_dir() and (checkout / "backend").is_dir():
        return checkout
    return (cwd or Path.cwd()).resolve()


_ROOT = _find(os.environ.get(ENV))


def root() -> Path:
    """The workspace root of this process (decided once, at import)."""
    return _ROOT


def frontend_dir() -> Path:
    """The browser files: ``<workspace>/frontend``, else the packaged copy next to the package, else the former
    (the server then answers "frontend/index.html not found")."""
    own = _ROOT / "frontend"
    if own.is_dir() or not PACKAGED_FRONTEND.is_dir():
        return own
    return PACKAGED_FRONTEND


def data_path(*parts: str, root: str | os.PathLike[str] | None = None) -> Path:
    """The default-data file or folder ``<workspace>/<parts>``; when the workspace has none of that name, the packaged copy
    (``gtwb_data/<parts>``); when neither exists, the workspace path (the reader then sees a missing file as before). A
    workspace file or folder always wins and hides the packaged one as a whole: a folder is not merged with it.
    ``root`` names another workspace (tests, the app's own root); the default is :func:`root`. The packaged copy is only
    read-only default data: nothing is ever written to it."""
    own = (Path(root) if root is not None else _ROOT).joinpath(*parts)
    if own.exists() or not PACKAGED_DATA.is_dir():
        return own
    packaged = PACKAGED_DATA.joinpath(*parts)
    return packaged if packaged.exists() else own
