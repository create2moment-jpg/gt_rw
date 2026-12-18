"""Entry point: ``python -I -B backend/gtdebug_backend/modelbench/__main__.py <command> ...`` from the workspace root,
or ``python -B -m gtdebug_backend.modelbench <command> ...`` from backend/ (``-I`` drops the cwd from sys.path, so
the script form puts backend/ on sys.path itself, like evidence/__main__.py)."""
import os
import sys

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from gtdebug_backend.modelbench.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    sys.exit(main())
