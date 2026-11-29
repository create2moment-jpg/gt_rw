"""Entry point: ``py -3.13 -I -B backend\\gtdebug_backend\\evidence\\__main__.py <command> ...`` from the workspace root,
or ``py -3.13 -B -m gtdebug_backend.evidence <command> ...`` from backend/ (``-I`` drops the cwd from sys.path, so
the script form puts backend/ on sys.path itself, like backend/run_backend.py)."""
import os
import sys

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from gtdebug_backend.evidence.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    sys.exit(main())
