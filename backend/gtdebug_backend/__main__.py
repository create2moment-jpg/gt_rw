"""`python -m gtdebug_backend` (needs backend/ on sys.path; with `-I` use backend/run_backend.py)."""
import sys

from .server import main

sys.exit(main())
