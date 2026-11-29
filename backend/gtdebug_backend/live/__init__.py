"""Live what-if replay (W19) in the workbench backend: the synthetic engine (``synthetic.py``) and the proxy client
to the model-side server (``proxy.py``). The protocol, session store and routes are shared with the model server
and live in ``adapters/live/gtdebug_live`` (stdlib); this package puts that directory on ``sys.path``.
"""
from __future__ import annotations

import os
import sys

_LIVE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                     "adapters", "live")
if os.path.isdir(_LIVE) and _LIVE not in sys.path:
    sys.path.insert(0, _LIVE)

from gtdebug_live import protocol  # noqa: E402,F401
from gtdebug_live.routes import dispatch  # noqa: E402,F401
from gtdebug_live.sessions import SessionError, SessionStore  # noqa: E402,F401
