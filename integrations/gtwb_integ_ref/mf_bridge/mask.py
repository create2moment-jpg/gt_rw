"""Masking of secrets in text that comes from or goes to a child process (decision 0010). Stdlib only."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence

_SECRET_NAME = re.compile(r"(token|secret|passw|pwd|credential|apikey|api_key|sas|auth|private|cookie|key)", re.I)
_MIN_SECRET = 8
_PATTERNS = [
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [masked]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.?[A-Za-z0-9_-]*"), "[masked]"),
    (re.compile(r"(?i)\b(sig|sv|token|access_token|refresh_token|secret|client_secret|password|passwd|pwd|api[_-]?key|apikey|authorization|"
                r"account[_-]?key|sas)\b(\s*[=:]\s*)[^\s&\"']+"), r"\1\2[masked]"),
]


def secret_values(environ: Mapping[str, str] | None = None) -> list[str]:
    """The values of the secret-named environment variables (token, key, password ...): masked wherever they show up in the output."""
    return [v for k, v in (os.environ if environ is None else environ).items() if len(v) >= _MIN_SECRET and _SECRET_NAME.search(k)]


def mask(line: str, secrets: Sequence[str] | None = None) -> str:
    """The line without secrets: bearer tokens, JWTs, ``key=value`` pairs of secret-like names, and the given secret values (default: those of
    the environment). Defence in depth: MF does not print them."""
    for pat, rep in _PATTERNS:
        line = pat.sub(rep, line)
    for value in secret_values() if secrets is None else secrets:
        if value in line:
            line = line.replace(value, "[masked]")
    return line
