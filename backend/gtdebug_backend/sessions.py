"""Investigation sessions stored as JSON files `<sessions_dir>/<id>.json`.

Ids: 1-64 chars of [A-Za-z0-9_-], must start with a letter or digit. The body must be a JSON
object (max 5 MB). The stored object is returned verbatim; the backend adds nothing to it.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

from .store import BadRequest, NotFound

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_BYTES = 5 * 1024 * 1024


class SessionStore:
    def __init__(self, root: str):
        self.root = os.path.realpath(root)
        self._lock = threading.Lock()

    def _path(self, sid: str) -> str:
        if not isinstance(sid, str) or not ID_RE.match(sid):
            raise BadRequest(f"invalid session id {sid!r} (allowed: [A-Za-z0-9_-], 1-64 chars, alnum first)")
        return os.path.join(self.root, sid + ".json")

    def list(self) -> list[dict]:
        if not os.path.isdir(self.root):
            return []
        out = []
        for name in sorted(os.listdir(self.root)):
            if not name.endswith(".json") or not ID_RE.match(name[:-5]):
                continue
            path = os.path.join(self.root, name)
            st = os.stat(path)
            title = None
            try:
                with open(path, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict):
                    title = obj.get("title") or obj.get("name")
            except (OSError, ValueError):
                title = None
            out.append({"id": name[:-5], "title": title, "size": st.st_size,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))})
        return out

    def get(self, sid: str):
        path = self._path(sid)
        if not os.path.isfile(path):
            raise NotFound(f"session {sid!r} not found")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def put(self, sid: str, body: bytes) -> dict:
        path = self._path(sid)
        if len(body) > MAX_BYTES:
            raise BadRequest(f"session body too large ({len(body)} > {MAX_BYTES} bytes)")
        try:
            obj = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise BadRequest(f"session body is not valid JSON: {e}")
        if not isinstance(obj, dict):
            raise BadRequest("session body must be a JSON object")
        with self._lock:
            os.makedirs(self.root, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(obj, f, indent=1, ensure_ascii=False)
            os.replace(tmp, path)
        return {"ok": True, "id": sid}

    def delete(self, sid: str) -> dict:
        path = self._path(sid)
        with self._lock:
            if not os.path.isfile(path):
                raise NotFound(f"session {sid!r} not found")
            os.remove(path)
        return {"ok": True, "id": sid}
