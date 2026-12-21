"""--ephemeral start-up must not touch shared workspace state (job resume, cache attach, watchdog, port file)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from gtdebug_backend import server
from gtdebug_backend.jobs import resume as job_resume


def test_ephemeral_skips_resume_and_attach(monkeypatch):
    calls = []
    monkeypatch.setattr(job_resume, "resume_soon", lambda *a, **k: calls.append("resume"))
    monkeypatch.setattr(job_resume, "configure", lambda *a, **k: calls.append("configure"))
    monkeypatch.setattr(server, "_attach_cache_runs_soon", lambda app: calls.append("attach"))
    assert server.start_background(object(), "127.0.0.1", 1, ephemeral=True) is None
    assert calls == []


def test_normal_start_still_resumes(monkeypatch):
    calls = []
    monkeypatch.setattr(job_resume, "resume_soon", lambda *a, **k: calls.append("resume"))
    monkeypatch.setattr(job_resume, "configure", lambda *a, **k: calls.append("configure"))
    monkeypatch.setattr(server, "_attach_cache_runs_soon", lambda app: calls.append("attach"))
    import gtdebug_backend.guard as guard
    import gtdebug_backend.startup as startup
    monkeypatch.setattr(guard, "start", lambda app: calls.append("guard"))
    monkeypatch.setattr(startup, "write_port_file", lambda h, p: None)
    class A:
        workspace_root = "."
    server.start_background(A(), "127.0.0.1", 1)
    assert calls == ["guard", "attach", "configure", "resume"]
