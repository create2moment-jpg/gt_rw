"""Pure parts of tools/dev/check.py (frontend gate): result parsing, browser discovery, skip/strict. No browser is launched."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("dev_check", Path(__file__).resolve().parents[2] / "tools" / "dev" / "check.py")
assert _spec and _spec.loader
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_parse_pass_fail_and_unfinished():
    assert check.parse_frontend_title("<title>PASS 850/850 · frontend tests</title>") == (True, 850, 850)
    assert check.parse_frontend_title("<title>FAIL 848/850 · x</title>") == (False, 848, 850)
    assert check.parse_frontend_title("<title>GT Workbench frontend tests</title>") is None
    assert check.parse_frontend_title("") is None
    # A PASS with a mismatched or empty count is not trusted.
    assert check.parse_frontend_title("<title>PASS 0/0</title>")[0] is False
    assert check.parse_frontend_title("<title>PASS 3/4</title>")[0] is False


def test_find_browser_order_and_fallback():
    assert check.find_browser(None, which=lambda n: "/x/chromium" if n == "chromium" else None,
                              exists=lambda p: False) == "/x/chromium"
    assert check.find_browser(None, which=lambda n: None, exists=lambda p: p == "/b/edge", paths=["/a", "/b/edge"]) == "/b/edge"
    assert check.find_browser(None, which=lambda n: None, exists=lambda p: False) is None
    assert check.find_browser("/o/chrome", which=lambda n: "/w", exists=lambda p: p == "/o/chrome") == "/o/chrome"
    assert check.find_browser("/missing", which=lambda n: "/w", exists=lambda p: False) is None


def test_skip_and_strict(capsys):
    assert check.frontend_outcome(None, strict=False) is True
    assert "frontend suite skipped: no Chrome" in capsys.readouterr().out
    assert check.frontend_outcome(None, strict=True) is False
    assert check.frontend_outcome("/x/chrome", strict=True) is None


def test_explicit_missing_browser_is_an_error_not_a_skip(capsys):
    assert check.frontend_outcome(None, strict=False, explicit=True) is False
    assert "NOT RUN" in capsys.readouterr().out
    assert check.frontend_outcome(None, strict=False) is True
    assert "skipped: no Chrome" in capsys.readouterr().out


def test_load_error_title_is_a_failure():
    assert check.parse_frontend_title("<title>FAIL (load error) · frontend tests</title>") == (False, 0, 0)


def test_find_browser_prefers_non_snap():
    got = check.find_browser(None, which=lambda n: "/snap/bin/chromium" if n == "chromium" else None,
                             exists=lambda p: p == "/usr/bin/google-chrome", paths=["/usr/bin/google-chrome"])
    assert got == "/usr/bin/google-chrome"
    only_snap = check.find_browser(None, which=lambda n: "/snap/bin/chromium" if n == "chromium" else None,
                                   exists=lambda p: False, paths=[])
    assert only_snap == "/snap/bin/chromium"


def test_browser_flags_root_and_linux():
    f = check.browser_flags("/p", 0, "linux")
    assert "--no-sandbox" in f and "--disable-dev-shm-usage" in f and "--user-data-dir=/p" in f
    g = check.browser_flags("/p", 1000, "win32")
    assert "--no-sandbox" not in g and "--disable-dev-shm-usage" not in g


def test_main_flag_combinations(monkeypatch):
    calls = []
    monkeypatch.setattr(check, "run", lambda cmd, label: calls.append(label) or True)
    monkeypatch.setattr(check, "run_frontend", lambda b, py: calls.append("frontend") or True)
    monkeypatch.setattr(check, "find_browser", lambda override=None, **k: "/b/chrome")
    assert check.main(["--fast"]) == 0 and "frontend" not in calls
    calls.clear()
    assert check.main(["--fast", "--frontend"]) == 0 and "frontend" in calls
    calls.clear()
    assert check.main(["--only-frontend"]) == 0 and calls == ["frontend"]
    monkeypatch.setattr(check, "find_browser", lambda override=None, **k: None)
    assert check.main(["--fast", "--frontend"]) == 0          # default: skipped, not failed
    assert check.main(["--fast", "--frontend", "--strict"]) == 1
    assert check.main(["--only-frontend"]) == 1
