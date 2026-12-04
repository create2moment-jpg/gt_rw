"""W32.3: background jobs running when the server stopped are resumed at the next start (jobs/resume.py)."""
import http.server
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace as NS

from gtdebug_backend.jobs import resume as R


def fake_job(key="k1", kind="summary"):
    return NS(spec=NS(key=key), kind=kind)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.ws = tempfile.mkdtemp(prefix="gtwb_resume_")
        R.configure(self.ws)

    def tearDown(self):
        R.end()
        R.configure(None)
        shutil.rmtree(self.ws, ignore_errors=True)

    def test_record_while_pending_and_drop_when_final(self):
        R.begin("POST", "/api/x/insights/studies/run?wait=2")
        R.set_body(b'{"ids": ["a"]}')
        R.note(fake_job("key-a", "studies"))
        R.end()
        recs = R.pending()
        self.assertEqual(len(recs), 1)
        self.assertEqual((recs[0]["method"], recs[0]["body"], recs[0]["kind"]), ("POST", '{"ids": ["a"]}', "studies"))
        R.drop("key-a")
        self.assertEqual(R.pending(), [])

    def test_nothing_recorded_outside_a_request_or_for_non_api_paths(self):
        R.end()
        R.note(fake_job())
        R.begin("GET", "/static/index.html")
        R.note(fake_job())
        self.assertEqual(R.pending(), [])

    def test_stale_and_broken_records_are_removed(self):
        R.begin("GET", "/api/runs/x/summary")
        R.note(fake_job("old"))
        p = R.pending()[0]["_file"]
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        rec["recorded"] = time.time() - R.MAX_AGE_S - 10
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        with open(os.path.join(os.path.dirname(p), "broken.json"), "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(R.pending(), [])
        self.assertEqual(os.listdir(os.path.dirname(p)), [])

    def test_wait0(self):
        self.assertEqual(R._with_wait0("/api/runs/x/summary"), "/api/runs/x/summary?wait=0")
        self.assertEqual(R._with_wait0("/api/runs/x/summary?score_thr=0.3&wait=5"), "/api/runs/x/summary?score_thr=0.3&wait=0")
        self.assertEqual(R._with_wait0("/api/runs/x/summary?force=1&wait=0"), "/api/runs/x/summary?wait=0")  # resume, not redo

    def test_resume_replays_the_requests(self):
        seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def _ok(self, st):
                n = int(self.headers.get("Content-Length") or 0)
                seen.append((self.command, self.path, self.rfile.read(n).decode() if n else None))
                self.send_response(st)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                self._ok(202 if "summary" in self.path else 404)

            def do_POST(self):
                self._ok(202)

            def log_message(self, format, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            R.begin("GET", "/api/runs/x/summary?score_thr=0.3")
            R.note(fake_job("s"))
            R.begin("POST", "/api/x/insights/studies/x")
            R.set_body(b'{"ids": null}')
            R.note(fake_job("st", "studies"))
            R.begin("GET", "/api/runs/gone/tracks/s1")
            R.note(fake_job("gone", "tracks"))
            R.end()
            res = R.resume_now("127.0.0.1", srv.server_address[1])
            self.assertEqual(len(res), 3)
            self.assertIn(("GET", "/api/runs/x/summary?score_thr=0.3&wait=0", None), seen)
            self.assertIn(("POST", "/api/x/insights/studies/x?wait=0", '{"ids": null}'), seen)
            left = {r["job_key"] for r in R.pending()}
            self.assertEqual(left, {"s", "st"})   # 404: the run is gone, its record is dropped
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
