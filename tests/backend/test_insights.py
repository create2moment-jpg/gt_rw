"""Extension 'insights': routes, prompt library validity, AI proxy against a MOCK local server, refusal of
non-localhost endpoints, graceful errors when the endpoint is down. The real endpoint (8081) is never called."""
import http.client
import json
import os
import re
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from helpers import WS, synth_runs, tmpdir
from gtdebug_backend.ext import insights as I
from gtdebug_backend.server import App, make_server

SEQ = "seq_0001"
CATS = ("understanding_run", "fp_fn_forensics", "query_behaviour", "sampling", "temporal", "tracking", "sensors",
        "losses_training", "evaluation_metrics", "design_questions", "code_navigation")


class MockAI:
    """OpenAI-compatible mock on 127.0.0.1:<free port>; records requests."""

    def __init__(self, mode="ok"):
        self.requests = []
        self.mode = mode
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj, headers=None):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                outer.requests.append(("GET", self.path, None))
                if outer.mode == "redirect":
                    return self._send(302, {}, {"Location": "http://example.com/v1/models"})
                if self.path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": "mock-model"}]})
                self._send(404, {"error": "nope"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode())
                outer.requests.append(("POST", self.path, body))
                if outer.mode == "redirect":
                    return self._send(302, {}, {"Location": "http://example.com/v1/chat/completions"})
                if outer.mode == "error":
                    return self._send(500, {"error": "model crashed"})
                if self.path == "/v1/chat/completions":
                    q = body["messages"][-1]["content"]
                    return self._send(200, {"model": "mock-model", "choices": [
                        {"message": {"role": "assistant", "content": f"MOCK ANSWER to: {q[:40]}"}}],
                        "usage": {"total_tokens": 42}})
                self._send(404, {"error": "nope"})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def free_closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class PromptLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = os.path.join(WS, "knowledge", "prompts")
        cls.docs = {}
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    cls.docs[f] = json.load(fh)
        cls.ph = cls.docs["_placeholders.json"]

    def test_library(self):
        prompts = [p for f, d in self.docs.items() if f != "_placeholders.json" for p in d["prompts"]]
        self.assertGreaterEqual(len(prompts), 300)
        ids = [p["id"] for p in prompts]
        self.assertEqual(len(ids), len(set(ids)), "unique prompt ids")
        cats = {d["category"] for f, d in self.docs.items() if f != "_placeholders.json"}
        for c in CATS:
            self.assertIn(c, cats)
        known = set(self.ph["placeholders"])
        ctx_keys = set(self.ph["context_keys"])
        ref_docs = 0
        for p in prompts:
            for k in ("id", "title", "template", "placeholders", "context", "why", "docs"):
                self.assertIn(k, p, p.get("id"))
            used = sorted(set(re.findall(r"\{([a-z_]+)\}", p["template"])))
            self.assertEqual(used, sorted(p["placeholders"]), f"{p['id']}: placeholders not declared exactly")
            for k in used:
                self.assertIn(k, known, f"{p['id']}: unknown placeholder {k}")
            for c in p["context"]:
                self.assertIn(c, ctx_keys, p["id"])
            self.assertTrue(p["docs"], p["id"])
            for path in p["docs"]:
                self.assertTrue(os.path.exists(os.path.join(WS, path)), f"{p['id']}: missing doc {path}")
            if any(x.startswith(("docs/ground_truth", "docs/design_study")) for x in p["docs"]):
                ref_docs += 1
        self.assertGreater(ref_docs, 250, "most prompts are grounded in ground_truth / design_study docs")

    def test_render(self):
        t, missing = I.render_template("run {run} det {det_id}", {"run": "r", "det_id": 0})
        self.assertEqual((t, missing), ("run r det 0", []))
        t, missing = I.render_template("run {run} det {det_id}", {"run": "r"})
        self.assertEqual(missing, ["det_id"])


class UrlPolicyTests(unittest.TestCase):
    def test_validate_base_url(self):
        ok = ["http://127.0.0.1:8081/v1", "http://localhost:1234/v1", "http://[::1]:8081/v1", "https://127.0.0.2/v1"]
        for u in ok:
            self.assertTrue(I.validate_base_url(u)[0], u)
        bad = ["http://example.com/v1", "http://10.0.0.5:8081/v1", "https://api.openai.com/v1",
               "http://127.0.0.1.evil.com/v1", "ftp://127.0.0.1/v1", "", None, "http://user:pw@127.0.0.1/v1"]
        for u in bad:
            self.assertFalse(I.validate_base_url(u)[0], u)
        self.assertTrue(I.validate_base_url("http://example.com/v1", allow_remote=True)[0])

    def test_config_file_refusal(self):
        root = tmpdir()
        os.makedirs(os.path.join(root, "frontend"))
        cfg = os.path.join(root, "ai.toml")
        with open(cfg, "w") as f:
            f.write('[ai]\nbase_url = "http://example.com/v1"\nmodel = "x"\n')
        app = App(os.path.join(root, "runs"), os.path.join(root, "s"), os.path.join(root, "frontend"))
        app.ext_state["insights"] = {"config_path": cfg}
        c = I.load_config(app)
        self.assertFalse(c["valid"])
        self.assertIn("non-localhost", c["error"])
        h = I.ai_health(app)
        self.assertFalse(h["ok"])
        self.assertEqual(h["kind"], "refused")
        with open(cfg, "w") as f:
            f.write('[ai]\nbase_url = "http://example.com/v1"\nallow_remote = true\n')
        os.utime(cfg, (1, 1))  # force a different mtime
        self.assertTrue(I.load_config(app)["valid"])

    def test_workspace_config(self):
        root = tmpdir()
        app = App(os.path.join(root, "r"), os.path.join(root, "s"), os.path.join(WS, "frontend"))
        c = I.load_config(app)
        self.assertTrue(c["valid"], c["error"])
        self.assertEqual(c["ai"]["base_url"], "http://127.0.0.1:8081/v1")
        self.assertFalse(c["ai"]["allow_remote"])


class InsightsApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = synth_runs()
        root = tmpdir()
        cls.mock = MockAI()
        cls.app = App(s["runs_dir"], os.path.join(root, "sessions"), os.path.join(WS, "frontend"))
        # never the real endpoint: point the extension at the mock before any request
        cls.app.ext_state["insights"] = {"ai_config": {"base_url": cls.mock.base, "model": "mock-model",
                                                       "timeout_s": 10, "health_timeout_s": 2}}
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.mock.close()

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, json.loads(out.decode()) if out else None

    def set_ai(self, **kw):
        self.app.ext_state["insights"]["ai_config"] = dict({"base_url": self.mock.base, "model": "mock-model",
                                                            "timeout_s": 10, "health_timeout_s": 2}, **kw)

    def test_catalogue_and_run(self):
        st, cat = self.req("GET", "/api/x/insights/studies")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(cat["count"], 300)
        st, one = self.req("GET", "/api/x/insights/studies/tt.end_reasons")
        self.assertEqual(one["category"], "temporal")
        st, ap = self.req("GET", "/api/x/insights/applicable/synth_a")
        self.assertEqual(st, 200)
        self.assertFalse(ap["studies"]["rc.totals_delta"]["applicable"])
        st, doc = self.req("POST", "/api/x/insights/run", {"run": "synth_a", "categories": ["duplicates", "temporal"]})
        self.assertEqual(st, 200, doc)
        self.assertEqual(doc["summary"]["status"]["error"], 0)
        self.assertTrue(doc["ranked_findings"])
        st, again = self.req("POST", "/api/x/insights/run", {"run": "synth_a", "ids": ["du.rate"]})
        self.assertEqual(again["cached"], 1)
        st, res = self.req("GET", "/api/x/insights/results/synth_a")
        self.assertEqual(st, 200)
        ids = {r["study_id"] for r in res["results"]}
        self.assertIn("du.rate", ids)
        self.assertIn("tt.end_reasons", ids)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", "/api/x/insights/export/synth_a")
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(r.read())["schema"], "gtdebug.studies")
        st, err = self.req("GET", "/api/x/insights/results/synth_b")
        self.assertEqual(st, 404)
        st, err = self.req("POST", "/api/x/insights/run", {"run": "nope"})
        self.assertEqual(st, 404)

    def test_prompts_routes(self):
        st, lib = self.req("GET", "/api/x/insights/prompts")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(lib["count"], 300)
        self.assertEqual(lib["problems"], [])
        st, r = self.req("POST", "/api/x/insights/prompts/render",
                         {"prompt_id": "fp_fn_forensics.fp_card", "values": {"det_id": 1, "run": "synth_a"}})
        self.assertEqual(st, 200)
        self.assertIn("synth_a", r["text"])
        self.assertIn("seq", r["missing"])
        st, d = self.req("GET", "/api/x/insights/docs/search?q=eviction%20top-256%20F-32")
        self.assertEqual(st, 200)
        self.assertTrue(any("11_findings" in x["path"] for x in d["results"]), d["results"])

    def test_context(self):
        st, c = self.req("POST", "/api/x/insights/context", {
            "run": "synth_a", "prompt_id": "fp_fn_forensics.fp_card",
            "values": {"run": "synth_a", "seq": SEQ, "frame": 5, "det_id": 0},
            "selection": {"seq": SEQ, "frame": 5, "det": 0}})
        self.assertEqual(st, 200, c)
        names = [p["name"] for p in c["parts"]]
        for n in ("run", "selection", "docs"):
            self.assertIn(n, names)
        self.assertLessEqual(c["chars"], c["max_context_chars"])
        self.assertIn('"detection_analysis"', c["context"])

    def test_health_and_chat_with_mock(self):
        self.set_ai()
        st, h = self.req("GET", "/api/x/insights/health")
        self.assertEqual(st, 200)
        self.assertTrue(h["ok"], h)
        self.assertEqual(h["models"], ["mock-model"])
        n0 = len(self.mock.requests)
        st, r = self.req("POST", "/api/x/insights/chat", {
            "run": "synth_a", "question": "Why are tracks evicted?", "selection": {"seq": SEQ, "frame": 3}})
        self.assertEqual(st, 200, r)
        self.assertTrue(r["answer"].startswith("MOCK ANSWER"))
        self.assertTrue(r["context_used"])
        sent = [x for x in self.mock.requests[n0:] if x[0] == "POST"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][1], "/v1/chat/completions")
        msgs = sent[0][2]["messages"]
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn(r["context_used"], msgs[0]["content"], "the exact context is what was sent")
        self.assertEqual(msgs[-1]["content"], "Why are tracks evicted?")
        # an edited context is sent verbatim
        st, r2 = self.req("POST", "/api/x/insights/chat", {"question": "q2", "context": "MY EDITED CONTEXT"})
        self.assertEqual(st, 200)
        self.assertEqual(r2["context_used"], "MY EDITED CONTEXT")
        self.assertIn("MY EDITED CONTEXT", self.mock.requests[-1][2]["messages"][0]["content"])
        st, e = self.req("POST", "/api/x/insights/chat", {"context": "x"})
        self.assertEqual(st, 400)

    def test_endpoint_down(self):
        self.set_ai(base_url=f"http://127.0.0.1:{free_closed_port()}/v1", timeout_s=3)
        try:
            st, h = self.req("GET", "/api/x/insights/health")
            self.assertEqual(st, 200)
            self.assertFalse(h["ok"])
            st, e = self.req("POST", "/api/x/insights/chat", {"run": "synth_a", "question": "hello"})
            self.assertEqual(st, 503)
            self.assertEqual(e["error"]["code"], "ai_unavailable")
            self.assertIn("not reachable", e["error"]["message"])
            self.assertTrue(e["error"]["details"]["context_used"])
        finally:
            self.set_ai()

    def test_endpoint_http_error_and_redirect(self):
        for mode in ("error", "redirect"):
            self.mock.mode = mode
            try:
                st, e = self.req("POST", "/api/x/insights/chat", {"question": "hello", "context": "c"})
                self.assertEqual(st, 503, (mode, e))
                self.assertEqual(e["error"]["code"], "ai_unavailable")
            finally:
                self.mock.mode = "ok"
        # the redirect target was never contacted (only the mock received requests)
        self.assertTrue(all(isinstance(x[1], str) and x[1].startswith("/v1/") for x in self.mock.requests))

    def test_refuses_remote(self):
        self.set_ai(base_url="http://example.com/v1")
        n0 = len(self.mock.requests)
        try:
            st, e = self.req("POST", "/api/x/insights/chat", {"question": "hello", "context": "c"})
            self.assertEqual(st, 403)
            self.assertEqual(e["error"]["code"], "ai_refused")
            st, h = self.req("GET", "/api/x/insights/health")
            self.assertFalse(h["ok"])
            self.assertEqual(h["kind"], "refused")
            st, cfg = self.req("GET", "/api/x/insights/config")
            self.assertFalse(cfg["valid"])
        finally:
            self.set_ai()
        self.assertEqual(len(self.mock.requests), n0)


if __name__ == "__main__":
    unittest.main()
