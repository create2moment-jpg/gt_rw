"""W32: the model server's HTTP handler sets TCP_NODELAY (headers and body are separate small writes; with Nagle on,
a reused keep-alive connection waited ~40 ms on Linux for the client's delayed ACK)."""
from __future__ import annotations

import http.client
import socket
import unittest

from gtdebug_live.server import LiveServer
from gtdebug_live.sessions import SessionStore
from test_live_adapter import FakeEngine


class NodelayTests(unittest.TestCase):
    def test_handler_sets_tcp_nodelay(self):
        srv = LiveServer(SessionStore({"fake": FakeEngine()}))
        base = srv.make_handler()
        self.assertTrue(base.disable_nagle_algorithm)
        seen: list[int] = []
        orig = base.setup

        def setup(handler):
            orig(handler)
            seen.append(handler.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
        srv.make_handler = lambda: type("Probe", (base,), {"setup": setup})   # serve_background builds the handler
        _t, port = srv.serve_background("127.0.0.1", 0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            for _ in range(2):
                c.request("GET", "/v1/health", headers={"Host": f"127.0.0.1:{port}"})
                self.assertEqual(c.getresponse().read()[:1], b"{")
            c.close()
        finally:
            srv.shutdown()
        self.assertTrue(seen and all(seen), seen)


if __name__ == "__main__":
    unittest.main()
