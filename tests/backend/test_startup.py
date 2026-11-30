"""Port selection, busy-port fallback, exclusive bind and the access hint (backend/gtdebug_backend/startup.py)."""
import errno
import os
import socket
import tempfile
import unittest

import helpers  # noqa: F401  (puts backend/ on sys.path)
from gtdebug_backend import startup
from gtdebug_backend.server import App, make_server


class _Busy(OSError):
    def __init__(self) -> None:
        super().__init__(errno.EADDRINUSE, "Address already in use")


class _Fake:
    def __init__(self, port: int) -> None:
        self.server_address = ("127.0.0.1", port)


class PortConfigTests(unittest.TestCase):
    def test_precedence_cli_env_config_default(self):
        with tempfile.TemporaryDirectory() as ws:
            self.assertEqual(startup.configured_port(None, ws, {}), (8765, "default"))
            os.makedirs(os.path.join(ws, "config"))
            with open(os.path.join(ws, "config", "server.toml"), "w", encoding="utf-8") as fh:
                fh.write("[server]\nport = 9100\n")
            self.assertEqual(startup.configured_port(None, ws, {}), (9100, "config"))
            self.assertEqual(startup.configured_port(None, ws, {"GTWB_PORT": "9200"}), (9200, "env"))
            self.assertEqual(startup.configured_port(9300, ws, {"GTWB_PORT": "9200"}), (9300, "cli"))
            with self.assertRaises(SystemExit):
                startup.configured_port(None, ws, {"GTWB_PORT": "abc"})


class BindFallbackTests(unittest.TestCase):
    def test_busy_ports_are_skipped(self):
        busy = {8765, 8766}

        def factory(p: int):
            if p in busy:
                raise _Busy()
            return _Fake(p)
        srv, port, skipped = startup.bind_first_free(factory, 8765)
        self.assertEqual((port, skipped), (8767, [8765, 8766]))
        self.assertIsInstance(srv, _Fake)

    def test_no_auto_fails_and_other_errors_propagate(self):
        def busy(_p: int):
            raise _Busy()
        with self.assertRaises(SystemExit):
            startup.bind_first_free(busy, 8765, auto=False)
        with self.assertRaises(SystemExit):
            startup.bind_first_free(busy, 8765, tries=3)

        def denied(_p: int):
            raise PermissionError(errno.EACCES, "denied")
        with self.assertRaises(PermissionError):
            startup.bind_first_free(denied, 80)

    def test_windows_addr_in_use_code(self):
        err = OSError(10048, "WSAEADDRINUSE")
        self.assertTrue(startup.is_addr_in_use(err))


class RealSocketTests(unittest.TestCase):
    """A real listener on a port must make the workbench server move to another port (also on Windows)."""

    def test_busy_real_port_moves_on(self):
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            app = App(tmp, tmp, tmp, False)
            srv, port, skipped = startup.bind_first_free(lambda p: make_server(app, "127.0.0.1", p), busy_port,
                                                         tries=10)
            try:
                self.assertNotEqual(port, busy_port)
                self.assertIn(busy_port, skipped)
            finally:
                srv.server_close()
                blocker.close()

    def test_port_zero_picks_any(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = App(tmp, tmp, tmp, False)
            srv, port, skipped = startup.bind_first_free(lambda p: make_server(app, "127.0.0.1", p), 0)
            try:
                self.assertGreater(port, 0)
                self.assertEqual(skipped, [])
            finally:
                srv.server_close()


class HintAndPortFileTests(unittest.TestCase):
    def test_hint_contains_ssh_for_loopback(self):
        h = startup.access_hint("127.0.0.1", 9001)
        self.assertIn("ssh -N -L 9001:127.0.0.1:9001", h)
        self.assertIn("http://localhost:9001/", h)
        self.assertIn("no authentication", startup.access_hint("0.0.0.0", 9001))

    def test_port_file_written_and_removed(self):
        with tempfile.TemporaryDirectory() as d:
            path = startup.write_port_file("127.0.0.1", 9002, d)
            self.assertIsNotNone(path)
            assert path is not None
            with open(path, encoding="utf-8") as fh:
                self.assertIn('"port": 9002', fh.read())
            startup.remove_port_file(path)
            self.assertFalse(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
