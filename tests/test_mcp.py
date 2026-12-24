import io
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

from silly_rag import __version__, cli


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class McpTests(unittest.TestCase):
    def make_args(self, port=None):
        return SimpleNamespace(
            collection="sample", mcp_timeout=2, mcp_port=port, mcp_host="127.0.0.1",
            verbose=0, system_prompt="", chat_model="chat",
        )

    def test_stdio_banner_and_ping(self):
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-06-18"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        ]
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO("\n".join(lines) + "\n")), \
                patch("sys.stdout", out), redirect_stderr(err):
            cli.cmd_mcp(self.make_args())
        self.assertIn(f"silly-rag {__version__}", err.getvalue())
        self.assertIn("stdio", err.getvalue())
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2])
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(replies[1]["result"], {})

    def test_http_transport(self):
        port = _free_port()
        err = io.StringIO()
        args = self.make_args(port)
        with patch.object(cli, "_search", return_value=[{"id": "a.py", "content": "x"}]):
            with redirect_stderr(err):
                threading.Thread(target=cli.cmd_mcp, args=(args,), daemon=True).start()
                url = f"http://127.0.0.1:{port}/mcp"
                for _ in range(50):
                    if "listening" in err.getvalue():
                        break
                    time.sleep(0.05)

            def post(body, origin=None):
                req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                             headers={"Content-Type": "application/json",
                                                      "Accept": "application/json, text/event-stream"})
                if origin:
                    req.add_header("Origin", origin)
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, resp.read()
                except urllib.error.HTTPError as exc:
                    return exc.code, exc.read()

            self.assertIn(f"silly-rag {__version__}", err.getvalue())
            self.assertIn(f"http://127.0.0.1:{port}/mcp", err.getvalue())

            status, body = post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                 "params": {"protocolVersion": "2099-01-01"}})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["result"]["protocolVersion"],
                             cli.MCP_PROTOCOL_VERSIONS[-1])

            status, body = post({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self.assertEqual((status, body), (202, b""))

            status, body = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                 "params": {"name": "search", "arguments": {"query": "q"}}})
            self.assertEqual(status, 200)
            self.assertIn("a.py", json.loads(body)["result"]["content"][0]["text"])

            # Scope applies to one request only: the next unscoped call sees the configured rules.
            args.path_rules = cli.PathRules((), [("docs/*", -1.0)])
            with patch.object(cli, "_search", return_value=[]) as search:
                for scope in ({"only": ["app/*"], "boost": ["docs/*=0"]}, {}):
                    status, _ = post({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                      "params": {"name": "search", "arguments": {"query": "q", **scope}}})
                    self.assertEqual(status, 200)
                status, body = post({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                     "params": {"name": "search", "arguments": {"query": "q", "only": "app/*"}}})
            self.assertEqual((status, json.loads(body)["error"]["code"]), (200, -32602))
            scoped, plain = (c.args[0].path_rules for c in search.call_args_list)
            self.assertEqual((scoped.only, scoped.boosts), (("app/*",), (("docs/*", 0.0), ("docs/*", -1.0))))
            self.assertIs(plain, args.path_rules)

            status, _ = post({"jsonrpc": "2.0", "id": 3, "method": "ping"}, origin="https://evil.example")
            self.assertEqual(status, 403)

            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(url, timeout=5)
            self.assertEqual(caught.exception.code, 405)

    def test_port_in_use_is_a_user_error(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            args = self.make_args(s.getsockname()[1])
            with self.assertRaises(cli.UserError):
                cli.cmd_mcp(args)


if __name__ == "__main__":
    unittest.main()
