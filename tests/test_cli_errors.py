import errno
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from openai import APIConnectionError, APIStatusError, APITimeoutError

from silly_rag import cli
from silly_rag.cli import httpx


class ErrorTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            base_url="https://chat.example/v1", api_key="private",
            embed_base_url="https://user:private@embed.example:123/private?key=private",
            embed_api_key="private", mcp_timeout=2, mcp_port=None, collection="sample",
            chat_model="chat", system_prompt="", query="test", ansi_out=False,
        )
        self.request = httpx.Request("POST", "https://embed.example/v1/embeddings")
        client = patch.object(cli, "OpenAI")
        self.client = client.start().return_value.__enter__.return_value
        self.addCleanup(client.stop)

    def test_no_route_shows_service_and_host_without_credentials(self):
        wrapped = httpx.ConnectError("private")
        wrapped.__context__ = OSError(errno.EHOSTUNREACH, "private")
        error = APIConnectionError(request=self.request)
        error.__cause__ = wrapped
        with self.assertRaises(cli.UserError) as caught:
            with cli._api_client(self.args, "embedding"):
                raise error
        message = str(caught.exception)
        for expected in ("No route to host", "embedding", "embed.example:123", "EMBED_BASE_URL"):
            self.assertIn(expected, message)
        self.assertNotIn("private", message)

    def test_http_errors_omit_response_and_key(self):
        for code, hint in [(401, "EMBED_API_KEY"), (404, "/embeddings"), (429, "Rate limit")]:
            with self.subTest(code=code), self.assertRaises(cli.UserError) as caught:
                with cli._api_client(self.args, "embedding"):
                    response = httpx.Response(code, request=self.request)
                    raise APIStatusError("private", response=response, body="private")
            self.assertIn(hint, str(caught.exception))
            self.assertNotIn("private", str(caught.exception))

    def test_timeout(self):
        with self.assertRaisesRegex(cli.UserError, "Timed out.*chat service"):
            with cli._api_client(self.args, "chat"):
                raise APITimeoutError(request=self.request)

    def test_chat_stream_failure(self):
        def interrupted():
            raise httpx.ReadError("private")
            yield

        self.client.chat.completions.create.return_value = interrupted()
        with patch.object(cli, "_search", return_value=[]):
            with self.assertRaisesRegex(cli.UserError, "chat service.*OPENAI_BASE_URL"):
                cli.cmd_ask(self.args)

    def test_interactive_failure_accepts_next_question(self):
        store = SimpleNamespace(count=lambda _: 1, close=lambda: None)
        errors = io.StringIO()
        with patch.object(cli, "_store", return_value=store), redirect_stderr(errors), \
                patch("builtins.input", side_effect=["one", "two", ""]), \
                patch.object(cli, "cmd_ask", side_effect=[cli.UserError("Offline"), None]) as ask:
            cli.cmd_chat(self.args)
        self.assertEqual(ask.call_count, 2)
        self.assertIn("Offline", errors.getvalue())

    def test_unexpected_failure_is_nonzero_and_redacted(self):
        with patch.object(cli, "_main", side_effect=RuntimeError("private")):
            with self.assertRaises(SystemExit) as caught:
                cli.main()
        self.assertIn("RuntimeError", str(caught.exception))
        self.assertNotIn("private", str(caught.exception))

    def test_mcp_keeps_json_protocol(self):
        request = {"id": 5, "method": "tools/call",
                   "params": {"name": "search", "arguments": {"query": "what"}}}
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO(json.dumps(request) + "\n")), \
                patch.object(cli, "_search", side_effect=RuntimeError("private")), \
                redirect_stdout(output):
            cli.cmd_mcp(self.args)
        reply = json.loads(output.getvalue())
        self.assertEqual(reply["id"], 5)
        self.assertIn("RuntimeError", reply["error"]["message"])
        self.assertNotIn("private", output.getvalue())
