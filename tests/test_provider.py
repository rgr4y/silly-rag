import io
import json
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from silly_rag import cli, store

MODEL = "qwen/qwen3-embedding-8b"


class ProviderPinTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "a.txt").write_text("alpha")
        self.settings = {
            "REPO": str(self.root),
            "SRAG_DB": str(self.root / "index.db"),
            "EMBED_MODEL": MODEL,
            "EMBED_BASE_URL": "https://openrouter.example/api/v1",
            "EMBED_API_KEY": "test-key",
            "COLLECTION": "demo",
        }
        openai = patch.object(cli, "OpenAI")
        self.openai = openai.start()
        self.addCleanup(openai.stop)
        self.client = MagicMock()
        self.openai.return_value.__enter__.return_value = self.client
        self.client.embeddings.create.side_effect = lambda **kw: SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i in range(len(kw["input"]))])

    def run_cli(self, *args):
        out = io.StringIO()
        with (
            patch.object(cli, "load_settings", return_value=self.settings),
            patch.object(cli, "_can_prompt_tty", return_value=False),
            patch.object(sys, "argv", ["srag", *args]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            cli.main()
        return out.getvalue()

    def space(self):
        with closing(store.Store(self.settings["SRAG_DB"])) as db:
            return db.db.execute("SELECT space FROM collections WHERE name='demo'").fetchone()[0]

    def test_pinned_provider_routes_every_request_and_defines_the_space(self):
        self.settings["EMBED_PROVIDER"] = "nebius"
        self.run_cli("index")
        report = json.loads(self.run_cli("explain", "alpha", "--json"))
        routing = {"provider": {"only": ["nebius"], "allow_fallbacks": False, "data_collection": "deny"}}
        calls = self.client.embeddings.create.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call.kwargs["extra_body"] == routing for call in calls))
        self.assertEqual(self.space(), "raw-v1:provider=nebius")
        self.assertEqual(report["space"], "raw-v1:provider=nebius")

    def test_changing_or_dropping_the_provider_is_rejected(self):
        self.settings["EMBED_PROVIDER"] = "nebius"
        self.run_cli("index")
        self.client.embeddings.create.reset_mock()
        for provider in ("deepinfra", ""):
            self.settings["EMBED_PROVIDER"] = provider
            with self.subTest(provider=provider), self.assertRaisesRegex(SystemExit, "Embedding mismatch"):
                self.run_cli("explain", "alpha")
        self.client.embeddings.create.assert_not_called()

    def test_provider_combines_with_embed_space_and_flag(self):
        self.settings["EMBED_SPACE"] = "r2"
        self.run_cli("--embed-provider", "nebius/bf16", "index")
        self.assertEqual(self.space(), "raw-v1:r2;provider=nebius/bf16")

    def test_unpinned_requests_send_no_routing(self):
        self.run_cli("index")
        self.assertNotIn("extra_body", self.client.embeddings.create.call_args.kwargs)
        self.assertEqual(self.space(), "raw-v1")

    def test_invalid_slug_fails_before_any_request(self):
        for bad in ("nebius,deepinfra", "nebius deepinfra", "/nebius", "nebius/"):
            self.settings["EMBED_PROVIDER"] = bad
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.run_cli("index")
        self.openai.assert_not_called()

    def test_chat_requests_are_never_pinned(self):
        self.settings.update(EMBED_PROVIDER="nebius", OPENAI_API_KEY="chat-key")
        self.run_cli("index")
        self.client.chat.completions.create.return_value = []
        self.run_cli("ask", "alpha")
        self.assertNotIn("extra_body", self.client.chat.completions.create.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
