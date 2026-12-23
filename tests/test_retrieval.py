import io
import json
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from silly_rag import cli, store


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = "text-embedding-qwen3-embedding-0.6b"
        self.settings = {
            "REPO": str(self.root),
            "SRAG_DB": str(self.root / "index.db"),
            "EMBED_MODEL": self.model,
            "COLLECTION": "demo",
            "TOP_K": "3",
        }
        with closing(store.Store(self.settings["SRAG_DB"])) as db, db.db:
            cid = db._ensure_collection("demo", self.model, 2)
            keys = [
                "a.py#L1-L1",
                "a.py#L1-L1~2",
                "a.py#L3-L3",
                "b.py#L1-L1",
                "c.py#L1-L1",
            ]
            db.db.executemany(
                "INSERT INTO embeddings VALUES (?,?,?,?)",
                [
                    (cid, key, "private content", store._pack([1, i]))
                    for i, key in enumerate(keys)
                ],
            )
        api = patch.object(cli, "_api_client")
        self.api = api.start()
        self.addCleanup(api.stop)
        self.create = self.api.return_value.__enter__.return_value.embeddings.create
        self.create.side_effect = lambda input, model: SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=[1, 0]) for i in range(len(input))]
        )

    def run_cli(self, *args, stdin=""):
        out = io.StringIO()
        with (
            patch.object(cli, "load_settings", return_value=self.settings),
            patch.object(sys, "argv", ["srag", *args]),
            patch.object(sys, "stdin", io.StringIO(stdin)),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            cli.main()
        return out.getvalue()

    def test_explain_counts_and_timing_without_chat_or_content(self):
        for fast in {False, store._HAS_NUMPY}:
            self.api.reset_mock()
            with self.subTest(fast=fast), patch.object(store, "_HAS_NUMPY", fast):
                raw = self.run_cli("explain", "find orders", "--json", "--diverse")
                report = json.loads(raw)
                self.assertNotIn("private content", raw)
                self.assertEqual(report["backend"], "numpy" if fast else "python")
                self.assertEqual(report["prefix"], "qwen3-dual")
                self.assertEqual(report["query_vectors"], 2)
                self.assertEqual(report["dimensions"], 2)
                self.assertEqual(report["chunks"], 5)
                self.assertEqual(report["examined"], 5)
                self.assertEqual(report["excluded"], 2)
                self.assertEqual(report["unique_files"], 3)
                self.assertEqual(report["selected"], 3)
                for field in ("total_ms", "rank_ms", "fetch_ms", "embed_ms"):
                    self.assertGreaterEqual(report[field], 0)
                self.assertEqual(
                    [row["id"] for row in report["results"]],
                    ["a.py#L1-L1", "b.py#L1-L1", "c.py#L1-L1"],
                )
                self.api.assert_called_once()
                self.assertEqual(self.api.call_args.args[1], "embedding")
                self.create.assert_called_once()
                queries = self.create.call_args.kwargs["input"]
                self.assertEqual(len(queries), 2)
                self.assertIn("source code", queries[0])
                self.assertIn("documentation", queries[1])
                for query in queries:
                    self.assertTrue(query.startswith("Instruct: "))
                    self.assertTrue(query.endswith("\nQuery: find orders"))

    def test_default_and_capped_search_preserve_rank_and_return_content(self):
        def keys(*args):
            return [json.loads(line)["id"] for line in self.run_cli(*args).splitlines()]

        self.assertEqual(
            keys("search", "topic"), ["a.py#L1-L1", "a.py#L1-L1~2", "a.py#L3-L3"]
        )
        self.assertEqual(
            keys("search", "topic", "--max-per-file", "2"),
            ["a.py#L1-L1", "a.py#L1-L1~2", "b.py#L1-L1"],
        )
        self.settings["MAX_PER_FILE"] = "1"
        self.assertEqual(keys("search", "topic"), keys("--diverse", "search", "topic"))
        self.assertEqual(len(keys("--top-k", "10", "search", "topic")), 3)
        self.assertEqual(
            len(keys("--top-k", "10", "search", "topic", "--max-per-file", "0")), 5
        )
        self.assertIn("private content", self.run_cli("search", "topic"))

    def test_human_explain(self):
        out = self.run_cli("explain", "topic", "--diverse")
        self.assertIn("2 excluded", out)
        self.assertIn("c.py#L1-L1", out)
        self.assertNotIn("private content", out)

    def test_invalid_limit_and_model_mismatch_do_not_call_api(self):
        with self.assertRaises(SystemExit):
            self.run_cli("search", "topic", "--max-per-file", "-1")
        with self.assertRaisesRegex(SystemExit, "Embedding mismatch"):
            self.run_cli("--embed-model", "different", "explain", "topic")
        self.api.assert_not_called()

    def test_mcp_search_shares_diversity_and_query_prefix(self):
        request = {
            "id": 1,
            "method": "tools/call",
            "params": {"name": "search", "arguments": {"query": "topic"}},
        }
        data = json.loads(
            self.run_cli("mcp", "--diverse", stdin=json.dumps(request) + "\n")
        )
        rows = data["result"]["content"][0]["text"].splitlines()
        self.assertEqual(
            [json.loads(row)["id"] for row in rows],
            ["a.py#L1-L1", "b.py#L1-L1", "c.py#L1-L1"],
        )
        self.assertIn("Instruct:", self.create.call_args.kwargs["input"][0])

    def test_qwen_formats_only_queries(self):
        prefix, texts = cli._query_input("Qwen/Qwen3-Embedding-4B", "question")
        self.assertEqual((prefix, len(texts)), ("qwen3-dual", 2))
        for model in ("text-embedding-3-small", "unknown"):
            self.assertEqual(cli._query_input(model, "question"), ("raw", ["question"]))
        (self.root / "sample.txt").write_text("source here")
        self.settings["COLLECTION"] = "new"
        with patch.object(cli, "_can_prompt_tty", return_value=False):
            self.run_cli("index")
        text = self.create.call_args.kwargs["input"][0]
        self.assertTrue(text.startswith("# file: sample.txt"))
        self.assertNotIn("Instruct:", text)

    def test_diverse_selection_reaches_past_a_full_block(self):
        with closing(store.Store(self.settings["SRAG_DB"])) as db:
            cid = db._collection_id("demo")
            db.db.executemany(
                "INSERT INTO embeddings VALUES (?,?,?,?)",
                (
                    (cid, f"a.py#L{i}-L{i}", "same file", store._pack([1, 0.2]))
                    for i in range(10, 1110)
                ),
            )
            for fast in {False, store._HAS_NUMPY}:
                with patch.object(store, "_HAS_NUMPY", fast):
                    stats = {}
                    selected = db.similar(
                        "demo", [1, 0], 3, max_per_file=1, stats=stats
                    )
                    self.assertEqual(stats["excluded"], 1102)
                    self.assertEqual(
                        [row["id"] for row in selected],
                        ["a.py#L1-L1", "b.py#L1-L1", "c.py#L1-L1"],
                    )

    def test_ask_evidence_uses_only_selected_files(self):
        self.api.return_value.__enter__.return_value.chat.completions.create.return_value = []
        self.run_cli("ask", "find", "--diverse", "--top-k", "2")
        chat = self.api.return_value.__enter__.return_value.chat.completions.create
        prompt = chat.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("a.py#L1-L1", prompt)
        self.assertIn("b.py#L1-L1", prompt)
        self.assertNotIn("~2", prompt)
        self.assertNotIn("c.py", prompt)
