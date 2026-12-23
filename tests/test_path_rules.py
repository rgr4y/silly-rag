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
from silly_rag.chunk import chunk_repo

MODEL = "text-embedding-qwen3-embedding-0.6b"
# Query [1, 0] ranks these in listed order by raw cosine similarity.
ROWS = [
    ("docs/guide.md#L1-L5", [1, 0]),
    ("tests/FooTest.php#L1-L9", [1, 0.1]),
    ("public/js/filament/app.js#L1-L1", [1, 0.2]),
    ("app/Foo.php#L1-L20", [1, 0.3]),
    ("app/Bar.php#L1-L20", [1, 0.4]),
]


def vector_response(count):
    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1, 0]) for i in range(count)])


class PathRuleStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = store.Store(":memory:")
        self.addCleanup(self.store.close)
        cid = self.store._ensure_collection("demo", MODEL, 2)
        self.store.db.executemany(
            "INSERT INTO embeddings VALUES (?,?,?,?)",
            ((cid, key, f"text of {key}", store._pack(vec)) for key, vec in ROWS),
        )
        self.store.db.commit()

    def backends(self):
        for fast in sorted({False, store._HAS_NUMPY}):
            with self.subTest(numpy=fast), patch.object(store, "_HAS_NUMPY", fast):
                yield

    def ids(self, rules=None, **kwargs):
        return [r["id"] for r in self.store.similar("demo", [1, 0], 10, rules=rules, **kwargs)]

    def test_parse_boost(self):
        self.assertEqual(store.parse_boost("docs/*=-0.05"), ("docs/*", -0.05))
        self.assertEqual(store.parse_boost("a=b=+1"), ("a=b", 1.0))
        for bad in ("docs/*", "=1", "docs/*=", "docs/*=abc", "docs/*=nan", "docs/*=inf"):
            with self.subTest(bad=bad), self.assertRaises(store.IndexValidationError):
                store.parse_boost(bad)

    def test_only_filters_and_reports_count(self):
        for _ in self.backends():
            stats = {}
            rows = self.store.similar("demo", [1, 0], 10, stats=stats,
                                      rules=store.PathRules(only=["app/*"]))
            self.assertEqual([r["id"] for r in rows], ["app/Foo.php#L1-L20", "app/Bar.php#L1-L20"])
            self.assertEqual(stats["filtered"], 3)
            self.assertEqual(stats["rules"], {"only": ["app/*"], "boosts": []})

    def test_boost_reorders_and_keeps_raw_similarity(self):
        rules = store.PathRules(boosts=[("docs/*", -1.0), ("tests/*", -1.0), ("*", 0.0)])
        for _ in self.backends():
            rows = self.store.similar("demo", [1, 0], 10, rules=rules)
            self.assertEqual([r["id"] for r in rows][-2:], ["docs/guide.md#L1-L5", "tests/FooTest.php#L1-L9"])
            docs = next(r for r in rows if r["id"].startswith("docs/"))
            self.assertAlmostEqual(docs["similarity"], 1.0, places=6)
            self.assertAlmostEqual(docs["score"], 0.0, places=6)

    def test_first_matching_boost_wins(self):
        rules = store.PathRules(boosts=[("app/Bar.php", 0.0), ("app/*", 1.0)])
        for _ in self.backends():
            self.assertEqual(self.ids(rules)[0], "app/Foo.php#L1-L20")

    def test_no_rules_matches_plain_ranking(self):
        for _ in self.backends():
            self.assertEqual(self.ids(store.PathRules()), self.ids())
            self.assertEqual(self.ids()[0], "docs/guide.md#L1-L5")

    def test_rules_compose_with_per_file_cap(self):
        rules = store.PathRules(only=["app/*", "docs/*"], boosts=[("docs/*", -1.0)])
        for _ in self.backends():
            self.assertEqual(
                self.ids(rules, max_per_file=1),
                ["app/Foo.php#L1-L20", "app/Bar.php#L1-L20", "docs/guide.md#L1-L5"],
            )

    def test_without_content_skips_content_reads(self):
        statements = []
        self.store.db.set_trace_callback(statements.append)
        rows = self.store.similar("demo", [1, 0], 10, content=False)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all("content" not in r for r in rows))
        self.assertFalse(any("SELECT id, content" in s for s in statements))


class PathRuleCliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = {
            "REPO": str(self.root),
            "SRAG_DB": str(self.root / "index.db"),
            "EMBED_MODEL": MODEL,
            "COLLECTION": "demo",
            "TOP_K": "2",
        }
        with closing(store.Store(self.settings["SRAG_DB"])) as db, db.db:
            cid = db._ensure_collection("demo", MODEL, 2)
            db.db.executemany(
                "INSERT INTO embeddings VALUES (?,?,?,?)",
                ((cid, key, "private content", store._pack(vec)) for key, vec in ROWS),
            )
        api = patch.object(cli, "_api_client")
        self.api = api.start()
        self.addCleanup(api.stop)
        self.create = self.api.return_value.__enter__.return_value.embeddings.create
        self.create.side_effect = lambda input, model: vector_response(len(input))

    def run_cli(self, *args):
        out = io.StringIO()
        with (
            patch.object(cli, "load_settings", return_value=self.settings),
            patch.object(sys, "argv", ["srag", *args]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            cli.main()
        return out.getvalue()

    def explain(self, *args):
        return json.loads(self.run_cli("explain", "topic", "--json", *args))

    def test_explain_only_and_boost(self):
        report = self.explain("--only", "app/*", "--only", "docs/*", "--boost", "docs/*=-0.5")
        self.assertEqual([r["id"] for r in report["results"]], ["app/Foo.php#L1-L20", "app/Bar.php#L1-L20"])
        self.assertEqual(report["filtered"], 2)
        self.assertEqual(report["rules"], {"only": ["app/*", "docs/*"], "boosts": ["docs/*=-0.5"]})
        human = self.run_cli("explain", "topic", "--only", "app/*")
        self.assertIn("Paths: only app/* · 3 chunks filtered", human)
        human = self.run_cli("explain", "topic", "--boost", "docs/*=-0.05")
        self.assertIn("Paths: boosts docs/*=-0.05 · 0 chunks filtered", human)
        self.assertNotIn("private content", human)

    def test_config_boost_applies_and_cli_takes_precedence(self):
        self.settings["PATH_BOOST"] = "docs/*=-1 tests/*=-1"
        self.assertEqual(self.explain()["results"][0]["id"], "public/js/filament/app.js#L1-L1")
        self.assertEqual(self.explain("--boost", "docs/*=0")["results"][0]["id"], "docs/guide.md#L1-L5")
        self.assertIsNone(json.loads(self.run_cli("explain", "topic", "--json", "--boost", "x=0")
                                     )["results"][0].get("content"))

    def test_search_rows_carry_content_and_similarity(self):
        rows = [json.loads(line) for line in self.run_cli("search", "topic", "--only", "app/*").splitlines()]
        self.assertEqual({r["content"] for r in rows}, {"private content"})
        self.assertTrue(all("similarity" in r for r in rows))

    def test_invalid_boost_fails_before_api(self):
        with self.assertRaises(SystemExit):
            self.run_cli("explain", "topic", "--boost", "docs")
        self.settings["PATH_BOOST"] = "docs/*=lots"
        with self.assertRaises(SystemExit):
            self.run_cli("explain", "topic")
        self.api.assert_not_called()

    def mcp(self, *requests, setup=()):
        out = io.StringIO()
        stdin = "".join(json.dumps(r) + "\n" for r in requests)
        with (
            patch.object(cli, "load_settings", return_value=self.settings),
            patch.object(sys, "argv", ["srag", *setup, "mcp"]),
            patch.object(sys, "stdin", io.StringIO(stdin)),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            cli.main()
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_mcp_calls_scope_per_request(self):
        def call(i, **arguments):
            return {"id": i, "method": "tools/call",
                    "params": {"name": "search", "arguments": {"query": "topic", **arguments}}}

        def ids(reply):
            return [json.loads(row)["id"] for row in reply["result"]["content"][0]["text"].splitlines()]

        self.settings["PATH_BOOST"] = "docs/*=-1"
        listing, plain, scoped, boosted, bad, wrong = self.mcp(
            {"id": 0, "method": "tools/list"},
            call(1),
            call(2, only=["app/*"]),
            call(3, boost=["docs/*=0"]),
            call(4, boost=["docs"]),
            call(5, only="app/*"),
        )
        schema = listing["result"]["tools"][0]["inputSchema"]["properties"]
        self.assertEqual(set(schema), {"query", "only", "boost"})
        self.assertEqual(ids(plain)[0], "tests/FooTest.php#L1-L9")
        self.assertEqual(ids(scoped), ["app/Foo.php#L1-L20", "app/Bar.php#L1-L20"])
        self.assertEqual(ids(boosted)[0], "docs/guide.md#L1-L5")
        for reply in (bad, wrong):
            self.assertEqual(reply["error"]["code"], -32602)
        self.assertEqual(self.create.call_count, 3)

    def write_questions(self, data):
        path = self.root / "questions.json"
        path.write_text(json.dumps(data))
        return str(path)

    def test_eval_reports_file_ranks(self):
        questions = self.write_questions({
            "where is foo": "app/Foo.php",
            "bar or missing": ["missing.php", "app/Bar.php"],
            "not indexed": "nowhere.php",
        })
        report = json.loads(self.run_cli("eval", questions, "--json"))
        ranks = [r["file_rank"] for r in report["results"]]
        self.assertEqual(ranks, [4, 5, None])
        self.assertEqual([r["selected"] for r in report["results"]], [False, False, False])
        self.assertEqual(report["hit5"], 2)
        self.assertAlmostEqual(report["mrr"], round((1 / 4 + 1 / 5) / 3, 4))
        self.create.assert_called_once()
        self.assertTrue(all(q.startswith("Instruct: ") for q in self.create.call_args.kwargs["input"]))

        report = json.loads(self.run_cli("eval", questions, "--json", "--only", "app/*"))
        self.assertEqual([r["file_rank"] for r in report["results"]], [1, 2, None])
        self.assertEqual([r["selected"] for r in report["results"]], [True, True, False])
        self.assertEqual((report["hit1"], report["selected"]), (1, 2))

        human = self.run_cli("eval", questions, "--diverse")
        self.assertIn("3 questions", human)
        self.assertIn("expected nowhere.php", human)
        self.assertNotIn("private content", human)

    def test_eval_list_format_and_invalid_files(self):
        questions = self.write_questions([{"query": "foo", "expect": ["app/Foo.php"]}])
        self.assertEqual(json.loads(self.run_cli("eval", questions, "--json"))["questions"], 1)
        self.api.reset_mock()
        for bad in ([], [{"query": "x"}], [{"query": "", "expect": "a"}], {"q": []}, "text"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.run_cli("eval", self.write_questions(bad))
        with self.assertRaisesRegex(SystemExit, "Cannot read"):
            self.run_cli("eval", str(self.root / "absent.json"))
        self.api.assert_not_called()


class ExcludeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "code"
        for rel in ("app/a.txt", "public/build/x.txt", "nested/bootstrap/cache/z.txt",
                    "public/js/filament/y.txt", "public/js/own.txt"):
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"content of {rel}")

    def files(self, exclude=()):
        with redirect_stderr(io.StringIO()):
            chunks = chunk_repo(self.repo, {".txt"}, 200, 0, False, exclude=exclude)
        return sorted({store.source_file(key) for key, _ in chunks})

    def test_multi_segment_skip_dirs_and_exclude_globs(self):
        self.assertEqual(self.files(), ["app/a.txt", "public/js/filament/y.txt", "public/js/own.txt"])
        self.assertEqual(self.files(["public/js/filament/*"]), ["app/a.txt", "public/js/own.txt"])
        self.assertEqual(self.files(["*.txt"]), [])

    def test_reindex_with_exclude_prunes_without_embedding(self):
        args = SimpleNamespace(
            collection="demo", db=self.root / "index.db", repo=str(self.repo), exts=".txt",
            chunk_chars=200, prose_overlap=0, use_ast=False, verbose=0, batch_size=10,
            mcp_mode=True, embed_model="model", embed_space="", exclude=[],
        )
        with patch.object(cli, "_api_client") as api, redirect_stderr(io.StringIO()):
            create = api.return_value.__enter__.return_value.embeddings.create
            create.side_effect = lambda input, model: vector_response(len(input))
            cli.cmd_index(args)
            api.reset_mock()
            args.exclude = ["public/js/filament/*"]
            cli.cmd_index(args)
            api.assert_not_called()
        with closing(store.Store(args.db)) as db:
            self.assertEqual(
                sorted(store.source_file(k) for k in db.embedded_ids("demo")),
                ["app/a.txt", "public/js/own.txt"],
            )


if __name__ == "__main__":
    unittest.main()
