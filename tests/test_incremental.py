import io
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from silly_rag import cli
from silly_rag.chunk import ScanError, chunk_repo
from silly_rag.store import IndexValidationError, Store, _pack


def response(*vectors):
    return SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vectors)]
    )


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.repo = root / "code"
        self.repo.mkdir()
        self.file = self.repo / "a.txt"
        self.file.write_text("old")
        self.args = SimpleNamespace(
            collection="demo",
            db=root / "index.db",
            repo=str(self.repo),
            exts=".txt .pdf",
            chunk_chars=32,
            prose_overlap=0,
            use_ast=False,
            verbose=0,
            batch_size=1,
            mcp_mode=True,
            embed_model="model",
            embed_space="",
            top_k=3,
        )
        api = patch.object(cli, "_api_client")
        self.api = api.start()
        self.addCleanup(api.stop)
        self.create = self.api.return_value.__enter__.return_value.embeddings.create
        self.create.side_effect = lambda input, model: response(
            *([1.0, float(sum(map(ord, text)))] for text in input)
        )
        self.index()
        self.api.reset_mock()
        self.original = self.rows()

    def index(self):
        with redirect_stderr(io.StringIO()):
            cli.cmd_index(self.args)

    def rows(self):
        with closing(sqlite3.connect(self.args.db)) as db:
            return db.execute(
                "SELECT id,content,embedding FROM embeddings ORDER BY id"
            ).fetchall()

    def test_changed_text_same_id_noop_and_rename(self):
        self.index()
        self.api.assert_not_called()
        self.file.write_text("new")
        self.index()
        new = self.rows()
        self.assertEqual(new[0][0], self.original[0][0])
        self.assertNotEqual(new[0][2], self.original[0][2])
        self.assertTrue(new[0][1].endswith("new"))
        self.file.rename(self.repo / "b.txt")
        self.index()
        self.assertEqual([r[0] for r in self.rows()], ["b.txt#L1-L1"])
        self.assertEqual(self.create.call_count, 2)

    def test_delete_only_needs_no_client_and_preserves_other_collection(self):
        self.args.collection = "second"
        self.index()
        self.api.reset_mock()
        self.file.unlink()
        self.index()
        self.api.assert_not_called()
        with closing(Store(self.args.db)) as db:
            self.assertEqual(db.count("second"), 0)
            self.assertEqual(db.count("demo"), 1)
        self.assertEqual(self.rows(), self.original)

    def test_growing_and_shrinking_collision_groups(self):
        for length in (75, 145, 38, 7):
            self.file.write_text("a" * length)
            self.index()
            with redirect_stderr(io.StringIO()):
                chunks = chunk_repo(self.repo, {".txt"}, 32, 0, False)
            self.assertEqual([(r[0], r[1]) for r in self.rows()], sorted(chunks))
        self.api.reset_mock()
        self.index()
        self.api.assert_not_called()

    def test_failed_second_batch_does_not_publish_replacements_or_deletions(self):
        self.file.unlink()
        (self.repo / "b.txt").write_text("x" * 55)
        for bad in (
            RuntimeError("offline"),
            response(),
            response([1]),
            response([1, float("nan")]),
        ):
            self.create.side_effect = [response([1, 2]), bad]
            with self.assertRaises((RuntimeError, IndexValidationError)):
                self.index()
            self.assertEqual(self.rows(), self.original)

    def test_first_index_rollback_and_ordered_response_validation(self):
        self.args.collection = "initial"
        self.file.write_text("x" * 60)
        self.args.batch_size = 2
        bad = response([1, 0], [0, 1])
        bad.data[1].index = 0
        self.create.side_effect = [bad]
        with self.assertRaises(IndexValidationError):
            self.index()
        with closing(Store(self.args.db)) as db:
            self.assertEqual(len(db.list_collections()), 1)
        good = response([1, 0], [0, 1])
        good.data.reverse()
        self.create.side_effect = [good]
        self.index()
        with closing(Store(self.args.db)) as db:
            self.assertTrue(db.similar("initial", [1, 0], 1)[0]["id"].endswith("~2"))

    def test_reader_sees_previous_snapshot_and_concurrent_edit_wins(self):
        self.file.write_text("changed")

        def concurrent(input, model):
            self.assertEqual(self.rows(), self.original)
            with closing(sqlite3.connect(self.args.db)) as db, db:
                db.execute("UPDATE embeddings SET content='newer'")
            return response([1, 2])

        self.create.side_effect = concurrent
        with self.assertRaisesRegex(IndexValidationError, "changed during"):
            self.index()
        self.assertEqual(self.rows()[0][1], "newer")

    def test_final_sql_failure_rolls_back_pruning(self):
        self.file.rename(self.repo / "b.txt")
        with closing(sqlite3.connect(self.args.db)) as db:
            db.execute(
                "CREATE TRIGGER reject BEFORE INSERT ON embeddings "
                "BEGIN SELECT RAISE(ABORT, 'reject'); END"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.index()
        self.assertEqual(self.rows(), self.original)

    def test_read_and_listing_errors_keep_index(self):
        with (
            patch.object(Path, "read_text", side_effect=PermissionError),
            self.assertRaises(ScanError),
        ):
            self.index()
        (self.repo / ".git").mkdir()
        with (
            patch(
                "silly_rag.chunk.subprocess.run",
                side_effect=subprocess.TimeoutExpired("git", 1),
            ),
            self.assertRaises(ScanError),
        ):
            self.index()
        self.assertEqual(self.original, self.rows())
        self.api.assert_not_called()

    def test_git_removal_before_staging(self):
        def git(*args):
            subprocess.run(
                ["git", "-C", str(self.repo), *args], check=True, capture_output=True
            )

        git("init", "-q")
        git("add", "a.txt")
        self.file.unlink()
        self.index()
        self.assertEqual(self.rows(), [])
        self.api.assert_not_called()

    def test_wrong_root_model_or_revision_rejected_before_api(self):
        other = self.repo / "other"
        other.mkdir()
        with (
            patch.object(self.args, "repo", str(other)),
            self.assertRaises(IndexValidationError),
        ):
            self.index()
        for field in ("embed_model", "embed_space"):
            with patch.object(self.args, field, "other"):
                with self.assertRaisesRegex(IndexValidationError, "mismatch"):
                    self.index()
                with self.assertRaisesRegex(IndexValidationError, "mismatch"):
                    cli._search(self.args, "find")
        self.api.assert_not_called()
        self.assertEqual(self.original, self.rows())

    def test_mismatched_query_dimensions_and_corrupt_blob_repair(self):
        self.create.side_effect = [response([1, 2, 3]), response([3, 4])]
        with self.assertRaisesRegex(IndexValidationError, "dimensions"):
            cli._search(self.args, "find")
        with closing(sqlite3.connect(self.args.db)) as db, db:
            db.execute("UPDATE embeddings SET embedding=?", (_pack([0]),))
        self.index()
        self.assertEqual(self.rows()[0][2], _pack([3, 4]))

    def test_legacy_collection_without_space_metadata_keeps_vectors(self):
        path = self.repo.parent / "legacy.db"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE collections(id INTEGER PRIMARY KEY, name TEXT UNIQUE, "
                "model TEXT, dims INTEGER)"
            )
            db.execute("INSERT INTO collections VALUES (1, 'demo', 'model', 2)")
            db.execute(
                "CREATE TABLE embeddings(collection_id INTEGER, id TEXT, content TEXT, "
                "embedding BLOB, PRIMARY KEY(collection_id,id))"
            )
            db.execute(
                "INSERT INTO embeddings VALUES(1,'a','legacy',?)", (_pack([1, 0]),)
            )
        with closing(Store(path)) as db:
            self.assertEqual(
                db.similar("demo", [1, 0], model="model")[0]["content"], "legacy"
            )
            with self.assertRaises(IndexValidationError):
                db.similar("demo", [1, 0], model="different")

    def test_cancellation_between_batches_preserves_previous_index(self):
        self.file.write_text("b" * 64)
        self.create.side_effect = [response([1, 0]), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.index()
        self.assertEqual(self.original, self.rows())

    def test_failed_pdf_scan_never_prunes(self):
        self.file.unlink()
        (self.repo / "report.pdf").touch()
        with (
            patch("silly_rag.chunk._extract_pdf", return_value=None),
            self.assertRaises(ScanError),
        ):
            self.index()
        self.assertEqual(self.original, self.rows())
        self.api.assert_not_called()

    def test_empty_scope_and_nonprogressing_chunk_settings_are_rejected(self):
        for field, value in (("exts", ""), ("batch_size", 0), ("prose_overlap", 32)):
            with (
                patch.object(self.args, field, value),
                self.assertRaises(cli.UserError),
            ):
                self.index()
        self.assertEqual(self.original, self.rows())
        self.api.assert_not_called()

    def test_custom_embedding_space_persists_without_endpoint_identity(self):
        self.args.collection = "revision"
        self.args.embed_space = "snapshot-2"
        self.index()
        self.args.embed_base_url = "http://another-host.invalid/v1"
        self.assertEqual(cli._search(self.args, "find")[0]["id"], "a.txt#L1-L1")
        self.args.embed_space = ""
        with self.assertRaises(IndexValidationError):
            cli._search(self.args, "find")
