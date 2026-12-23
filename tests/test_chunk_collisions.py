import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from silly_rag import cli
from silly_rag.chunk import chunk_repo
from silly_rag.store import Store, _pack


class ChunkCollisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(
            repo=str(self.root),
            collection="example",
            db=self.root / "index.sqlite",
            exts=".txt .vue",
            chunk_chars=32,
            prose_overlap=0,
            use_ast=False,
            verbose=0,
            batch_size=2,
            mcp_mode=True,
            embed_model="test",
        )

    def chunks(self):
        return chunk_repo(self.root, {".txt", ".vue"}, 32, 0, False)

    def test_repeated_line_ranges_are_unique_and_deterministic(self):
        (self.root / "x.txt").write_text("a" * 100)
        (self.root / "x.vue").write_text("<style>" + "b" * 100 + "</style>")
        chunks = self.chunks()
        self.assertGreater(len(chunks), 4)
        self.assertEqual(len(dict(chunks)), len(chunks))
        self.assertEqual(self.chunks(), chunks)

    def test_legacy_last_chunk_is_preserved_and_missing_chunks_are_added_once(self):
        (self.root / "a.txt").write_text("a" * 32 + "b" * 32 + "c" * 9)
        chunks = self.chunks()
        self.assertEqual(chunks[-1][0], "a.txt#L1-L1")
        store = Store(self.args.db)
        self.addCleanup(store.close)
        cid = store._ensure_collection("example", "test", 2)
        store.db.execute(
            "INSERT INTO embeddings VALUES (?,?,?,?)", (cid, *chunks[-1], _pack([1, 0]))
        )
        store.db.commit()

        with patch.object(cli, "_api_client") as client:
            create = client.return_value.__enter__.return_value.embeddings.create
            create.side_effect = lambda input, model: SimpleNamespace(
                data=[SimpleNamespace(embedding=[0, 1]) for _ in input]
            )
            cli.cmd_index(self.args)
            cli.cmd_index(self.args)
            self.assertEqual(create.call_count, 1)
            self.assertEqual(
                dict(store.db.execute("SELECT id,content FROM embeddings")),
                dict(chunks),
            )
            self.assertEqual(store.count("example"), 3)
