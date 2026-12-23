import unittest
from unittest.mock import patch

from silly_rag import store


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.store = store.Store(":memory:")
        self.addCleanup(self.store.close)
        for name in ("sample", "other"):
            cid = self.store._ensure_collection(name, "model", 2)
            for key, vector in (
                ("a", [0, 0]),
                ("b", [3, 4]),
                ("c", [-3, 0]),
                ("d", [0.1, 0]),
            ):
                self.store.db.execute(
                    "INSERT INTO embeddings VALUES (?, ?, ?, ?)",
                    (cid, key, name + key, store._pack(vector)),
                )
        self.store.db.commit()

    def test_cosine_order_and_content_are_scoped_to_collection(self):
        for fast in {False, store._HAS_NUMPY}:
            with self.subTest(fast=fast), patch.object(store, "_HAS_NUMPY", fast):
                result = self.store.similar("sample", [2, 0], 10)
                self.assertEqual(
                    [r["content"] for r in result],
                    ["sampled", "sampleb", "samplea", "samplec"],
                )
                for item, expected in zip(result, [1, 0.6, 0, -1], strict=True):
                    self.assertAlmostEqual(item["score"], expected, places=6)
                self.assertEqual(self.store.similar("missing", [2, 0]), [])
                self.assertEqual(self.store.similar("sample", [0, 0]), [])
                self.assertEqual(self.store.similar("sample", [2, 0], 0), [])

    @unittest.skipUnless(store._HAS_NUMPY, "requires numpy")
    def test_skips_python_unpacking_and_does_not_read_losing_content(self):
        statements = []
        self.store.db.set_trace_callback(statements.append)
        with patch.object(
            store, "_unpack", side_effect=AssertionError("expanded floats")
        ):
            self.assertEqual(self.store.similar("sample", [1, 0], 1)[0]["id"], "d")
        self.assertFalse(
            any("content" in s and "embedding FROM" in s for s in statements)
        )

    def test_rank_across_multiple_blocks_and_content_batches(self):
        cid = self.store._collection_id("sample")
        self.store.db.executemany(
            "INSERT INTO embeddings VALUES (?, ?, ?, ?)",
            ((cid, f"x{i:04d}", str(i), store._pack([i, 1000])) for i in range(1100)),
        )
        result = self.store.similar("sample", [1, 0], 1000)
        self.assertEqual(len(result), 1000)
        self.assertEqual(result[0]["id"], "d")
        self.assertEqual(result[1]["content"], "1099")
        self.assertEqual(len({r["id"] for r in result}), 1000)
        self.assertTrue(
            all(a["score"] >= b["score"] for a, b in zip(result, result[1:]))
        )

    def test_invalid_length_cannot_shift_next_vector(self):
        self.store.db.execute(
            "UPDATE embeddings SET embedding=? WHERE id='b'", (store._pack([1]),)
        )
        self.store.db.execute(
            "UPDATE embeddings SET embedding=? WHERE id='c'", (store._pack([1, 2, 3]),)
        )
        with self.assertRaises(ValueError):
            self.store.similar("sample", [1, 0])
        self.assertTrue(self.store.db.in_transaction)
