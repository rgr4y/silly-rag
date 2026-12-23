import io
import threading
import time
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace

from silly_rag import store


class FakeEmbeddings:
    """Answers later batches first, and can fail one batch, to exercise ordering and cleanup."""

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.lock = threading.Lock()
        self.active = self.peak = self.calls = 0

    def create(self, input, model):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            first = int(input[0].split()[1])
            time.sleep(0.02 if first % 3 == 0 else 0.001)
            if first == self.fail_on:
                raise RuntimeError("upstream timed out")
            return SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=[1.0, float(int(text.split()[1]))])
                for i, text in enumerate(input)])
        finally:
            with self.lock:
                self.active -= 1


def entries(n):
    return [(f"f{i}.txt#L1-L1", f"text {i}") for i in range(n)]


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.store = store.Store(":memory:")
        self.addCleanup(self.store.close)

    def index(self, client, rows, **kwargs):
        with redirect_stderr(io.StringIO()):
            return self.store.embed_and_store("demo", rows, SimpleNamespace(embeddings=client),
                                              "model", 3, **kwargs)

    def rows(self):
        return self.store.db.execute("SELECT id, content, embedding FROM embeddings ORDER BY id").fetchall()

    def test_concurrent_results_match_sequential(self):
        self.index(FakeEmbeddings(), entries(40))
        sequential = self.rows()
        self.store.delete_collection("demo")
        client = FakeEmbeddings()
        self.assertEqual(self.index(client, entries(40), concurrency=4), 40)
        self.assertEqual(self.rows(), sequential)
        self.assertEqual(client.calls, 14)
        self.assertGreater(client.peak, 1)
        self.assertLessEqual(client.peak, 4)

    def test_failed_batch_publishes_nothing_and_keeps_previous_index(self):
        self.index(FakeEmbeddings(), entries(6))
        before = self.rows()
        for concurrency in (1, 4):
            with self.subTest(concurrency=concurrency), self.assertRaisesRegex(RuntimeError, "timed out"):
                self.index(FakeEmbeddings(fail_on=9), entries(30), concurrency=concurrency)
            self.assertEqual(self.rows(), before)
            self.assertIsNone(self.store.db.execute(
                "SELECT name FROM sqlite_temp_master WHERE name='staged'").fetchone())

    def test_rejects_invalid_concurrency(self):
        with self.assertRaises(store.IndexValidationError):
            self.index(FakeEmbeddings(), entries(3), concurrency=0)


if __name__ == "__main__":
    unittest.main()
