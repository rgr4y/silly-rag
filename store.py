"""Embedding store: sqlite + OpenAI API + cosine similarity."""

from __future__ import annotations

import math
import sqlite3
import struct
import sys
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path
from time import perf_counter

from openai import OpenAI

from silly_rag.config import db_path as default_db_path

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    repo_path TEXT,
    model TEXT,
    dims INTEGER,
    space TEXT NOT NULL DEFAULT 'raw-v1'
);
CREATE TABLE IF NOT EXISTS embeddings (
    collection_id INTEGER REFERENCES collections(id),
    id TEXT,
    content TEXT,
    embedding BLOB,
    PRIMARY KEY (collection_id, id)
);
"""


class IndexValidationError(ValueError):
    """Safe diagnostic for a rejected index or embedding response."""


def document_space(space: str) -> str:
    # Queries may change independently. Only document transformations affect stored vectors.
    return f"raw-v1:{space}" if space else "raw-v1"


def source_file(key: str) -> str:
    return key.rsplit("#L", 1)[0]


def parse_boost(rule: str) -> tuple[str, float]:
    """Parse GLOB=DELTA. The delta is added to cosine similarity, which spans -1 to 1."""
    glob, sep, value = rule.rpartition("=")
    try:
        delta = float(value)
    except ValueError:
        delta = math.nan
    if not sep or not glob or not math.isfinite(delta):
        raise IndexValidationError(f"Invalid path boost {rule!r}. Use GLOB=DELTA, such as 'docs/*=-0.05'.")
    return glob, delta


def cap_per_file(candidates, top_k, max_per_file):
    """Take ranked (key, ...) tuples in order, keeping at most max_per_file per file (0 = no cap)."""
    selected = []
    counts = Counter()
    excluded = 0
    for item in candidates:
        source = source_file(item[0])
        if max_per_file and counts[source] >= max_per_file:
            excluded += 1
            continue
        selected.append(item)
        counts[source] += 1
        if len(selected) == top_k:
            break
    return selected, excluded, counts


class PathRules:
    """Query-time path filter and score adjustments, matched against each chunk's file path.

    Globs use fnmatch, where * also matches /. The first matching boost applies.
    """

    def __init__(self, only=(), boosts=()):
        self.only = tuple(only)
        self.boosts = tuple(boosts)
        self._cache: dict[str, float | None] = {}

    def __bool__(self):
        return bool(self.only or self.boosts)

    def describe(self) -> dict:
        return {"only": list(self.only), "boosts": [f"{g}={d:+g}" for g, d in self.boosts]}

    def delta(self, key: str) -> float | None:
        """Return the score adjustment for a chunk, or None when the filter excludes it."""
        path = source_file(key)
        if path not in self._cache:
            if self.only and not any(fnmatchcase(path, glob) for glob in self.only):
                self._cache[path] = None
            else:
                self._cache[path] = next(
                    (d for glob, d in self.boosts if fnmatchcase(path, glob)), 0.0)
        return self._cache[path]


def checked_vectors(response, count, dims=None):
    if len(response.data) != count:
        raise IndexValidationError("Incomplete embedding batch. Previous index preserved.")
    items = response.data
    # Some compatible servers omit indices and return vectors in input order.
    if any(getattr(item, "index", None) is not None for item in items):
        by_index = {getattr(item, "index", None): item for item in items}
        if by_index.keys() != set(range(count)):
            raise IndexValidationError("Invalid embedding batch indices. Previous index preserved.")
        items = (by_index[i] for i in range(count))
    for item in items:
        vector = item.embedding
        if not vector or not all(map(math.isfinite, vector)):
            raise IndexValidationError("Invalid embedding response. Check the embedding service.")
        dims = dims or len(vector)
        if len(vector) != dims:
            raise IndexValidationError(f"Embedding dimensions mismatch: expected {dims}, got {len(vector)}.")
        yield vector


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


class Store:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.db_path))
        self.db.executescript(SCHEMA)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(collections)")}
        if "repo_path" not in columns:
            self.db.execute("ALTER TABLE collections ADD COLUMN repo_path TEXT")
        if "space" not in columns:
            self.db.execute("ALTER TABLE collections ADD COLUMN space TEXT NOT NULL DEFAULT 'raw-v1'")

    def check_space(self, name, model, space="", repo_path=None) -> int | None:
        row = self.db.execute(
            "SELECT model,dims,space,repo_path FROM collections WHERE name=?", (name,)
        ).fetchone()
        if row is None:
            return None
        stored, dims, fingerprint, root = row
        if stored != model or fingerprint != document_space(space) or not dims or dims < 1:
            raise IndexValidationError(
                f"Embedding mismatch for {name}: indexed {stored} ({dims} dimensions, {fingerprint}), "
                f"requested {model} ({document_space(space)}). Use matching settings or a new collection."
            )
        if repo_path and root and Path(root).resolve() != Path(repo_path).resolve():
            raise IndexValidationError(f"Collection {name} belongs to another repository. Use a new collection.")
        return dims

    def data_version(self) -> int:
        return self.db.execute("PRAGMA main.data_version").fetchone()[0]

    def _collection_id(self, name: str) -> int | None:
        row = self.db.execute("SELECT id FROM collections WHERE name=?", (name,)).fetchone()
        return row[0] if row else None

    def _ensure_collection(self, name, model, dims, repo_path=None, space=""):
        expected = self.check_space(name, model, space, repo_path)
        if expected is not None:
            if expected != dims:
                raise IndexValidationError(f"Embedding dimensions mismatch: expected {expected}, got {dims}.")
            if repo_path:
                self.db.execute("UPDATE collections SET repo_path=? WHERE name=?", (repo_path, name))
            return self._collection_id(name)
        return self.db.execute(
            "INSERT INTO collections (name,repo_path,model,dims,space) VALUES (?,?,?,?,?)",
            (name, repo_path, model, dims, document_space(space))).lastrowid

    def set_repo_path(self, collection: str, repo_path: str) -> None:
        cid = self._collection_id(collection)
        if cid is not None:
            self.db.execute("UPDATE collections SET repo_path=? WHERE id=?", (repo_path, cid))
            self.db.commit()

    def collection_for_repo(self, repo_path: str) -> str | None:
        row = self.db.execute(
            "SELECT name FROM collections WHERE repo_path=?", (repo_path,)
        ).fetchone()
        return row[0] if row else None

    def count(self, collection: str) -> int:
        cid = self._collection_id(collection)
        if cid is None:
            return 0
        return self.db.execute(
            "SELECT COUNT(*) FROM embeddings WHERE collection_id=?", (cid,)
        ).fetchone()[0]

    def embedded_ids(self, collection: str) -> set[str]:
        cid = self._collection_id(collection)
        if cid is None:
            return set()
        return {r[0] for r in self.db.execute(
            "SELECT id FROM embeddings WHERE collection_id=?", (cid,))}

    def changes(self, collection: str, chunks: list[tuple[str, str]],
                dims: int | None) -> tuple[list[tuple[str, str]], list[str]]:
        """Compare the scan with stored text, including reused line ranges."""
        incoming = dict(chunks)
        if len(incoming) != len(chunks):
            raise IndexValidationError("Duplicate chunk IDs. Previous index preserved.")
        obsolete = []
        unchanged = modified = 0
        for key, text, size in self.db.execute(
            "SELECT id,content,length(embedding) FROM embeddings WHERE collection_id=?",
            (self._collection_id(collection),)
        ):
            if key not in incoming:
                obsolete.append(key)
            elif text == incoming[key] and size == 4 * dims:
                del incoming[key]
                unchanged += 1
            else:
                modified += 1
        print(f"[2/3] {unchanged} unchanged, {modified} modified, "
              f"{len(incoming)-modified} added, {len(obsolete)} removed", file=sys.stderr)
        return list(incoming.items()), obsolete

    def embed_and_store(
        self, collection: str, entries: list[tuple[str, str]], client: OpenAI | None,
        model: str, batch_size: int = 50, repo_path: str | None = None, *,
        obsolete=(), space="", version=None, concurrency=1,
    ) -> int:
        """Embed entries into a staging table, then publish them and drop obsolete IDs in one transaction.

        With concurrency > 1, up to that many requests run at once. Results are staged in input order.
        """
        if entries and client is None:
            raise IndexValidationError("Embedding client required for new or modified chunks.")
        if not entries and not obsolete:
            return 0
        if self.db.in_transaction:
            raise IndexValidationError("Finish the current transaction before indexing.")
        if batch_size <= 0:
            raise IndexValidationError("Batch size must be positive.")
        if concurrency < 1:
            raise IndexValidationError("Embedding concurrency must be at least 1.")
        if version is None:
            version = self.data_version()
        dims = self.check_space(collection, model, space, repo_path)
        # Only the connection-local staging table changes during network requests.
        self.db.execute("CREATE TEMP TABLE staged(id TEXT PRIMARY KEY, content TEXT, vector BLOB)")
        batches = [entries[start:start + batch_size] for start in range(0, len(entries), batch_size)]

        def fetch(batch):
            return client.embeddings.create(input=[text for _, text in batch], model=model)

        pool = ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else None
        try:
            # Keep a bounded window of requests in flight so finished vectors never pile up.
            pending = deque()
            submitted = done = embedded = 0
            while done < len(batches):
                while pool and submitted < len(batches) and len(pending) < 2 * concurrency:
                    pending.append(pool.submit(fetch, batches[submitted]))
                    submitted += 1
                batch = batches[done]
                response = pending.popleft().result() if pool else fetch(batch)
                with self.db:
                    vectors = checked_vectors(response, len(batch), dims)
                    for (key, text), vector in zip(batch, vectors, strict=True):
                        dims = len(vector)
                        self.db.execute("INSERT INTO staged VALUES (?,?,?)", (key, text, _pack(vector)))
                done += 1
                embedded += len(batch)
                print(f"  embedded {embedded}/{len(entries)}", file=sys.stderr)

            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if version != self.data_version():
                    raise IndexValidationError("Index changed during scan. Retry indexing.")
                cid = self._ensure_collection(collection, model, dims, repo_path, space)
                self.db.executemany("DELETE FROM embeddings WHERE collection_id=? AND id=?",
                                    ((cid, key) for key in obsolete))
                self.db.execute(
                    "INSERT OR REPLACE INTO embeddings(collection_id,id,content,embedding) "
                    "SELECT ?,id,content,vector FROM staged", (cid,))
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
            self.db.execute("DROP TABLE temp.staged")
        return len(entries)

    def similar(
        self,
        collection: str,
        query_vec: list[float] | list[list[float]],
        top_k: int = 8, *, model=None, space="", max_per_file=0, stats=None,
        rules: PathRules | None = None, content=True,
    ) -> list[dict]:
        """Rank chunks by cosine similarity plus any path boost.

        query_vec may hold several query vectors; a chunk's similarity is then its best match.
        Each result has score (ranking value) and similarity (raw cosine).
        With content=False, rows carry no source text.
        """
        if max_per_file < 0:
            raise IndexValidationError("Maximum per file must be nonnegative.")
        if top_k <= 0:
            return []
        queries = [list(q) for q in query_vec] if len(query_vec) and hasattr(query_vec[0], "__len__") \
            else [list(query_vec)]
        if len({len(q) for q in queries}) > 1:
            raise IndexValidationError("Query vectors must share one dimension.")

        # Keep the ranking and content reads on the same SQLite snapshot.
        # A caller may already own a transaction with uncommitted writes.
        self.db.execute("SAVEPOINT similarity_search")
        try:
            start_time = perf_counter()
            if model is not None:
                dims = self.check_space(collection, model, space)
                if dims is not None and dims != len(queries[0]):
                    raise IndexValidationError(
                        f"Embedding dimensions mismatch: expected {dims}, got {len(queries[0])}."
                    )
            cid = self._collection_id(collection)
            if cid is None:
                if stats is not None:
                    raise IndexValidationError("Collection disappeared during search. Retry.")
                return []
            rows = self.db.execute(
                "SELECT id, embedding FROM embeddings WHERE collection_id=?", (cid,)
            )
            rank = self._similar_numpy if _HAS_NUMPY else self._similar_pure
            rules = rules or None
            candidates, filtered = rank(rows, queries, None if max_per_file else top_k, rules)
            ranked, excluded, counts = cap_per_file(candidates, top_k, max_per_file)
            if stats is not None:
                rank_ms = round((perf_counter() - start_time) * 1000, 3)
                stats.update(chunks=self.count(collection), backend="numpy" if _HAS_NUMPY else "python",
                             rank_ms=rank_ms,
                             examined=len(ranked)+excluded, excluded=excluded, unique_files=len(counts),
                             filtered=filtered, rules=rules.describe() if rules else None)
                fetch_start = perf_counter()
            contents = {}
            for start in range(0, len(ranked) if content else 0, 900):
                keys = [key for key, *_ in ranked[start:start + 900]]
                placeholders = ",".join("?" for _ in keys)
                contents.update(self.db.execute(
                    "SELECT id, content FROM embeddings "
                    f"WHERE collection_id=? AND id IN ({placeholders})",
                    (cid, *keys),
                ))
            if stats is not None:
                stats["fetch_ms"] = round((perf_counter() - fetch_start) * 1000, 3)
            return [
                {"id": key, "score": score, "similarity": raw,
                 **({"content": contents[key]} if content else {})}
                for key, score, raw in ranked
            ]
        finally:
            self.db.execute("RELEASE similarity_search")

    def _similar_numpy(self, rows, queries, top_k, rules=None):
        q = np.asarray(queries, dtype=np.float32)
        q_norm = np.linalg.norm(q, axis=1)
        q, q_norm = q[q_norm > 0], q_norm[q_norm > 0]
        if not len(q):
            return [], 0
        width = q.shape[1]

        # _pack stores native float32 values. Rank in blocks to bound memory
        # while retaining the original score order and tie handling.
        ids = []
        scores = []
        while batch := rows.fetchmany(1024):
            if any(len(blob) != 4 * width for _, blob in batch):
                raise IndexValidationError("Stored vector dimensions do not match the query")
            ids.extend(key for key, _ in batch)
            data = b"".join(blob for _, blob in batch)
            matrix = np.frombuffer(data, dtype=np.float32).reshape(len(batch), width)
            norms = np.linalg.norm(matrix, axis=1)[:, None] * q_norm
            norms[norms == 0] = 1.0
            scores.append(((matrix @ q.T) / norms).max(axis=1))
        if not scores:
            return [], 0
        raw = np.concatenate(scores)
        filtered = 0
        if rules:
            deltas = np.fromiter(
                (math.nan if (d := rules.delta(key)) is None else d for key in ids),
                dtype=np.float64, count=len(ids))
            values = raw + deltas
            keep = np.flatnonzero(~np.isnan(values))
            filtered = len(ids) - len(keep)
            top_idx = keep[np.argsort(values[keep])[::-1][:top_k]]
        else:
            values = raw
            top_idx = np.argsort(values)[::-1][:top_k]
        return ((ids[i], float(values[i]), float(raw[i])) for i in top_idx), filtered

    def _similar_pure(self, rows, queries, top_k, rules=None):
        queries = [(q, n) for q in queries if (n := math.sqrt(sum(x * x for x in q)))]
        if not queries:
            return [], 0
        width = len(queries[0][0])

        scored = []
        filtered = 0
        for eid, blob in rows:
            if len(blob) != width * 4:
                raise IndexValidationError("Stored vector dimensions do not match the query")
            delta = rules.delta(eid) if rules else 0.0
            if delta is None:
                filtered += 1
                continue
            vec = _unpack(blob)
            v_norm = math.sqrt(sum(x * x for x in vec))
            score = max(sum(a * b for a, b in zip(q, vec)) / (q_norm * v_norm)
                        for q, q_norm in queries) if v_norm > 0 else 0.0
            scored.append((score + delta, eid, score))

        scored.sort(reverse=True)
        top = scored if top_k is None else scored[:top_k]
        return ((eid, score, raw) for score, eid, raw in top), filtered

    def list_collections(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT c.name, c.repo_path, c.model, c.dims, COUNT(e.id) "
            "FROM collections c LEFT JOIN embeddings e ON e.collection_id=c.id "
            "GROUP BY c.id ORDER BY c.name"
        ).fetchall()
        return [
            {"name": r[0], "repo_path": r[1], "model": r[2], "dims": r[3], "chunks": r[4]}
            for r in rows
        ]

    def delete_collection(self, collection: str) -> int:
        cid = self._collection_id(collection)
        if cid is None:
            return 0
        n = self.db.execute("DELETE FROM embeddings WHERE collection_id=?", (cid,)).rowcount
        self.db.execute("DELETE FROM collections WHERE id=?", (cid,))
        self.db.commit()
        return n

    def close(self):
        self.db.close()
