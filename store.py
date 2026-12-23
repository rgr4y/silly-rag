"""Embedding store: sqlite + OpenAI API + cosine similarity."""

from __future__ import annotations

import math
import sqlite3
import struct
import sys
from collections import Counter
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
        obsolete=(), space="", version=None,
    ) -> int:
        if entries and client is None:
            raise IndexValidationError("Embedding client required for new or modified chunks.")
        if not entries and not obsolete:
            return 0
        if self.db.in_transaction:
            raise IndexValidationError("Finish the current transaction before indexing.")
        if batch_size <= 0:
            raise IndexValidationError("Batch size must be positive.")
        if version is None:
            version = self.data_version()
        dims = self.check_space(collection, model, space, repo_path)
        # Only the connection-local staging table changes during network requests.
        self.db.execute("CREATE TEMP TABLE staged(id TEXT PRIMARY KEY, content TEXT, vector BLOB)")
        try:
            for start in range(0, len(entries), batch_size):
                batch = entries[start:start + batch_size]
                response = client.embeddings.create(input=[text for _, text in batch], model=model)
                with self.db:
                    vectors = checked_vectors(response, len(batch), dims)
                    for (key, text), vector in zip(batch, vectors, strict=True):
                        dims = len(vector)
                        self.db.execute("INSERT INTO staged VALUES (?,?,?)", (key, text, _pack(vector)))
                print(f"  embedded {start + len(batch)}/{len(entries)}", file=sys.stderr)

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
            self.db.execute("DROP TABLE temp.staged")
        return len(entries)

    def similar(
        self,
        collection: str,
        query_vec: list[float],
        top_k: int = 8, *, model=None, space="", max_per_file=0, stats=None,
    ) -> list[dict]:
        if max_per_file < 0:
            raise IndexValidationError("Maximum per file must be nonnegative.")
        if top_k <= 0:
            return []

        # Keep the ranking and content reads on the same SQLite snapshot.
        # A caller may already own a transaction with uncommitted writes.
        self.db.execute("SAVEPOINT similarity_search")
        try:
            start_time = perf_counter()
            if model is not None:
                dims = self.check_space(collection, model, space)
                if dims is not None and dims != len(query_vec):
                    raise IndexValidationError(
                        f"Embedding dimensions mismatch: expected {dims}, got {len(query_vec)}."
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
            candidates = rank(rows, query_vec, None if max_per_file else top_k)
            ranked = []
            counts = Counter()
            excluded = 0
            for key, score in candidates:
                source = source_file(key)
                if max_per_file and counts[source] >= max_per_file:
                    excluded += 1
                    continue
                ranked.append((key, score))
                counts[source] += 1
                if len(ranked) == top_k:
                    break
            if stats is not None:
                rank_ms = round((perf_counter() - start_time) * 1000, 3)
                stats.update(chunks=self.count(collection), backend="numpy" if _HAS_NUMPY else "python",
                             rank_ms=rank_ms,
                             examined=len(ranked)+excluded, excluded=excluded, unique_files=len(counts))
                fetch_start = perf_counter()
            contents = {}
            for start in range(0, len(ranked), 900):
                keys = [key for key, _ in ranked[start:start + 900]]
                placeholders = ",".join("?" for _ in keys)
                contents.update(self.db.execute(
                    "SELECT id, content FROM embeddings "
                    f"WHERE collection_id=? AND id IN ({placeholders})",
                    (cid, *keys),
                ))
            if stats is not None:
                stats["fetch_ms"] = round((perf_counter() - fetch_start) * 1000, 3)
            return [
                {"id": key, "score": score, "content": contents[key]}
                for key, score in ranked
            ]
        finally:
            self.db.execute("RELEASE similarity_search")

    def _similar_numpy(self, rows, query_vec, top_k):
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []

        # _pack stores native float32 values. Rank in blocks to bound memory
        # while retaining the original score order and tie handling.
        ids = []
        scores = []
        while batch := rows.fetchmany(1024):
            if any(len(blob) != q.nbytes for _, blob in batch):
                raise IndexValidationError("Stored vector dimensions do not match the query")
            ids.extend(key for key, _ in batch)
            data = b"".join(blob for _, blob in batch)
            matrix = np.frombuffer(data, dtype=np.float32).reshape(len(batch), q.size)
            norms = np.linalg.norm(matrix, axis=1) * q_norm
            norms[norms == 0] = 1.0
            scores.append((matrix @ q) / norms)
        if not scores:
            return []
        values = np.concatenate(scores)
        top_idx = np.argsort(values)[::-1][:top_k]
        return ((ids[i], float(values[i])) for i in top_idx)

    def _similar_pure(self, rows, query_vec, top_k):
        q_norm = math.sqrt(sum(x * x for x in query_vec))
        if q_norm == 0:
            return []

        scored = []
        for eid, blob in rows:
            if len(blob) != len(query_vec) * 4:
                raise IndexValidationError("Stored vector dimensions do not match the query")
            vec = _unpack(blob)
            dot = sum(a * b for a, b in zip(query_vec, vec))
            v_norm = math.sqrt(sum(x * x for x in vec))
            score = dot / (q_norm * v_norm) if v_norm > 0 else 0.0
            scored.append((score, eid))

        scored.sort(reverse=True)
        return ((eid, score) for score, eid in (scored if top_k is None else scored[:top_k]))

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
