"""Embedding store: sqlite + OpenAI API + cosine similarity."""

from __future__ import annotations

import math
import sqlite3
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from openai import OpenAI

from simple_rag.config import db_path as default_db_path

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
    dims INTEGER
);
CREATE TABLE IF NOT EXISTS embeddings (
    collection_id INTEGER REFERENCES collections(id),
    id TEXT,
    content TEXT,
    embedding BLOB,
    PRIMARY KEY (collection_id, id)
);
"""

MIGRATE_REPO_PATH = "ALTER TABLE collections ADD COLUMN repo_path TEXT"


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
        try:
            self.db.execute(MIGRATE_REPO_PATH)
            self.db.commit()
        except sqlite3.OperationalError:
            pass

    def _collection_id(self, name: str) -> int | None:
        row = self.db.execute("SELECT id FROM collections WHERE name=?", (name,)).fetchone()
        return row[0] if row else None

    def _ensure_collection(self, name: str, model: str, dims: int, repo_path: str | None = None) -> int:
        cid = self._collection_id(name)
        if cid is not None:
            if repo_path:
                self.db.execute("UPDATE collections SET repo_path=? WHERE id=?", (repo_path, cid))
                self.db.commit()
            return cid
        cur = self.db.execute(
            "INSERT INTO collections (name, repo_path, model, dims) VALUES (?, ?, ?, ?)",
            (name, repo_path, model, dims))
        self.db.commit()
        return cur.lastrowid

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

    def embed_and_store(
        self,
        collection: str,
        entries: list[tuple[str, str]],
        client: OpenAI,
        model: str,
        batch_size: int = 50,
        repo_path: str | None = None,
    ) -> int:
        if not entries:
            return 0

        stored = 0
        for i in range(0, len(entries), batch_size):
            batch = entries[i:i + batch_size]
            texts = [content for _, content in batch]
            ids = [eid for eid, _ in batch]

            resp = client.embeddings.create(input=texts, model=model)
            dims = len(resp.data[0].embedding)
            cid = self._ensure_collection(collection, model, dims, repo_path)

            for j, item in enumerate(resp.data):
                self.db.execute(
                    "INSERT OR REPLACE INTO embeddings (collection_id, id, content, embedding) VALUES (?, ?, ?, ?)",
                    (cid, ids[j], texts[j], _pack(item.embedding)))
            self.db.commit()
            stored += len(batch)
            print(f"  embedded {stored}/{len(entries)}", file=sys.stderr)

        return stored

    def similar(
        self,
        collection: str,
        query_vec: list[float],
        top_k: int = 8,
    ) -> list[dict]:
        cid = self._collection_id(collection)
        if cid is None:
            return []

        rows = self.db.execute(
            "SELECT id, content, embedding FROM embeddings WHERE collection_id=?",
            (cid,)).fetchall()

        if not rows:
            return []

        if _HAS_NUMPY:
            return self._similar_numpy(rows, query_vec, top_k)
        return self._similar_pure(rows, query_vec, top_k)

    def _similar_numpy(self, rows, query_vec, top_k):
        q = np.array(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []

        ids = []
        contents = []
        vecs = []
        for eid, content, blob in rows:
            ids.append(eid)
            contents.append(content)
            vecs.append(_unpack(blob))

        mat = np.array(vecs, dtype=np.float32)
        dots = mat @ q
        norms = np.linalg.norm(mat, axis=1) * q_norm
        norms[norms == 0] = 1.0
        scores = dots / norms

        top_idx = np.argsort(scores)[-top_k:][::-1]
        return [
            {"id": ids[i], "score": float(scores[i]), "content": contents[i]}
            for i in top_idx
        ]

    def _similar_pure(self, rows, query_vec, top_k):
        q_norm = math.sqrt(sum(x * x for x in query_vec))
        if q_norm == 0:
            return []

        scored = []
        for eid, content, blob in rows:
            vec = _unpack(blob)
            dot = sum(a * b for a, b in zip(query_vec, vec))
            v_norm = math.sqrt(sum(x * x for x in vec))
            score = dot / (q_norm * v_norm) if v_norm > 0 else 0.0
            scored.append((score, eid, content))

        scored.sort(reverse=True)
        return [
            {"id": eid, "score": score, "content": content}
            for score, eid, content in scored[:top_k]
        ]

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
