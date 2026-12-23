"""Small local SQLite file: which PDFs are indexed, index info, optional chat history."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class DocRow:
    filename: str
    sha256: str
    size: int
    mtime_ns: int
    pages: int
    chunks: int
    status: str
    message: str
    updated_at: str


@dataclass
class IndexInfo:
    collection: str
    signature: str
    embed_model: str


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS documents (
                    collection TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    pages INTEGER NOT NULL DEFAULT 0,
                    chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (collection, filename)
                );
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources TEXT NOT NULL DEFAULT '[]'
                );
                """
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- meta / index info -------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with closing(self._conn()) as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_index_info(self) -> IndexInfo | None:
        collection = self.get_meta("active_collection")
        if not collection:
            return None
        return IndexInfo(
            collection=collection,
            signature=self.get_meta("active_signature") or "",
            embed_model=self.get_meta("active_embed_model") or "",
        )

    def set_index_info(self, info: IndexInfo) -> None:
        self.set_meta("active_collection", info.collection)
        self.set_meta("active_signature", info.signature)
        self.set_meta("active_embed_model", info.embed_model)

    # ---- documents ---------------------------------------------------------
    def documents(self, collection: str) -> dict[str, DocRow]:
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT filename, sha256, size, mtime_ns, pages, chunks, status, message, updated_at "
                "FROM documents WHERE collection = ? ORDER BY filename",
                (collection,),
            ).fetchall()
        return {r["filename"]: DocRow(**dict(r)) for r in rows}

    def upsert_document(
        self,
        collection: str,
        filename: str,
        *,
        sha256: str,
        size: int,
        mtime_ns: int,
        pages: int = 0,
        chunks: int = 0,
        status: str,
        message: str = "",
    ) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute(
                """
                INSERT INTO documents(collection, filename, sha256, size, mtime_ns, pages, chunks,
                                      status, message, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(collection, filename) DO UPDATE SET
                    sha256 = excluded.sha256, size = excluded.size, mtime_ns = excluded.mtime_ns,
                    pages = excluded.pages, chunks = excluded.chunks, status = excluded.status,
                    message = excluded.message, updated_at = excluded.updated_at
                """,
                (collection, filename, sha256, size, mtime_ns, pages, chunks, status, message, _now()),
            )

    def delete_document(self, collection: str, filename: str) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute(
                "DELETE FROM documents WHERE collection = ? AND filename = ?", (collection, filename)
            )

    def delete_collection_rows(self, collection: str) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute("DELETE FROM documents WHERE collection = ?", (collection,))

    # ---- chat history (off unless SAVE_CHAT_HISTORY=true) -------------------
    def add_history(self, question: str, answer: str, sources: list[dict]) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute(
                "INSERT INTO chat_history(created_at, question, answer, sources) VALUES(?, ?, ?, ?)",
                (_now(), question, answer, json.dumps(sources)),
            )

    def clear_history(self) -> int:
        with closing(self._conn()) as conn, conn:
            return conn.execute("DELETE FROM chat_history").rowcount
