"""SQLite persistence for users, documents, and chunks."""

import sqlite3
from pathlib import Path
from typing import Iterable


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing',
                    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(user_id, file_hash)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page_number INTEGER,
                    vector_id INTEGER,
                    UNIQUE(document_id, chunk_index)
                );
                CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks(user_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                """
            )

    def create_user(self, user_id: str, username: str, password_hash: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO users (user_id, username, password_hash) VALUES (?, ?, ?)",
                (user_id, username, password_hash),
            )

    def get_user(self, username: str):
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()

    def create_document(
        self, document_id: str, user_id: str, filename: str,
        stored_path: str, file_hash: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO documents
                   (document_id, user_id, filename, stored_path, file_hash)
                   VALUES (?, ?, ?, ?, ?)""",
                (document_id, user_id, filename, stored_path, file_hash),
            )

    def find_document_by_hash(self, user_id: str, file_hash: str):
        with self.connect() as conn:
            return conn.execute(
                """SELECT document_id, filename FROM documents
                   WHERE user_id = ? AND file_hash = ?""",
                (user_id, file_hash),
            ).fetchone()

    def add_chunks(self, rows: Iterable[tuple]) -> list[int]:
        rows = list(rows)
        if not rows:
            return []
        document_ids = {row[0] for row in rows}
        if len(document_ids) != 1:
            raise ValueError("A chunk batch must belong to exactly one document.")
        document_id = rows[0][0]

        with self.connect() as conn:
            conn.executemany(
                """INSERT INTO chunks
                   (document_id, user_id, chunk_index, text, page_number)
                   VALUES (?, ?, ?, ?, ?)""",
                rows,
            )
            found = conn.execute(
                """SELECT chunk_id FROM chunks
                   WHERE document_id = ? ORDER BY chunk_index""",
                (document_id,),
            ).fetchall()
            ids = [int(row["chunk_id"]) for row in found]
            conn.executemany(
                "UPDATE chunks SET vector_id = chunk_id WHERE chunk_id = ?",
                [(chunk_id,) for chunk_id in ids],
            )
            return ids

    def set_document_status(self, document_id: str, status: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE documents SET status = ? WHERE document_id = ?",
                (status, document_id),
            )

    def list_documents(self, user_id: str):
        with self.connect() as conn:
            return conn.execute(
                """SELECT document_id, filename, status, uploaded_at
                   FROM documents WHERE user_id = ? ORDER BY uploaded_at DESC""",
                (user_id,),
            ).fetchall()

    def get_chunks_for_document(self, user_id: str, document_id: str):
        with self.connect() as conn:
            return conn.execute(
                """SELECT chunk_id, vector_id FROM chunks
                   WHERE user_id = ? AND document_id = ?""",
                (user_id, document_id),
            ).fetchall()

    def get_chunks_by_vector_ids(self, user_id: str, vector_ids: list[int]):
        if not vector_ids:
            return []
        placeholders = ",".join("?" for _ in vector_ids)
        with self.connect() as conn:
            return conn.execute(
                f"""SELECT c.chunk_id, c.vector_id, c.text, c.page_number,
                           d.filename, d.document_id
                    FROM chunks c
                    JOIN documents d ON d.document_id = c.document_id
                    WHERE c.user_id = ? AND c.vector_id IN ({placeholders})""",
                [user_id, *vector_ids],
            ).fetchall()

    def delete_document(self, user_id: str, document_id: str):
        with self.connect() as conn:
            row = conn.execute(
                """SELECT stored_path FROM documents
                   WHERE user_id = ? AND document_id = ?""",
                (user_id, document_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "DELETE FROM documents WHERE user_id = ? AND document_id = ?",
                (user_id, document_id),
            )
            return row["stored_path"]
