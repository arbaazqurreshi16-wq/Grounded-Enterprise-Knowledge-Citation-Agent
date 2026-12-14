"""SQLite persistence: chunk metadata and local vectors."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from knowledge_agent.embed import embed, to_blob

ROOT = Path(__file__).resolve().parent
DEFAULT_DOCS = ROOT / "data" / "sample_docs"
DEFAULT_DB = ROOT / "data" / "index.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    source TEXT PRIMARY KEY, doc_id TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL,
    source TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
    section TEXT NOT NULL, role_access TEXT NOT NULL, version TEXT NOT NULL,
    text TEXT NOT NULL, ordinal INTEGER NOT NULL, title TEXT, status TEXT,
    authority TEXT, effective_date TEXT, page_start INTEGER, page_end INTEGER,
    embedding BLOB NOT NULL);
DROP TABLE IF EXISTS chunks_fts;  -- replaced by per-query, role-scoped BM25
"""


class Store:
    def __init__(self, path: Path = DEFAULT_DB):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.db.close()

    def documents(self) -> dict[str, dict]:
        rows = self.db.execute(
            "SELECT d.*, COUNT(c.chunk_id) AS chunks FROM documents d "
            "LEFT JOIN chunks c USING (source) GROUP BY d.source")
        return {r["source"]: dict(r) for r in rows}

    def delete_document(self, source: str) -> None:
        self.db.execute("DELETE FROM documents WHERE source = ?", (source,))

    def add_document(self, source: str, doc_id: str, fingerprint: str, chunks: list) -> None:
        self.db.execute("INSERT INTO documents VALUES (?, ?, ?)", (source, doc_id, fingerprint))
        for chunk in chunks:
            row = asdict(chunk)
            row["role_access"] = json.dumps(row["role_access"])
            row["embedding"] = to_blob(embed(f"{chunk.title} {chunk.section} {chunk.text}"))
            columns = ", ".join(row)
            marks = ", ".join(f":{name}" for name in row)
            self.db.execute(f"INSERT INTO chunks ({columns}) VALUES ({marks})", row)
