"""
utils/embedder.py

Chunks crawled documents and stores them in a local SQLite vector store
using OpenAI text-embedding-3-small embeddings.
"""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

from openai import OpenAI

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "defaults.json"
with open(_CONFIG_PATH, encoding="utf-8") as f:
    _CFG = json.load(f)["app"]

EMBED_MODEL = _CFG["embedding_model"]
CHUNK_SIZE = _CFG["chunk_size"]
CHUNK_OVERLAP = _CFG["chunk_overlap"]

_DATA_DIR = Path(__file__).parent.parent / "data"
_DATA_DIR.mkdir(parents=True, exist_ok=True)
_DB_PATH = _DATA_DIR / "vector_store.db"


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            page_type TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            doc_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding TEXT NOT NULL
        )
        """
    )
    return conn


def get_collection(reset: bool = False):
    """Compatibility shim for existing app code."""
    conn = _get_conn()
    try:
        if reset:
            conn.execute("DELETE FROM chunks")
            conn.commit()
    finally:
        conn.close()
    return {"db_path": str(_DB_PATH)}


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break

        break_pos = -1
        for sep in ["\n\n", ".\n", ". ", "\n", " "]:
            pos = text.rfind(sep, start + chunk_size // 2, end)
            if pos != -1:
                break_pos = pos + len(sep)
                break

        if break_pos == -1:
            break_pos = end

        chunks.append(text[start:break_pos].strip())
        start = break_pos - overlap

    return [chunk for chunk in chunks if len(chunk) > 40]


def _doc_id(url: str, chunk_index: int) -> str:
    return hashlib.md5(f"{url}::{chunk_index}".encode()).hexdigest()


def _embed_texts(texts: list[str], api_key: str) -> list[list[float]]:
    client = OpenAI(api_key=api_key)
    embeddings = []
    batch_size = 128
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend([row.embedding for row in resp.data])
    return embeddings


def ingest_documents(
    documents: list[dict],
    api_key: str,
    reset: bool = False,
    progress_callback=None,
) -> int:
    if reset:
        get_collection(reset=True)
    else:
        get_collection(reset=False)

    rows = []
    texts = []

    for doc_idx, doc in enumerate(documents):
        chunks = _chunk_text(doc["content"])
        for chunk_index, chunk in enumerate(chunks):
            rows.append({
                "id": _doc_id(doc["url"], chunk_index),
                "url": doc["url"],
                "title": doc["title"][:200],
                "page_type": doc["page_type"],
                "chunk_index": chunk_index,
                "doc_index": doc_idx,
                "content": chunk,
            })
            texts.append(chunk)

        if progress_callback:
            progress_callback(
                doc_idx + 1,
                len(documents),
                f"Chunked: {doc['title'][:40]} ({len(chunks)} chunks)",
            )

    if not rows:
        return 0

    if progress_callback:
        progress_callback(0, 1, f"Embedding {len(rows)} chunks with OpenAI...")

    embeddings = _embed_texts(texts, api_key)

    conn = _get_conn()
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO chunks (
                id, url, title, page_type, chunk_index, doc_index, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["id"],
                    row["url"],
                    row["title"],
                    row["page_type"],
                    row["chunk_index"],
                    row["doc_index"],
                    row["content"],
                    json.dumps(embedding),
                )
                for row, embedding in zip(rows, embeddings)
            ],
        )
        conn.commit()
    finally:
        conn.close()

    if progress_callback:
        progress_callback(1, 1, f"Ingested {len(rows)} chunks into local vector store")

    print(f"[Embedder] OK {len(rows)} chunks stored in SQLite vector store.")
    return len(rows)


def get_collection_stats() -> dict:
    conn = _get_conn()
    try:
        cur = conn.execute("SELECT COUNT(*) FROM chunks")
        row = cur.fetchone()
        return {
            "total_chunks": int(row[0]) if row else 0,
            "collection": "sqlite_chunks",
            "db_path": str(_DB_PATH),
        }
    finally:
        conn.close()


def load_all_chunks(page_type_filter: str | None = None) -> list[dict]:
    conn = _get_conn()
    try:
        if page_type_filter:
            cur = conn.execute(
                """
                SELECT id, url, title, page_type, chunk_index, doc_index, content, embedding
                FROM chunks
                WHERE page_type = ?
                """,
                (page_type_filter,),
            )
        else:
            cur = conn.execute(
                """
                SELECT id, url, title, page_type, chunk_index, doc_index, content, embedding
                FROM chunks
                """
            )
        rows = cur.fetchall()
        return [
            {
                "id": row[0],
                "url": row[1],
                "title": row[2],
                "page_type": row[3],
                "chunk_index": row[4],
                "doc_index": row[5],
                "content": row[6],
                "embedding": json.loads(row[7]),
            }
            for row in rows
        ]
    finally:
        conn.close()
