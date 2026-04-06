"""
utils/rag.py

RAG retrieval layer for the local SQLite vector store.
"""

import json
import math
from pathlib import Path
from typing import Optional

from openai import OpenAI

from utils.embedder import EMBED_MODEL, get_collection_stats, load_all_chunks

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "defaults.json"
with open(_CONFIG_PATH, encoding="utf-8") as f:
    _CFG = json.load(f)["app"]

TOP_K = _CFG["top_k_retrieval"]


def _embed_query(query: str, api_key: str) -> list[float]:
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model=EMBED_MODEL, input=[query])
    return resp.data[0].embedding


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(
    query: str,
    api_key: str,
    top_k: int = TOP_K,
    page_type_filter: Optional[str] = None,
) -> list[dict]:
    try:
        if get_collection_stats().get("total_chunks", 0) == 0:
            return []

        query_embedding = _embed_query(query, api_key)
        rows = load_all_chunks(page_type_filter=page_type_filter)

        scored = []
        for row in rows:
            score = round(_cosine_similarity(query_embedding, row["embedding"]), 4)
            if score >= 0.25:
                scored.append({
                    "text": row["content"],
                    "url": row["url"],
                    "title": row["title"],
                    "page_type": row["page_type"],
                    "score": score,
                })

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]
    except Exception as exc:
        print(f"[RAG] WARN Retrieval error: {exc}")
        return []


def format_context(chunks: list[dict], max_chars: int = 3000) -> str:
    if not chunks:
        return ""

    parts = []
    total = 0
    for i, chunk in enumerate(chunks, 1):
        snippet = (
            f"[Source {i}: {chunk['title']} | {chunk['url']} | type: {chunk['page_type']}]\n"
            f"{chunk['text']}"
        )
        if total + len(snippet) > max_chars:
            break
        parts.append(snippet)
        total += len(snippet)

    return "\n\n---\n\n".join(parts)


def retrieve_and_format(query: str, api_key: str, top_k: int = TOP_K) -> tuple[str, list[dict]]:
    chunks = retrieve(query, api_key, top_k=top_k)
    return format_context(chunks), chunks


def is_kb_ready(min_chunks: int = 1) -> bool:
    try:
        return get_collection_stats().get("total_chunks", 0) >= min_chunks
    except Exception:
        return False
