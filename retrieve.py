"""Hybrid retrieval: role filter -> BM25 + vector search -> RRF -> rerank."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from knowledge_agent.embed import embed, from_blob, words
from knowledge_agent.ingest import ROLES
from knowledge_agent.rerank import Reranker, codes, get_reranker
from knowledge_agent.store import DEFAULT_DB, Store

RRF_K = 60
CANDIDATES = 20  # how many fused results the reranker sees
MIN_SIMILARITY = 0.05


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: str
    source: str
    section: str
    text: str
    retrieval_score: float  # RRF: reflects rank positions, NOT absolute relevance
    rerank_score: float  # relevance from the reranker; orders the results
    reranker: str
    doc_id: str
    title: str
    version: str
    status: str
    authority: str
    page_start: int | None


def allowed_chunks(db: sqlite3.Connection, role: str, include_superseded: bool) -> dict[str, dict]:
    """The only place chunks are read. Everything downstream sees just these rows."""
    rows = db.execute(
        "SELECT * FROM chunks WHERE EXISTS "
        "(SELECT 1 FROM json_each(chunks.role_access) WHERE value = ?) "
        "AND (? OR status != 'superseded') ORDER BY chunk_id", (role, include_superseded))
    return {r["chunk_id"]: dict(r) for r in rows}


def bm25_search(db: sqlite3.Connection, query: str, chunks: dict[str, dict]) -> list[str]:
    """BM25 over a temporary index of allowed chunks, so that restricted text
    cannot influence term statistics, and therefore ranking."""
    terms = [f'"{w}"' for w in words(query)]
    # Identifiers are also searched as phrases: ERR-4012 -> "err 4012".
    terms += [f'"{" ".join(words(c))}"' for c in sorted(codes(query)) if words(c)]
    if not terms:
        return []
    db.execute("CREATE VIRTUAL TABLE temp.lexical USING fts5("
               "chunk_id UNINDEXED, doc_id, title, section, text, tokenize='porter unicode61')")
    db.executemany(
        "INSERT INTO temp.lexical VALUES (:chunk_id, :doc_id, :title, :section, :text)",
        chunks.values())
    return [r[0] for r in db.execute(
        "SELECT chunk_id FROM temp.lexical WHERE lexical MATCH ? "
        "ORDER BY bm25(lexical, 0, 1.0, 0.5, 2.0, 1.0), chunk_id", (" OR ".join(terms),))]


def vector_search(query: str, chunks: dict[str, dict]) -> list[str]:
    query_vector = embed(query)
    similarity = {cid: sum(a * b for a, b in zip(query_vector, from_blob(c["embedding"])))
                  for cid, c in chunks.items()}
    return sorted((c for c in similarity if similarity[c] > MIN_SIMILARITY),
                  key=lambda c: (-similarity[c], c))


def reciprocal_rank_fusion(*rankings: list[str], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return scores


def retrieve(query: str, user_role: str, top_k: int = 5, *, db_path: Path = DEFAULT_DB,
             include_superseded: bool = False,
             reranker: Reranker | None = None) -> list[RetrievalResult]:
    """Return up to top_k chunks visible to user_role, best first.

    Queries with no searchable words return []. Unknown roles raise ValueError.
    """
    if user_role not in ROLES:
        raise ValueError(f"unknown role: {user_role!r}")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not Path(db_path).exists():
        raise FileNotFoundError(f"no index at {db_path}; run python -m knowledge_agent.ingest")
    if not words(query):
        return []

    with Store(db_path) as store:
        chunks = allowed_chunks(store.db, user_role, include_superseded)
        fused = reciprocal_rank_fusion(bm25_search(store.db, query, chunks),
                                       vector_search(query, chunks))
    pool = sorted(fused, key=lambda c: (-fused[c], c))[: max(CANDIDATES, top_k)]
    if not pool:
        return []

    reranker = reranker or get_reranker()
    relevance = reranker.score(query, [chunks[c] for c in pool], list(chunks.values()))
    ranked = sorted(zip(pool, relevance), key=lambda p: (-p[1], -fused[p[0]], p[0]))

    fields = ("chunk_id", "source", "section", "text", "doc_id", "title", "version",
              "status", "authority", "page_start")
    return [RetrievalResult(**{f: chunks[cid][f] for f in fields},
                            retrieval_score=fused[cid], rerank_score=score,
                            reranker=reranker.name)
            for cid, score in ranked[:top_k]]
