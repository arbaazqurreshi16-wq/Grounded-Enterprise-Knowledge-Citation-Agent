"""Second-stage rerankers: a deterministic default and an optional local cross-encoder.

Configuration (environment variables):
  KA_RERANKER        auto (default) | lexical | cross-encoder
  KA_RERANKER_MODEL  cross-encoder name or local directory

`auto` uses the cross-encoder if it loads from local files, else the lexical
reranker. `cross-encoder` raises instead of silently falling back.
Models are never downloaded at query time.
"""
from __future__ import annotations

import logging
import math
import os
import re
from functools import lru_cache
from typing import Protocol, Sequence

from knowledge_agent.embed import terms

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
WEIGHTS = {"coverage": 0.6, "codes": 0.2, "phrase": 0.1, "heading": 0.1}
log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, chunks: Sequence[dict], corpus: Sequence[dict]) -> list[float]:
        """One score per chunk, higher is better. `corpus` is what the user may see."""


def codes(text: str) -> set[str]:
    """Identifiers such as ERR-4012, HR-LEAVE or 2-tier that should match exactly."""
    found = set()
    for token in re.findall(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*", text):
        has_digit = any(c.isdigit() for c in token)
        has_alpha = any(c.isalpha() for c in token)
        joined = not token.isalnum()
        if (has_digit and has_alpha) or (joined and has_alpha and any(c.isupper() for c in token)):
            found.add(token.lower())
    return found


def has_code(code: str, text: str) -> bool:
    """Whole-identifier match: ERR-401 does not match ERR-4012."""
    return re.search(rf"(?<![\w-]){re.escape(code)}(?![\w-])", text.lower()) is not None


def searchable(chunk: dict) -> str:
    return f"{chunk['doc_id']} {chunk['title']} {chunk['section']} {chunk['text']}"


class LexicalReranker:
    """Absolute relevance in [0, 1]; 0 means nothing from the query was found.

    Rare terms weigh more (IDF over the user's visible corpus only), with bonuses
    for exact identifiers, adjacent query words and heading matches.
    """

    name = "lexical"

    def score(self, query: str, chunks: Sequence[dict], corpus: Sequence[dict]) -> list[float]:
        ordered = terms(query)
        wanted = set(ordered)
        if not wanted:
            return [0.0] * len(chunks)
        document_terms = [set(terms(searchable(c))) for c in corpus]
        idf = {}
        for term in wanted:
            df = sum(term in d for d in document_terms)
            idf[term] = math.log(1 + (len(corpus) - df + 0.5) / (df + 0.5))
        total = sum(idf.values())
        pairs = set(zip(ordered, ordered[1:]))
        identifiers = codes(query)

        scores = []
        for chunk in chunks:
            text = searchable(chunk)
            sequence = terms(text)
            heading = set(terms(f"{chunk['title']} {chunk['section']}"))
            parts = {
                "coverage": sum(idf[t] for t in wanted & set(sequence)) / total,
                "heading": sum(idf[t] for t in wanted & heading) / total,
            }
            # A signal the query cannot exercise is left out, not counted as a miss.
            if pairs:
                parts["phrase"] = len(pairs & set(zip(sequence, sequence[1:]))) / len(pairs)
            if identifiers:
                parts["codes"] = sum(has_code(c, text) for c in identifiers) / len(identifiers)
            scores.append(sum(WEIGHTS[k] * v for k, v in parts.items())
                          / sum(WEIGHTS[k] for k in parts))
        return scores


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly. The score scale depends on the model."""

    name = "cross-encoder"

    def __init__(self, model: str = DEFAULT_MODEL):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.model = CrossEncoder(model, local_files_only=True)

    def score(self, query: str, chunks: Sequence[dict], corpus: Sequence[dict]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, f"{c['title']} - {c['section']}\n{c['text']}") for c in chunks]
        return [float(s) for s in self.model.predict(pairs)]


@lru_cache(maxsize=4)
def _build(mode: str, model: str) -> Reranker:
    if mode == "lexical":
        return LexicalReranker()
    if mode == "cross-encoder":
        return CrossEncoderReranker(model)
    if mode != "auto":
        raise ValueError(f"KA_RERANKER must be auto, lexical or cross-encoder, not {mode!r}")
    try:
        return CrossEncoderReranker(model)
    except (ImportError, OSError, ValueError) as error:
        log.info("cross-encoder unavailable (%s); using lexical reranker", error)
        return LexicalReranker()


def get_reranker(mode: str | None = None, model: str | None = None) -> Reranker:
    return _build(mode or os.getenv("KA_RERANKER", "auto"),
                  model or os.getenv("KA_RERANKER_MODEL", DEFAULT_MODEL))
