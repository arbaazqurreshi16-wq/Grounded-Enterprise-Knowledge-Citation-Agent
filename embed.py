"""Offline embeddings by feature hashing of word stems and character trigrams.

This captures spelling and word-form similarity, NOT meaning ("vacation" will not
match "annual leave"). Replace `embed` with a neural model for semantic recall,
and bump ingest.PIPELINE_VERSION so documents are re-embedded.
"""
from __future__ import annotations

import hashlib
import math
import re
from array import array

DIM = 512
STOPWORDS = frozenset("""a an and any are as at be been being but by can could did do does for from
get had has have how i if in into is it its long many may me much must my need needs of on or our
should so some than that the their them then there these they this to under up us was we were what
when where which who why will with within would you your company meridian policy allowed
employee employees far use used""".split())


def stem(word: str) -> str:
    """Deliberately tiny stemmer: enough to align plurals and verb forms."""
    for suffix, replacement in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)] + replacement
            # submitted -> submit, planning -> plan
            if suffix in ("ing", "ed") and word[-1] == word[-2] and word[-1] not in "aeioulsz":
                word = word[:-1]
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def terms(text: str) -> list[str]:
    return [stem(w) for w in words(text)]


def embed(text: str) -> list[float]:
    vector = [0.0] * DIM
    for term in terms(text):
        padded = f"#{term}#"
        features = [(term, 1.0)] + [(padded[i:i + 3], 0.3) for i in range(len(padded) - 2)]
        for feature, weight in features:
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
            vector[h % DIM] += weight if h >> 63 else -weight
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def to_blob(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def from_blob(blob: bytes) -> array:
    result = array("f")
    result.frombytes(blob)
    return result
