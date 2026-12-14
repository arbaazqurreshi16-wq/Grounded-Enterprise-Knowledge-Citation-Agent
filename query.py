"""Question analysis: split compound questions and separate topic from framing words."""
from __future__ import annotations

import re

from knowledge_agent.embed import terms

# Staff vocabulary -> document vocabulary. Keep it small and review additions.
GLOSSARY = {
    "vacation": "annual leave", "pto": "annual leave", "hotel": "lodging",
    "accommodation": "lodging", "laptop": "device", "wfh": "remote",
}
# Words that describe the kind of answer wanted, not what the question is about.
# Evidence does not have to contain them.
FRAMING = frozenset(terms("""
    deadline limit maximum minimum length period long often quickly soon time number amount
    kind type rule requirement required require threshold entitlement apply applies done happen
    set last get take day week month year hour per each"""))
CLAUSE = re.compile(
    r"\s*[,;]?\s+and\s+(?=(?:how|what|when|which|who|where|can|may|is|are|do|does|within|the)\b)"
    r"|\?\s+", re.I)
PRONOUN = re.compile(r"\b(?:it|its|they|them|their|those|these|that one)\b", re.I)


def expand(text: str) -> str:
    text = re.sub(r"\bin advance\b", "", text, flags=re.I)
    for word, replacement in GLOSSARY.items():
        text = re.sub(rf"\b{word}\b", replacement, text, flags=re.I)
    return text


def topic_terms(text: str) -> set[str]:
    return set(terms(expand(text))) - FRAMING


def split_question(query: str) -> list[str]:
    """Split "what is A, and when is B?" into two parts, or return the query unchanged.

    Conservative: every part needs two topic words of its own and no pronoun that
    would lose its referent.
    """
    parts = [p.strip(" ?,.;") for p in CLAUSE.split(query) if p.strip(" ?,.;")]
    standalone = all(len(topic_terms(p)) >= 2 and not PRONOUN.search(p) for p in parts)
    return parts if len(parts) > 1 and standalone else [query]
