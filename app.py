"""Ask a question: python -m knowledge_agent.app "question" --user-role employee"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from knowledge_agent.generate import GroundedAnswer, answer, get_backend
from knowledge_agent.ingest import ROLES
from knowledge_agent.store import DEFAULT_DB


def render(result: GroundedAnswer) -> str:
    status = "ABSTAINED" if result.abstained else f"ANSWER (confidence {result.confidence:.2f})"
    out = [status, result.answer]
    if result.citations:
        lines = ["Citations:"]
        for n, c in enumerate(result.citations, 1):
            quote = c.supporting_quote.replace("\n", "\n        ")
            lines.append(f"  [{n}] {c.source} § {c.section}  ({c.chunk_id})\n      > {quote}")
        out.append("\n".join(lines))
    out += [f"Warning: {w}" for w in result.warnings]
    out += [f"Rejected: {r}" for r in result.rejected_citations]
    return "\n\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_agent.app")
    parser.add_argument("query")
    # NOTE: a real service must take the role from authentication, never from the caller.
    parser.add_argument("--user-role", "--role", choices=ROLES, default="employee")
    parser.add_argument("--llm", choices=("extractive", "anthropic"),
                        help="default: $KA_LLM or extractive (offline)")
    parser.add_argument("--json", action="store_true", help="print the response model as JSON")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args(argv)
    try:
        result = answer(args.query, args.user_role, args.db, get_backend(args.llm))
    except Exception as error:  # CLI boundary: missing index, key, package or API failure
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
