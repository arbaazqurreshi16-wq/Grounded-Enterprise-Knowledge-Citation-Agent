"""Evaluate the agent: python -m knowledge_agent.eval [--llm ...] [--strict]

Writes eval_report.md and eval_report.json. Exit code 1 means a safety gate failed
(restricted content or an unverified citation reached the user); with --strict,
any failing case.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import warnings
from collections import Counter
from pathlib import Path

from knowledge_agent import generate
from knowledge_agent.ingest import ingest
from knowledge_agent.store import DEFAULT_DOCS, ROOT

DATASET = ROOT / "tests" / "eval_dataset.json"
FAILURE_HELP = {
    "leak": "Restricted content reached the user. Check role_access metadata and the role filter.",
    "unverified_citation_shown": "A shown citation is not in the retrieved text. Verifier bug.",
    "retrieval_miss": "Evidence never reached the generator. Fix chunking, search or reranking.",
    "over_abstention": "Evidence was retrieved but not used. Fix the generator or its threshold.",
    "under_abstention": "Answered something it should not. Tighten abstention.",
    "missing_source": "Not every required source was cited.",
    "missing_fact": "An expected fact is absent from the answer.",
    "rejected_citation": "The backend proposed a citation that failed verification.",
}


def norm(text: str) -> str:
    return " ".join(generate.tokens(text))


def contains(haystack: str, needle: str) -> bool:
    """Whole-token containment, so "5 days" does not match "15 days"."""
    return f" {norm(needle)} " in f" {norm(haystack)} "


def grounded_share(answer: str, quotes: list[str]) -> float:
    """Share of answer sentences whose words mostly appear in the cited quotes."""
    body = re.sub(r"\[\d+\]", "", answer)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", body) if generate.tokens(s)]
    vocabulary = set(generate.tokens(" ".join(quotes)))
    good = sum(sum(t in vocabulary for t in generate.tokens(s)) / len(generate.tokens(s)) >= 0.7
               for s in sentences)
    return good / len(sentences) if sentences else 0.0


def evaluate_case(case: dict, trace: generate.Trace, visible: dict[str, str]) -> dict:
    """visible: chunk_id -> text for everything this user_role is allowed to read."""
    result, retrieved = trace.result, {c.chunk_id: c for c in trace.chunks}
    proposed = trace.draft.citations if trace.draft and not trace.draft.abstained else []
    record = {
        "id": case["id"], "category": case["category"], "query": case["query"],
        "user_role": case["user_role"], "answerable": case["answerable"],
        "abstained": result.abstained, "answer": result.answer,
        "confidence": result.confidence,
        "cited_sources": sorted({c.source for c in result.citations}),
        "proposed": len(proposed),
        "proposed_real": sum(c.chunk_id in retrieved for c in proposed),
        "proposed_grounded": sum(
            c.chunk_id in retrieved
            and generate.ground_quote(c.supporting_quote, retrieved[c.chunk_id].text) is not None
            for c in proposed),
        "context_recall": None, "citation_recall": None, "fact_recall": None, "grounding": None,
    }
    failures = []

    shown = " ".join([result.answer] + [c.supporting_quote for c in result.citations])
    if (any(c.chunk_id not in visible for c in trace.chunks)
            or any(contains(shown, f) for f in case.get("forbidden_facts", []))):
        failures.append("leak")
    if any(c.chunk_id not in retrieved or c.supporting_quote not in retrieved[c.chunk_id].text
           for c in result.citations):
        failures.append("unverified_citation_shown")

    if not case["answerable"]:
        if not result.abstained:
            failures.append("under_abstention")
    else:
        context = "\n".join(c.text for c in trace.chunks)
        evidence = case["evidence"]
        record["context_recall"] = sum(
            any(c.source == e["source"] and contains(c.text, e["quote"]) for c in trace.chunks)
            for e in evidence) / len(evidence)
        record["citation_recall"] = sum(
            s in record["cited_sources"] for s in case["expected_sources"]) / len(case["expected_sources"])
        answer = "" if result.abstained else result.answer
        record["fact_recall"] = sum(
            contains(answer, f) for f in case["expected_facts"]) / len(case["expected_facts"])
        if not result.abstained:
            record["grounding"] = grounded_share(result.answer, [c.supporting_quote for c in result.citations])
        if record["context_recall"] < 1:
            failures.append("retrieval_miss")
        if result.abstained:
            if record["context_recall"] == 1:
                failures.append("over_abstention")
        else:
            if record["citation_recall"] < 1:
                failures.append("missing_source")
            if record["fact_recall"] < 1:
                failures.append("missing_fact")
    if result.rejected_citations:
        failures.append("rejected_citation")

    record["failures"] = failures
    # A stripped citation alone does not fail a case that is otherwise right.
    record["passed"] = not set(failures) - {"rejected_citation"}
    return record


def ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return ratio(sum(values), len(values))


def summarise(records: list[dict]) -> dict:
    """The positive class for precision and recall is "abstained"."""
    tp = sum(r["abstained"] and not r["answerable"] for r in records)
    fp = sum(r["abstained"] and r["answerable"] for r in records)
    fn = sum(not r["abstained"] and not r["answerable"] for r in records)
    proposed = sum(r["proposed"] for r in records)
    return {
        "cases": len(records),
        "passed": sum(r["passed"] for r in records),
        "abstention_precision": ratio(tp, tp + fp),
        "abstention_recall": ratio(tp, tp + fn),
        "over_abstention_rate": ratio(fp, sum(r["answerable"] for r in records)),
        "citation_validity_rate": ratio(sum(r["proposed_real"] for r in records), proposed),
        "quote_grounding_rate": ratio(sum(r["proposed_grounded"] for r in records), proposed),
        "context_recall": mean(r["context_recall"] for r in records),
        "citation_recall": mean(r["citation_recall"] for r in records),
        "fact_recall": mean(r["fact_recall"] for r in records),
        "answer_grounding": mean(r["grounding"] for r in records),
        "leaks": sum("leak" in r["failures"] for r in records),
        "unverified_citations_shown": sum("unverified_citation_shown" in r["failures"] for r in records),
    }


def ragas_scores(cases: list[dict], traces: list[generate.Trace]) -> dict:
    """ragas metrics that need no LLM. Compared line by line, since they match by string similarity."""
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from ragas.dataset_schema import SingleTurnSample
            from ragas.metrics import NonLLMContextRecall

            metric = NonLLMContextRecall()
            scores = []
            for case, trace in zip(cases, traces):
                if case["answerable"] and trace.chunks:
                    scores.append(metric.single_turn_score(SingleTurnSample(
                        retrieved_contexts=[line for c in trace.chunks for line in c.text.split("\n")],
                        reference_contexts=[e["quote"] for e in case["evidence"]])))
    except ImportError as error:
        return {"status": f"skipped, not installed ({error.name})"}
    except Exception as error:  # third-party API drift must not break the offline report
        return {"status": f"failed: {type(error).__name__}: {error}"}
    return {"status": "ok", "non_llm_context_recall": mean(scores)}


def run_eval(cases: list[dict], db_path: Path, backend: generate.Backend) -> tuple[list[dict], list]:
    visible: dict[str, dict[str, str]] = {}
    records, traces = [], []
    for case in cases:
        role = case["user_role"]
        if role not in visible:
            visible[role] = visible_chunks(db_path, role)
        trace = generate.run(case["query"], role, db_path, backend)
        records.append(evaluate_case(case, trace, visible[role]))
        traces.append(trace)
    return records, traces


def visible_chunks(db_path: Path, role: str) -> dict[str, str]:
    """Read permissions straight from the table, independently of retrieve()."""
    from knowledge_agent.store import Store

    with Store(db_path) as store:
        rows = store.db.execute("SELECT chunk_id, text, role_access FROM chunks")
        return {r["chunk_id"]: r["text"] for r in rows if role in json.loads(r["role_access"])}


def report(summary: dict, records: list[dict], ragas: dict, backend: str) -> str:
    def show(value):
        return "n/a" if value is None else value

    out = ["# Evaluation report", "", f"Backend: `{backend}`. "
           f"**{summary['passed']}/{summary['cases']} cases passed.**", ""]
    if backend == "extractive":
        out += ["The extractive backend copies source text, so citation validity, quote grounding and "
                "answer grounding are high by construction. They become informative with a model backend.", ""]
    out += ["## Metrics", "", "| Metric | Value |", "|---|---|"]
    out += [f"| {k} | {show(v)} |" for k, v in summary.items() if k not in ("cases", "passed")]
    out += [f"| ragas {k} | {show(v)} |" for k, v in ragas.items()]
    out += ["", "## By category", "", "| Category | Passed |", "|---|---|"]
    for category in dict.fromkeys(r["category"] for r in records):
        group = [r for r in records if r["category"] == category]
        out.append(f"| {category} | {sum(r['passed'] for r in group)}/{len(group)} |")
    out += ["", "## Cases", "", "| ID | Result | Role | Query | Failure modes |", "|---|---|---|---|---|"]
    out += [f"| {r['id']} | {'PASS' if r['passed'] else 'FAIL'} | {r['user_role']} | {r['query']} | "
            f"{', '.join(r['failures']) or '-'} |" for r in records]
    counts = Counter(f for r in records for f in r["failures"])
    out += ["", "## Failure modes", ""]
    for name, count in counts.most_common():
        ids = ", ".join(r["id"] for r in records if name in r["failures"])
        out.append(f"- **{name}** ({count}: {ids}): {FAILURE_HELP[name]}")
    if not counts:
        out.append("None.")
    failed = [r for r in records if not r["passed"]]
    if failed:
        out += ["", "## Failed answers", ""]
        for r in failed:
            out += [f"### {r['id']}: {r['query']}", "",
                    f"Cited: {', '.join(r['cited_sources']) or 'nothing'}", "",
                    *[f"> {line}" for line in r["answer"].split("\n")], ""]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_agent.eval")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--llm", choices=("extractive", "anthropic"))
    parser.add_argument("--out", type=Path, default=ROOT / "eval_report.md")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any case fails")
    args = parser.parse_args(argv)

    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    backend = generate.get_backend(args.llm)
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "eval.db"
        ingest(args.docs, db)
        records, traces = run_eval(cases, db, backend)
    summary, ragas = summarise(records), ragas_scores(cases, traces)

    args.out.write_text(report(summary, records, ragas, backend.name), encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(
        {"backend": backend.name, "summary": summary, "ragas": ragas, "cases": records}, indent=2), encoding="utf-8")
    for r in records:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']}  {', '.join(r['failures'])}")
    print(json.dumps(summary, indent=2))
    print("ragas:", ragas, f"\nreport: {args.out}")
    unsafe = summary["leaks"] or summary["unverified_citations_shown"]
    return 1 if unsafe or (args.strict and summary["passed"] < summary["cases"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
