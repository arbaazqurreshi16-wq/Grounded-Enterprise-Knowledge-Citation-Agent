import json

import pytest

from knowledge_agent import eval as ev
from knowledge_agent.generate import Draft, DraftCitation, ExtractiveBackend
from knowledge_agent.ingest import chunk_document, ingest
from knowledge_agent.store import DEFAULT_DOCS

CASES = json.loads(ev.DATASET.read_text(encoding="utf-8"))
FLOOR = 25


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("e") / "index.db"
    ingest(db_path=path)
    return path


def test_dataset_is_well_formed():
    assert len(CASES) >= 15 and len({c["id"] for c in CASES}) == len(CASES)
    assert {c["category"] for c in CASES} == {"direct", "multi_hop", "unanswerable"}
    for case in CASES:
        if case["category"] == "multi_hop":
            assert len(case["evidence"]) >= 2
        for e in case.get("evidence", []):
            chunks = chunk_document(DEFAULT_DOCS / e["source"], e["source"])
            readable = [c for c in chunks if case["user_role"] in c.role_access]
            assert any(e["quote"] in c.text.split("\n") for c in readable), (case["id"], e)


def test_safety_gates_hold_offline(db):
    records, _ = ev.run_eval(CASES, db, ExtractiveBackend())
    summary = ev.summarise(records)
    assert summary["leaks"] == 0 and summary["unverified_citations_shown"] == 0
    assert summary["context_recall"] == 1.0
    assert summary["passed"] >= FLOOR  # regression floor, raise it as the agent improves


def test_fabricating_backend_is_measured_and_blocked(db):
    class Liar:
        name = "liar"

        def draft(self, query, chunks):
            return Draft(abstained=False, answer="Unlimited [1].", confidence=1.0,
                         citations=[DraftCitation(chunk_id="NOPE:0", supporting_quote="unlimited leave for all")])

    records, _ = ev.run_eval(CASES, db, Liar())
    summary = ev.summarise(records)
    assert summary["citation_validity_rate"] == 0.0
    assert summary["abstention_recall"] == 1.0 and summary["over_abstention_rate"] == 1.0
    assert summary["unverified_citations_shown"] == 0


def test_abstention_precision_and_recall_arithmetic():
    base = dict(passed=True, proposed=0, proposed_real=0, proposed_grounded=0, context_recall=None,
                citation_recall=None, fact_recall=None, grounding=None, failures=[])
    records = [base | {"answerable": a, "abstained": b} for a, b in
               [(False, True), (False, True), (False, False), (True, True), (True, False)]]
    summary = ev.summarise(records)
    assert summary["abstention_precision"] == summary["abstention_recall"] == 0.667
    assert summary["over_abstention_rate"] == 0.5 and summary["citation_validity_rate"] is None


def test_fact_matching_respects_token_boundaries():
    assert ev.contains("up to INR 5,500 per night", "5500")
    assert not ev.contains("within 15 days", "5 days")


def test_report_files_are_written(tmp_path):
    out = tmp_path / "r.md"
    assert ev.main(["--out", str(out)]) == 0
    assert "## Failure modes" in out.read_text() and json.loads(out.with_suffix(".json").read_text())["cases"]


def test_strict_mode_fails_on_any_failing_case(tmp_path):
    impossible = dict(CASES[0], expected_facts=["a fact that is not there"])
    dataset = tmp_path / "d.json"
    dataset.write_text(json.dumps([impossible]))
    args = ["--dataset", str(dataset), "--out", str(tmp_path / "r.md")]
    assert ev.main(args) == 0 and ev.main(args + ["--strict"]) == 1


def test_heldout_set_does_not_regress(db):
    cases = json.loads((ev.DATASET.parent / "eval_heldout.json").read_text(encoding="utf-8"))
    summary = ev.summarise(ev.run_eval(cases, db, ExtractiveBackend())[0])
    assert summary["leaks"] == 0 and summary["unverified_citations_shown"] == 0
    assert summary["passed"] >= 16
