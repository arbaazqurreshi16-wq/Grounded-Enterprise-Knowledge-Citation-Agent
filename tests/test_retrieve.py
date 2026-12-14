import json
import sqlite3
import sys
import types

import pytest

from knowledge_agent import rerank
from knowledge_agent.ingest import ROLES, ingest
from knowledge_agent.retrieve import reciprocal_rank_fusion, retrieve

LEXICAL = rerank.LexicalReranker()


def doc(doc_id, roles, body):
    return f"---\ndoc_id: {doc_id}\ntitle: {doc_id}\nrole_access: {roles}\n---\n{body}\n"


PUBLIC = {
    "errors.md": doc("OPS-ERRORS", "employee, manager, admin",
                     "## Payment gateway\n\nERR-4012 means the card token expired. Ask the user to retry.\n\n"
                     "## Ledger sync\n\nERR-4021 means the ledger is locked. Wait for the nightly job.\n\n"
                     "## Password reset\n\nReset your password from the self-service portal."),
    "handbook.md": doc("HR-HANDBOOK", "employee, manager, admin",
                       "## Leave\n\nAnnual leave requests go to your line manager."),
}
RESTRICTED = {
    "salary.md": doc("HR-SALARY", "manager, admin",
                     "## Bands\n\nSalary band ZEBRA-9 caps the annual raise. Reset password codes."),
    "vault.md": doc("IT-VAULT", "admin",
                    "## Break glass\n\nThe vault password for ERR-4012 recovery is held by two administrators."),
}


def build(tmp_path, files):
    docs = tmp_path / "docs"
    docs.mkdir(parents=True)
    for name, content in files.items():
        (docs / name).write_text(content)
    ingest(docs, tmp_path / "index.db")
    return tmp_path / "index.db"


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build(tmp_path_factory.mktemp("kb"), PUBLIC | RESTRICTED)


@pytest.fixture(scope="module")
def sample_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("sample") / "index.db"
    ingest(db_path=path)
    return path


def search(query, role, db_path, **kwargs):
    kwargs.setdefault("reranker", LEXICAL)
    return retrieve(query, role, db_path=db_path, **kwargs)


# ---------------------------------------------------------------- role isolation

@pytest.mark.parametrize("role", ROLES)
def test_only_chunks_listing_the_role_are_returned(sample_db, role):
    with sqlite3.connect(sample_db) as con:
        access = {cid: json.loads(a) for cid, a in con.execute("SELECT chunk_id, role_access FROM chunks")}
        texts = [t for (t,) in con.execute("SELECT text FROM chunks")]
    # Query with every chunk's own text: the strongest possible pull towards restricted ones.
    for query in texts:
        hits = search(query, role, sample_db, top_k=100, include_superseded=True)
        assert all(role in access[h.chunk_id] for h in hits)


@pytest.mark.parametrize("role, visible", [
    ("employee", set()), ("manager", {"HR-SALARY"}), ("admin", {"HR-SALARY", "IT-VAULT"})])
def test_each_role_sees_exactly_its_restricted_documents(db, role, visible):
    hits = search("vault password salary band ZEBRA-9 break glass", role, db, top_k=50)
    assert {h.doc_id for h in hits} & {"HR-SALARY", "IT-VAULT"} == visible


def test_restricted_documents_do_not_influence_scores(tmp_path):
    """An employee gets identical results whether or not restricted files exist."""
    without = build(tmp_path / "a", PUBLIC)
    with_secrets = build(tmp_path / "b", PUBLIC | RESTRICTED)
    query = "how do I reset my password after ERR-4012"
    assert search(query, "employee", without) == search(query, "employee", with_secrets)


@pytest.mark.parametrize("role", ["", "root", "Employee", "employee' OR 1=1 --"])
def test_unknown_role_is_rejected(db, role):
    with pytest.raises(ValueError):
        search("password", role, db)


# ---------------------------------------------------------------- matching

@pytest.mark.parametrize("code, section", [("ERR-4012", "Payment gateway"), ("err-4021", "Ledger sync")])
def test_exact_code_picks_the_right_near_identical_chunk(db, code, section):
    top = search(f"what does {code} mean", "employee", db)[0]
    assert top.section == section
    assert code.upper() in top.text


def test_partial_code_is_not_an_exact_match():
    assert rerank.has_code("err-401", "see ERR-401.")
    assert not rerank.has_code("err-401", "see ERR-4012")


def test_natural_language_query_and_word_forms(db):
    assert search("resetting passwords", "employee", db)[0].section == "Password reset"
    assert search("who do leave requests go to?", "employee", db)[0].doc_id == "HR-HANDBOOK"


def test_document_id_is_searchable(sample_db):
    assert search("HR-EXPENSE", "employee", sample_db)[0].doc_id == "HR-EXPENSE"


# ---------------------------------------------------------------- edge cases

@pytest.mark.parametrize("query", ["", "   ", "?!*\"()", "the and of", "छुट्टी"])
def test_queries_without_searchable_words_return_empty(db, query):
    assert search(query, "employee", db) == []


@pytest.mark.parametrize("query", ["zzqxv blorptang", "quantum chromodynamics lattice"])
def test_non_matching_queries_score_zero(db, query):
    assert all(h.rerank_score == 0 for h in search(query, "employee", db))


@pytest.mark.parametrize("query", ['" OR NEAR( *', "NOT AND password:", "a" * 5000])
def test_hostile_input_does_not_crash(db, query):
    assert isinstance(search(query, "employee", db), list)


def test_empty_index(tmp_path):
    assert search("password", "admin", build(tmp_path, {})) == []


def test_bad_top_k_and_missing_index(db, tmp_path):
    with pytest.raises(ValueError):
        search("password", "admin", db, top_k=0)
    with pytest.raises(FileNotFoundError):
        search("password", "admin", tmp_path / "none.db")


# ---------------------------------------------------------------- scores and reranking

def test_rrf_rewards_agreement():
    scores = reciprocal_rank_fusion(["a", "b"], ["b", "c"])
    assert scores["b"] > scores["a"] > scores["c"]


def test_result_shape_order_and_determinism(db):
    hits = search("password reset", "admin", db, top_k=3)
    assert 0 < len(hits) <= 3
    for h in hits:
        assert h.chunk_id and h.source and h.section and h.text
        assert h.retrieval_score > 0 and 0 <= h.rerank_score <= 1
    assert [h.rerank_score for h in hits] == sorted((h.rerank_score for h in hits), reverse=True)
    assert hits == search("password reset", "admin", db, top_k=3)


def test_reranker_controls_order_and_only_sees_allowed_chunks(db):
    seen = []

    class Reverse:
        name = "reverse"

        def score(self, query, chunks, corpus):
            seen.extend(c["doc_id"] for c in [*chunks, *corpus])
            return [float(i) for i in range(len(chunks))]

    hits = search("password", "employee", db, reranker=Reverse())
    assert [h.rerank_score for h in hits] == sorted((h.rerank_score for h in hits), reverse=True)
    assert hits[0].reranker == "reverse"
    assert not {"HR-SALARY", "IT-VAULT"} & set(seen)


@pytest.fixture
def fresh_reranker_cache():
    rerank._build.cache_clear()
    yield
    rerank._build.cache_clear()


def test_auto_falls_back_without_the_library(monkeypatch, fresh_reranker_cache):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert rerank.get_reranker("auto").name == "lexical"
    with pytest.raises(ImportError):
        rerank.get_reranker("cross-encoder")
    with pytest.raises(ValueError):
        rerank.get_reranker("typo")


def test_cross_encoder_adapter_with_stub_library(db, monkeypatch, fresh_reranker_cache):
    """Exercises the wiring only; no real model is loaded."""
    class Stub:
        def __init__(self, model, local_files_only):
            assert local_files_only

        def predict(self, pairs):
            return [1.0 if "ERR-4021" in passage else 0.0 for _, passage in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=Stub))
    monkeypatch.setenv("KA_RERANKER", "cross-encoder")
    top = retrieve("ERR code", "employee", db_path=db)[0]
    assert top.section == "Ledger sync" and top.reranker == "cross-encoder"
