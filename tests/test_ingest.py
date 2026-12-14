import shutil
import sqlite3

import pytest

from knowledge_agent import ingest as ing
from knowledge_agent.store import DEFAULT_DOCS


@pytest.fixture
def corpus(tmp_path):
    docs = tmp_path / "docs"
    shutil.copytree(DEFAULT_DOCS, docs)
    return docs, tmp_path / "index.db"


def rows(db, sql):
    with sqlite3.connect(db) as con:
        return con.execute(sql).fetchall()


def snapshot(db):
    return rows(db, "SELECT chunk_id, text FROM chunks ORDER BY 1")


def test_reingest_is_idempotent(corpus):
    docs, db = corpus
    first = ing.ingest(docs, db)
    before = snapshot(db)
    second = ing.ingest(docs, db)
    assert {r["status"] for r in first} == {"added"}
    assert {r["status"] for r in second} == {"unchanged"}
    assert snapshot(db) == before
    assert len(before) == sum(r["chunks"] for r in first)


def test_update_and_removal_leave_no_stale_rows(corpus):
    docs, db = corpus
    ing.ingest(docs, db)
    policy = docs / "hr_expense_policy.md"
    policy.write_text(policy.read_text().replace("within 30 days", "within 21 days"))
    (docs / "hr_manager_faq_notes.txt").unlink()
    status = {r["doc_id"]: r["status"] for r in ing.ingest(docs, db)}
    assert status["HR-EXPENSE"] == "updated" and status["HR-NOTES"] == "removed"
    text = " ".join(r[0] for r in rows(db, "SELECT text FROM chunks"))
    assert "within 21 days" in text and "within 30 days" not in text
    assert not rows(db, "SELECT 1 FROM chunks WHERE doc_id = 'HR-NOTES'")


def test_failed_ingest_rolls_back(corpus):
    docs, db = corpus
    ing.ingest(docs, db)
    before = snapshot(db)
    (docs / "hr_expense_policy.md").write_text("---\ndoc_id: HR-LEAVE\n---\n## A\nDuplicate id.\n")
    with pytest.raises(ValueError, match="duplicate doc_id"):
        ing.ingest(docs, db)
    assert snapshot(db) == before


def test_missing_directory_does_not_wipe_index(corpus):
    docs, db = corpus
    ing.ingest(docs, db)
    before = snapshot(db)
    with pytest.raises(FileNotFoundError):
        ing.ingest(docs / "typo", db)
    assert snapshot(db) == before


def test_pdf_keeps_sections_and_pages():
    chunks = ing.chunk_document(DEFAULT_DOCS / "it_access_control_policy.pdf", "a.pdf")
    by_section = {c.section: c for c in chunks}
    nested = by_section["2. PASSWORDS AND AUTHENTICATION > 2.1 Password Rules"]
    assert nested.page_start == 1 and "14 characters" in nested.text
    assert by_section["6. CONTRACTORS"].page_start == 2
    assert not any("Internal" in c.text or "Page 1" in c.text for c in chunks)


def test_long_sections_overlap_and_tables_repeat_header(tmp_path):
    body = " ".join(f"Sentence number {i} is here." for i in range(80))
    table = "\n".join(["| Key | Value |", "|---|---|"] + [f"| item {i} | {'x' * 40} |" for i in range(30)])
    path = tmp_path / "long.md"
    path.write_text(f"## 1. Text\n\n{body}\n\n## 2. Table\n\n{table}\n")
    chunks = ing.chunk_document(path, "long.md")
    text = [c for c in chunks if c.section == "1. Text"]
    assert len(text) > 1
    assert text[0].text.split("\n")[-1] in text[1].text.split("\n")
    tables = [c for c in chunks if c.section == "2. Table"]
    assert len(tables) > 1 and all(c.text.startswith("| Key | Value |") for c in tables)
    assert all(len(c.text) <= ing.MAX_CHARS + 100 for c in chunks)
    assert chunks[0].role_access == ["admin"]  # no metadata: fail closed


def test_section_access_can_only_narrow(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("---\nrole_access: manager, admin\n---\n## A {access: employee, admin}\nText.\n")
    assert ing.chunk_document(path, "a.md")[0].role_access == ["admin"]
