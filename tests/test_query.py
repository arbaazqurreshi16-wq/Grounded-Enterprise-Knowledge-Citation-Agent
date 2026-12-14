import pytest

from knowledge_agent import generate
from knowledge_agent.ingest import ingest
from knowledge_agent.query import split_question, topic_terms


def test_compound_questions_are_split():
    assert split_question("How often are access reviews done, and when do contractor accounts expire?") == [
        "How often are access reviews done", "when do contractor accounts expire"]


@pytest.mark.parametrize("query", [
    "What are the rules for travel and expenses?",           # one question
    "When do contractor accounts expire and can they renew?",  # pronoun would lose its referent
])
def test_single_or_dependent_questions_are_not_split(query):
    assert split_question(query) == [query]


def test_framing_words_are_not_topic_words():
    assert topic_terms("What is the minimum password length?") == {"password"}


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("q") / "index.db"
    ingest(db_path=path)
    return path


def test_every_part_is_answered_and_cited(db):
    result = generate.answer("How quickly must a lost device be reported, and can personal "
                             "devices access email?", "employee", db)
    assert {c.source for c in result.citations} >= {"ops_incident_response_sop.md",
                                                    "it_access_control_policy.pdf"}


def test_one_unsupported_part_abstains(db):
    result = generate.answer("What is the maternity leave entitlement, and what is the "
                             "pet insurance limit?", "employee", db)
    assert result.abstained and "pet" in result.answer


def test_missing_topic_word_abstains(db):
    assert generate.answer("What is the daily meal allowance for travel to Mars?", "employee", db).abstained
