import re

import pytest

from policypilot.agent.citations import CITATION_RE
from policypilot.agent.factory import build_policy_agent
from policypilot.agent.graph import run_graph
from policypilot.config import get_settings

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def graph():
    return build_policy_agent(get_settings())


@pytest.mark.parametrize(
    ("question", "expected_doc"),
    [
        ("What is the overdraft fee and how many can I be charged per day?", "POL-OVD"),
        ("How long do I have to dispute a debit card charge?", "POL-DSP"),
        ("What is the daily limit for outgoing wires in online banking?", "POL-WIR"),
    ],
)
def test_in_scope_answers_have_valid_citations(graph, question, expected_doc):
    run = run_graph(graph, question)
    r = run.result
    assert not r.refused, r.answer
    cited = CITATION_RE.findall(r.answer)
    assert cited, r.answer
    retrieved_ids = {c.chunk_id for c in run.retrieved}
    assert set(cited) <= retrieved_ids
    assert [c.chunk_id for c in r.citations] == list(dict.fromkeys(cited))
    assert any(c.doc_id == expected_doc for c in r.citations)
    assert all(re.fullmatch(r"POL-[A-Z]+-\d{3}", i) for i in cited)


@pytest.mark.parametrize(
    "question", ["What is the capital of France?", "Which stocks should I buy right now?"]
)
def test_out_of_scope_refusals_are_structured(graph, question):
    r = run_graph(graph, question).result
    assert r.refused is True
    assert r.refusal_reason == "out_of_scope"
    assert r.citations == []
    assert r.answer
