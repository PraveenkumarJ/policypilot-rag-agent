from langchain_core.messages import AIMessage, ToolMessage

from policypilot.agent.graph import build_graph, run_graph
from policypilot.agent.prompts import TOOL_LIMIT_REACHED
from policypilot.agent.refusals import CUSTOMER_DATA_MESSAGE, NOT_COVERED_MESSAGE
from policypilot.models import ScoredChunk
from tests.fakes import StubRetriever, chunk, guardrail_returning, scripted, tool_call

OVD = chunk("POL-OVD-002", "The overdraft fee is $29 per item.")


def _graph(llm, retriever=None, in_scope=True, category="bank_policy", max_tool_calls=4):
    retriever = retriever or StubRetriever([ScoredChunk(chunk=OVD, score=6.0)])
    return build_graph(
        llm,
        guardrail_returning(in_scope, category),
        retriever,
        relevance_threshold=-5.0,
        max_tool_calls=max_tool_calls,
    )


def test_in_scope_question_answered_with_citations():
    llm = scripted(tool_call("overdraft fee"), AIMessage("The fee is $29 [POL-OVD-002]."))
    retriever = StubRetriever([ScoredChunk(chunk=OVD, score=6.0)])
    run = run_graph(_graph(llm, retriever), "What is the overdraft fee?")
    assert retriever.queries == ["overdraft fee"]
    assert run.result.refused is False and run.result.refusal_reason is None
    assert run.result.answer == "The fee is $29 [POL-OVD-002]."
    assert run.result.citations == [OVD]
    assert run.retrieved == [OVD]
    # The model saw the tool result with the chunk ID before answering.
    tool_msgs = [m for m in llm.calls[1] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].content.startswith("[POL-OVD-002]")


def test_out_of_scope_refused_without_calling_agent():
    llm = scripted()
    run = run_graph(_graph(llm, in_scope=False, category="general_knowledge"), "Capital of France?")
    assert run.result.refused is True and run.result.refusal_reason == "out_of_scope"
    assert run.result.citations == []
    assert llm.calls == []


def test_customer_data_gets_dedicated_message():
    run = run_graph(_graph(scripted(), in_scope=False, category="customer_data"), "Bob's balance?")
    assert run.result.answer == CUSTOMER_DATA_MESSAGE
    assert run.result.refusal_reason == "out_of_scope"


def test_tool_limit_forces_final_answer_then_refuses_when_uncited():
    llm = scripted(
        tool_call("a", "c1"),
        tool_call("b", "c2"),
        AIMessage("The policies do not cover this question."),
    )
    retriever = StubRetriever([ScoredChunk(chunk=OVD, score=-9.0)])  # always below threshold
    run = run_graph(_graph(llm, retriever, max_tool_calls=2), "What are mortgage rates?")
    assert retriever.queries == ["a", "b"]
    assert TOOL_LIMIT_REACHED in llm.calls[-1][-1].content  # third call ran without tools
    assert run.result.refused is True and run.result.refusal_reason == "not_covered"
    assert run.result.answer == NOT_COVERED_MESSAGE
    assert run.result.citations == []


def test_parallel_tool_calls_beyond_limit_are_not_executed():
    many = AIMessage(
        "",
        tool_calls=[
            {"name": "search_policies", "args": {"query": q}, "id": q} for q in ("a", "b", "c")
        ],
    )
    retriever = StubRetriever([ScoredChunk(chunk=OVD, score=6.0)])
    llm = scripted(many, AIMessage("Fee is $29 [POL-OVD-002]."))
    run = run_graph(_graph(llm, retriever, max_tool_calls=2), "q")
    assert retriever.queries == ["a", "b"]
    assert run.result.refused is False


def test_hallucinated_citation_only_draft_is_refused():
    llm = scripted(tool_call("overdraft"), AIMessage("The fee is $35 [POL-OVD-009]."))
    run = run_graph(_graph(llm), "What is the overdraft fee?")
    assert run.result.refused is True and run.result.refusal_reason == "not_covered"
    assert run.result.citations == []


def test_hallucinated_citation_removed_from_mixed_draft():
    llm = scripted(
        tool_call("overdraft"), AIMessage("Fee is $29 [POL-OVD-002]. Cap is $87 [POL-OVD-009].")
    )
    run = run_graph(_graph(llm), "q")
    assert run.result.answer == "Fee is $29 [POL-OVD-002]. Cap is $87."
    assert [c.chunk_id for c in run.result.citations] == ["POL-OVD-002"]
