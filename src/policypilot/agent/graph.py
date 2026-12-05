"""The PolicyPilot LangGraph:

START -> guardrail -(out of scope)-> refuse -> END
             |(in scope)
             v
           agent <-> tools (search_policies, at most max_tool_calls)
             |(final draft)
             v
       validate_citations -(no valid citations)-> refuse -> END
             |
             v
            END
"""

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from policypilot.agent.citations import validate_citations
from policypilot.agent.guardrail import classify, refusal_message
from policypilot.agent.prompts import SYSTEM_PROMPT, TOOL_LIMIT_REACHED
from policypilot.agent.refusals import NOT_COVERED_MESSAGE
from policypilot.agent.search import Retriever, search_policies, search_policies_schema
from policypilot.models import AgentResult, Chunk, RefusalReason


def merge_retrieved(left: dict[str, Chunk], right: dict[str, Chunk]) -> dict[str, Chunk]:
    return {**left, **right}


class AgentState(TypedDict, total=False):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    retrieved: Annotated[dict[str, Chunk], merge_retrieved]
    tool_calls: Annotated[int, add]
    answer: str
    citations: list[Chunk]
    refused: bool
    refusal_reason: RefusalReason | None


class AgentRun(BaseModel):
    """A finished run: the API-facing result plus all evidence retrieved (for evaluation)."""

    result: AgentResult
    retrieved: list[Chunk]


def build_graph(
    chat_llm: BaseChatModel,
    guardrail_llm: Runnable,
    retriever: Retriever,
    *,
    relevance_threshold: float,
    max_tool_calls: int = 4,
):
    llm_with_tools = chat_llm.bind_tools([search_policies_schema])
    system = SystemMessage(SYSTEM_PROMPT.format(max_tool_calls=max_tool_calls))

    def guardrail(state: AgentState) -> dict[str, Any]:
        decision = classify(state["question"], guardrail_llm)
        if decision.in_scope:
            return {"refused": False}
        return {
            "refused": True,
            "refusal_reason": "out_of_scope",
            "answer": refusal_message(decision),
        }

    def agent(state: AgentState) -> dict[str, Any]:
        messages = [system, *state["messages"]]
        if state.get("tool_calls", 0) >= max_tool_calls:
            response = chat_llm.invoke([*messages, HumanMessage(TOOL_LIMIT_REACHED)])
        else:
            response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def tools(state: AgentState) -> dict[str, Any]:
        last: AIMessage = state["messages"][-1]
        remaining = max_tool_calls - state.get("tool_calls", 0)
        messages, retrieved, used = [], {}, 0
        for call in last.tool_calls:
            if call["name"] != "search_policies":
                content = f"Unknown tool {call['name']!r}."
            elif used >= remaining:
                content = "Search limit reached; no search was run."
            else:
                content, chunks = search_policies(
                    str(call["args"].get("query", "")), retriever, relevance_threshold
                )
                retrieved.update({c.chunk_id: c for c in chunks})
                used += 1
            messages.append(ToolMessage(content, tool_call_id=call["id"], name=call["name"]))
        return {"messages": messages, "retrieved": retrieved, "tool_calls": used}

    def validate(state: AgentState) -> dict[str, Any]:
        validated = validate_citations(state["messages"][-1].text, state.get("retrieved", {}))
        if not validated.citations:
            return {"refused": True, "refusal_reason": "not_covered", "answer": NOT_COVERED_MESSAGE}
        return {"answer": validated.answer, "citations": validated.citations, "refused": False}

    def refuse(state: AgentState) -> dict[str, Any]:
        return {"refused": True, "citations": []}

    def after_guardrail(state: AgentState) -> Literal["agent", "refuse"]:
        return "refuse" if state.get("refused") else "agent"

    def after_agent(state: AgentState) -> Literal["tools", "validate_citations"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "validate_citations"

    def after_validate(state: AgentState) -> Literal["refuse", "__end__"]:
        return "refuse" if state.get("refused") else END

    graph = StateGraph(AgentState)
    graph.add_node("guardrail", guardrail)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("validate_citations", validate)
    graph.add_node("refuse", refuse)
    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", after_guardrail)
    graph.add_conditional_edges("agent", after_agent)
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("validate_citations", after_validate)
    graph.add_edge("refuse", END)
    return graph.compile()


def run_graph(graph, question: str, config: RunnableConfig | None = None) -> AgentRun:
    state = graph.invoke(
        {"question": question, "messages": [HumanMessage(question)], "tool_calls": 0},
        config={"run_name": "policypilot", **(config or {})},
    )
    result = AgentResult(
        answer=state["answer"],
        citations=state.get("citations", []),
        refused=state.get("refused", False),
        refusal_reason=state.get("refusal_reason"),
    )
    return AgentRun(result=result, retrieved=list(state.get("retrieved", {}).values()))
