"""Builds the real graph (OpenAI models + hybrid retriever) from settings."""

from langchain_openai import ChatOpenAI

from policypilot.agent.graph import build_graph
from policypilot.agent.guardrail import make_guardrail_llm
from policypilot.config import Settings
from policypilot.retrieval.hybrid import HybridRetriever


def build_policy_agent(settings: Settings, retriever: HybridRetriever | None = None):
    retriever = retriever or HybridRetriever.from_settings(settings)
    chat = ChatOpenAI(model=settings.chat_model, temperature=0, api_key=settings.openai_api_key)
    guard = ChatOpenAI(
        model=settings.guardrail_model, temperature=0, api_key=settings.openai_api_key
    )
    return build_graph(
        chat,
        make_guardrail_llm(guard),
        retriever,
        relevance_threshold=settings.relevance_threshold,
        max_tool_calls=settings.max_tool_calls,
    )
