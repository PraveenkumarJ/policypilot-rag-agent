"""Test doubles: a scripted chat model, a stub retriever, and a fixed guardrail."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from policypilot.agent.guardrail import GuardrailDecision
from policypilot.models import Chunk, ScoredChunk


class ScriptedChatModel(GenericFakeChatModel):
    """Returns scripted messages in order and records every prompt it receives."""

    calls: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.calls.append(messages)
        return super()._generate(messages, *args, **kwargs)


def scripted(*messages: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(messages), calls=[])


def tool_call(query: str, call_id: str = "c1") -> AIMessage:
    return AIMessage(
        "", tool_calls=[{"name": "search_policies", "args": {"query": query}, "id": call_id}]
    )


def chunk(cid: str, text: str = "text") -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id=cid.rsplit("-", 1)[0], doc_title="Title", section="Sec", text=text
    )


class StubRetriever:
    def __init__(self, results: list[ScoredChunk]):
        self.results, self.queries = results, []

    def search(self, query: str) -> list[ScoredChunk]:
        self.queries.append(query)
        return self.results


def guardrail_returning(in_scope: bool, category: str = "bank_policy"):
    return RunnableLambda(
        lambda _: GuardrailDecision(in_scope=in_scope, category=category, reason="test")
    )
