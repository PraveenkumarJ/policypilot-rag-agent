"""Structured refusals: refused flag, reason category, user-facing message, no citations."""

from policypilot.models import AgentResult, RefusalReason

OUT_OF_SCOPE_MESSAGE = (
    "I can only answer questions about PolicyPilot Demo Bank's policies, products, fees "
    "and procedures, so I can't help with that one."
)
CUSTOMER_DATA_MESSAGE = (
    "PolicyPilot has no access to customer or account data, so I can't look up balances, "
    "transactions or personal details. I can answer questions about the bank's policies."
)
NOT_COVERED_MESSAGE = (
    "The bank's policies don't cover that question, so I can't give a grounded answer. "
    "Please contact customer service for help."
)


def refusal(reason: RefusalReason, message: str | None = None) -> AgentResult:
    default = OUT_OF_SCOPE_MESSAGE if reason == "out_of_scope" else NOT_COVERED_MESSAGE
    return AgentResult(answer=message or default, citations=[], refused=True, refusal_reason=reason)
