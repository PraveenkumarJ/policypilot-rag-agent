"""Streamlit chat UI over the PolicyPilot API. Run with `make ui` or `make up`."""

import streamlit as st

from policypilot.config import get_settings
from policypilot.ui.client import ApiError, ask

SYNTHETIC_NOTICE = (
    "**Demo only.** Answers come from synthetic policies for the fictional PolicyPilot Demo "
    "Bank. They are not real banking advice."
)

st.set_page_config(page_title="PolicyPilot", page_icon="📘")
st.title("PolicyPilot")
st.caption(
    "Ask about PolicyPilot Demo Bank's policies. Every answer cites the policy text it used."
)
st.info(SYNTHETIC_NOTICE)

if "messages" not in st.session_state:
    st.session_state.messages = []


def render(message: dict) -> None:
    with st.chat_message(message["role"]):
        kind = message.get("kind", "text")
        if kind == "refusal":
            st.warning(message["content"])
        elif kind == "error":
            st.error(message["content"])
        else:
            st.markdown(message["content"])
        for c in message.get("citations", []):
            with st.expander(f"{c['chunk_id']} · {c['doc_title']}"):
                st.markdown(f"**{c['section']}**")
                st.markdown(c["text"])


for message in st.session_state.messages:
    render(message)

if question := st.chat_input("Ask a policy question, e.g. What is the overdraft fee?"):
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    render(user_message)
    with st.spinner("Searching the policies..."):
        try:
            data = ask(get_settings().api_url, question)
            reply = {
                "role": "assistant",
                "kind": "refusal" if data["refused"] else "answer",
                "content": data["answer"],
                "citations": [] if data["refused"] else data["citations"],
            }
        except ApiError as exc:
            reply = {"role": "assistant", "kind": "error", "content": str(exc)}
    st.session_state.messages.append(reply)
    render(reply)
