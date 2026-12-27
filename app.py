"""Offline Streamlit console for the Airtel care desk."""

import json
from pathlib import Path

import streamlit as st

import rag
from contract import clean_for_prompt
from guards import guard
from mock_llm import FALLBACK, REFUSAL


ROOT = Path(__file__).resolve().parent
RAG_CHOICE_PATH = ROOT / "outputs" / "rag_choice.json"


@st.cache_resource
def load_rag():
    """Load the selected RAG configuration and build its chunk store once."""
    with RAG_CHOICE_PATH.open(encoding="utf-8") as handle:
        choice = json.load(handle)
    chunks = rag.chunk_articles(choice["strategy"])
    return choice, chunks


st.title("Airtel Care Assistant")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        choice, chunks = load_rag()
        cleaned_question = clean_for_prompt(question)
        answer = rag._answer(
            cleaned_question,
            chunks,
            choice["k"],
            choice["threshold"],
        )
        if answer == FALLBACK or answer == REFUSAL:
            outcome = answer
            st.error(outcome)
        else:
            outcome = answer
            st.success(outcome)

    st.session_state.history.append(
        {"question": question, "outcome": outcome}
    )

st.sidebar.markdown("### History")
st.sidebar.divider()
for entry in st.session_state.history:
    st.sidebar.markdown(
        f"**{entry['question']}** — {entry['outcome']}"
    )
