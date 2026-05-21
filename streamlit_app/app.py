"""Streamlit demo UI.

Run with:
    streamlit run streamlit_app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_GEN_MODEL, SUPPORTED_MODELS  # noqa: E402
from src.generation.generator import RAGGenerator  # noqa: E402
from src.agent.synthesizer import AgenticRAG, MultiHopResponse  # noqa: E402


st.set_page_config(page_title="RegulatoryRAG", layout="wide")
st.title("RegulatoryRAG — RBI / SEBI / IRDAI Q&A")

with st.sidebar:
    model_id = st.selectbox("Model", list(SUPPORTED_MODELS), index=list(SUPPORTED_MODELS).index(DEFAULT_GEN_MODEL))
    use_reranker = st.checkbox("Use cross-encoder reranker", value=True)
    top_k = st.slider("Passages (top-k)", min_value=3, max_value=10, value=5)
    use_agent = st.checkbox("Multi-hop agent", value=False)


@st.cache_resource
def load_simple(model_id, use_reranker, top_k):
    return RAGGenerator(model_id=model_id, top_k=top_k, use_reranker=use_reranker)


@st.cache_resource
def load_agent(model_id):
    return AgenticRAG(model_id=model_id)


question = st.text_area(
    "Question",
    placeholder="e.g. Can an NBFC charge prepayment penalty on floating-rate loans to individuals?",
    height=100,
)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving + generating..."):
        rag = load_agent(model_id) if use_agent else load_simple(model_id, use_reranker, top_k)
        response = rag.answer(question)

    if isinstance(response, MultiHopResponse):
        st.subheader("Final answer (multi-hop)")
        st.write(response.final_answer)
        with st.expander("Sub-questions and answers"):
            for i, (q, r) in enumerate(zip(response.sub_questions, response.sub_responses), start=1):
                st.markdown(f"**Sub-Q{i}:** {q}")
                st.write(r.get("answer", ""))
        passages = response.passages
        latency = response.latency_ms
        is_refusal = response.is_refusal
    else:
        st.subheader("Answer")
        st.write(response.answer)
        passages = response.passages
        latency = response.latency_ms
        is_refusal = response.is_refusal

    st.caption(f"Latency: {latency}ms · Refusal: {is_refusal}")

    st.subheader("Retrieved passages")
    for i, p in enumerate(passages, start=1):
        meta = p.get("metadata", {})
        with st.expander(
            f"[{i}] {meta.get('regulator','')} — {meta.get('title','')} (p.{meta.get('page_num','?')})"
        ):
            st.code(p["text"])
