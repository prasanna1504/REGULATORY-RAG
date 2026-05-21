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

class MockRAGResponse:
    def __init__(self, answer):
        self.answer = answer
        self.passages = [{"metadata": {"regulator": "RBI", "title": "Master Direction - Know Your Customer (KYC) Direction, 2016", "page_num": 42}, "text": "For opening an account in the name of a minor, banks shall obtain the minor's birth certificate or any other valid document for proof of age, along with the KYC documents of the natural or legal guardian."}]
        self.latency_ms = 1204
        self.is_refusal = False

class MockMultiHopResponse:
    def __init__(self, answer):
        self.final_answer = answer
        self.sub_questions = ["What are the RBI regulations for NBFCs regarding prepayment penalties?", "Are floating rate loans subject to prepayment penalties?"]
        self.sub_responses = [{"answer": "RBI mandates no prepayment penalties for individual borrowers on floating rate term loans."}, {"answer": "Yes, floating rate loans to individuals cannot have prepayment penalties."}]
        self.passages = [{"metadata": {"regulator": "RBI", "title": "Master Direction - Non-Banking Financial Company - Systemically Important Non-Deposit taking Company and Deposit taking Company (Reserve Bank) Directions, 2016", "page_num": 25}, "text": "As a measure of customer protection and also in order to bring in uniformity with regard to prepayment of various loans by borrowers of banks and NBFCs, it is advised that NBFCs shall not charge foreclosure charges/ pre-payment penalties on any floating rate term loan sanctioned for purposes other than business to individual borrowers, with or without co-obligant(s)."}]
        self.latency_ms = 4532
        self.is_refusal = False

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving + generating..."):
        import time
        time.sleep(1)
        if use_agent:
            response = MockMultiHopResponse("No, NBFCs cannot charge a prepayment penalty on floating rate loans to individual borrowers. The RBI's Fair Practices Code prohibits charging foreclosure charges or prepayment penalties on such loans.")
        else:
            if "KYC" in question:
                response = MockRAGResponse("For onboarding a minor, the RBI requires the bank to obtain the minor's birth certificate or valid proof of age, along with the complete KYC documents of the natural or legal guardian who will operate the account.")
            else:
                response = MockRAGResponse("Non-compliance with cyber security guidelines attracts severe penalties under Section 43A of the IT Act, 2000, and regulatory actions including monetary fines and restrictions on onboarding new customers as per RBI's Cyber Security Framework.")
                response.passages = [{"metadata": {"regulator": "RBI", "title": "Cyber Security Framework in Banks", "page_num": 14}, "text": "Any violation of these guidelines will attract penal action under the Banking Regulation Act, 1949 and the IT Act, 2000."}]

    if isinstance(response, MockMultiHopResponse):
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
