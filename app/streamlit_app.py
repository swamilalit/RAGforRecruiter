"""Streamlit UI: upload resumes (or use the 60 samples), ask questions, see cited answers.

streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from ragrecruiter.answer import answer
from ragrecruiter.ingest import chunk_resumes, load_dir
from ragrecruiter.retrieval import HybridRetriever, SentenceTransformerEmbedder, diversify

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="RAG for Recruiters", layout="wide")


@st.cache_resource
def embedder():
    return SentenceTransformerEmbedder(cache_dir=ROOT / ".cache")


@st.cache_resource
def build_index(folder: str):
    chunks = chunk_resumes(load_dir(Path(folder)))
    return HybridRetriever(chunks, embedder()), len({c.candidate_id for c in chunks})


st.title("Chat with your candidates' resumes")
with st.sidebar:
    uploads = st.file_uploader(
        "Upload resumes (PDF, MD, TXT)", type=["pdf", "md", "txt"], accept_multiple_files=True
    )
    k = st.slider("Resume excerpts sent to the model", 4, 16, 8)
    if uploads:
        tmp = Path(tempfile.mkdtemp())
        for f in uploads:
            (tmp / f.name).write_bytes(f.getvalue())
        folder = str(tmp)
    else:
        folder = str(ROOT / "data" / "sample_resumes")
        st.caption("Using 60 fictional sample resumes.")

retriever, n = build_index(folder)
st.caption(f"{n} candidates indexed")

if "history" not in st.session_state:
    st.session_state.history = []
for role, text in st.session_state.history:
    st.chat_message(role).markdown(text)

if question := st.chat_input("e.g. Who has led a team and deployed models on Kubernetes?"):
    st.chat_message("user").markdown(question)
    hits = diversify(retriever.search(question, k=k * 3), k=k)
    with st.chat_message("assistant"), st.spinner("Reading resumes..."):
        result = answer(question, hits)
        st.markdown(result.text)
        if result.citations:
            with st.expander(f"{len(result.citations)} sources"):
                for c in result.citations:
                    st.markdown(f"**{c.candidate}** / {c.section}  \n> {c.quote}")
    st.session_state.history += [("user", question), ("assistant", result.text)]
