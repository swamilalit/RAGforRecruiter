from types import SimpleNamespace

import numpy as np

from ragrecruiter.answer import answer, build_documents
from ragrecruiter.ingest import Resume, chunk_resumes, guess_name, split_sections, window
from ragrecruiter.retrieval import (
    BM25Retriever,
    Hit,
    HybridRetriever,
    diversify,
    rank_candidates,
    reciprocal_rank_fusion,
)

RESUME_A = """# Jane Roe
Data Scientist

## Experience
- Deployed models on Kubernetes.

## Skills
Python, Kubernetes

## Education
M.Sc. Statistics, Eastvale Institute of Technology
"""
RESUME_B = """# John Poe
Analyst

## Skills
Tableau, SQL
"""


class FakeEmbedder:
    """Bag-of-letters vectors: deterministic and fast, enough to exercise the dense path."""

    def encode(self, texts, *, is_query=False):
        out = np.zeros((len(texts), 26), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    out[i, ord(ch) - 97] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _chunks():
    resumes = [
        Resume("a", guess_name(RESUME_A, "a"), RESUME_A, sections=split_sections(RESUME_A)),
        Resume("b", guess_name(RESUME_B, "b"), RESUME_B, sections=split_sections(RESUME_B)),
    ]
    return chunk_resumes(resumes)


def test_sections_and_name():
    secs = dict(split_sections(RESUME_A))
    assert guess_name(RESUME_A, "x") == "Jane Roe"
    assert set(secs) == {"Header", "Experience", "Skills", "Education"}
    assert "Kubernetes" in secs["Skills"]


def test_window_respects_limit():
    text = "\n".join(f"line {i} " + "x" * 40 for i in range(50))
    pieces = window(text, max_chars=300, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 300 + 60 for p in pieces)


def test_chunks_carry_candidate_and_section():
    chunks = _chunks()
    assert {c.candidate_id for c in chunks} == {"a", "b"}
    assert all(c.text.startswith(c.candidate_name) for c in chunks)


def test_bm25_finds_keyword():
    hits = BM25Retriever(_chunks()).search("Who knows Tableau?", k=3)
    assert hits[0].chunk.candidate_id == "b"


def test_rrf_rewards_agreement():
    c = _chunks()
    r1 = [Hit(c[0], 1.0), Hit(c[1], 0.5)]
    r2 = [Hit(c[0], 1.0), Hit(c[2], 0.5)]
    fused = reciprocal_rank_fusion([r1, r2])
    assert fused[0].chunk.chunk_id == c[0].chunk_id


def test_hybrid_and_candidate_ranking():
    hits = HybridRetriever(_chunks(), FakeEmbedder()).search("Kubernetes", k=10)
    assert rank_candidates(hits, k=2)[0] == "a"
    assert len(diversify(hits, k=10, per_candidate=1)) == 2


def test_answer_maps_citations_to_candidates():
    hits = [Hit(c, 1.0) for c in _chunks()[:2]]
    citation = SimpleNamespace(document_index=1, cited_text="Deployed models on Kubernetes.")
    fake_response = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        content=[
            SimpleNamespace(type="text", text="Jane Roe has used Kubernetes.", citations=[citation])
        ],
    )
    calls = {}

    class FakeClient:
        class beta:  # noqa: N801
            class messages:  # noqa: N801
                @staticmethod
                def create(**kwargs):
                    calls.update(kwargs)
                    return fake_response

    result = answer("Who knows Kubernetes?", hits, client=FakeClient())
    assert result.text == "Jane Roe has used Kubernetes."
    assert result.citations[0].candidate == hits[1].chunk.candidate_name
    docs = calls["messages"][0]["content"][:-1]
    assert docs == build_documents(hits)
    assert all(d["citations"] == {"enabled": True} for d in docs)


def test_answer_handles_refusal_and_empty():
    hits = [Hit(c, 1.0) for c in _chunks()[:1]]

    class Refuser:
        class beta:  # noqa: N801
            class messages:  # noqa: N801
                @staticmethod
                def create(**kwargs):
                    return SimpleNamespace(stop_reason="refusal", model="m", content=[])

    assert answer("q", hits, client=Refuser()).refused
    assert "No resumes matched" in answer("q", [], client=Refuser()).text
