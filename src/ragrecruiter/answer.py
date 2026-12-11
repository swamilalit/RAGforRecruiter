"""Answer a recruiter's question from retrieved resume chunks, with citations.

Every retrieved chunk is sent as its own `document` block with citations enabled, so each
sentence in the answer carries the exact resume text it came from. The system prompt tells
Claude to answer only from those documents and to say when they don't contain the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from .retrieval import Hit

MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You help a recruiter screen candidates. You are given excerpts from \
candidates' resumes as documents; each document title names the candidate and the section.

Rules:
- Use only the documents. If they don't answer the question, say so plainly and suggest \
what to search for instead.
- Name candidates explicitly and compare them when the question asks who fits best.
- Never infer age, gender, ethnicity, religion, marital status, health or nationality, and \
don't rank people on them. If asked, decline that part and answer the job-related part.
- Be brief: a short paragraph or a few bullets."""


@dataclass
class Citation:
    candidate: str
    section: str
    quote: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    model: str = MODEL


def build_documents(hits: list[Hit]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": h.chunk.text},
            "title": f"{h.chunk.candidate_name} / {h.chunk.section}",
            "citations": {"enabled": True},
        }
        for h in hits
    ]


def answer(
    question: str,
    hits: list[Hit],
    client: anthropic.Anthropic | None = None,
    effort: str = "medium",
) -> Answer:
    if not hits:
        return Answer("No resumes matched that question. Try different keywords.")
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={"effort": effort},
        # If a safety classifier declines the request, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[
            {
                "role": "user",
                "content": [*build_documents(hits), {"type": "text", "text": question}],
            }
        ],
    )
    if response.stop_reason == "refusal":
        return Answer(
            "The model declined to answer this question.", refused=True, model=response.model
        )

    parts: list[str] = []
    citations: list[Citation] = []
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for c in getattr(block, "citations", None) or []:
            hit = hits[c.document_index]
            citations.append(
                Citation(hit.chunk.candidate_name, hit.chunk.section, c.cited_text.strip())
            )
    return Answer("".join(parts).strip(), citations, model=response.model)
