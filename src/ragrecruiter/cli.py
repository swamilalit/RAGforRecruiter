"""Command line.

ragrecruiter ask "Who has led a team and knows Kubernetes?" --resumes data/sample_resumes
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .ingest import chunk_resumes, load_dir
from .retrieval import HybridRetriever, SentenceTransformerEmbedder, diversify


def main() -> None:
    p = argparse.ArgumentParser(prog="ragrecruiter")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="Ask a question about a folder of resumes")
    ask.add_argument("question")
    ask.add_argument("--resumes", type=Path, default=Path("data/sample_resumes"))
    ask.add_argument("--k", type=int, default=8, help="chunks sent to the model")
    ask.add_argument("--retrieve-only", action="store_true", help="skip the LLM call")
    args = p.parse_args()

    chunks = chunk_resumes(load_dir(args.resumes))
    retriever = HybridRetriever(chunks, SentenceTransformerEmbedder(cache_dir=Path(".cache")))
    hits = diversify(retriever.search(args.question, k=args.k * 3), k=args.k)

    if args.retrieve_only:
        for h in hits:
            print(f"{h.score:.4f}  {h.chunk.candidate_name:<22} {h.chunk.section}")
        return

    from .answer import answer

    result = answer(args.question, hits)
    print(result.text)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f'  - {c.candidate} / {c.section}: "{c.quote[:120]}"')


if __name__ == "__main__":
    main()
