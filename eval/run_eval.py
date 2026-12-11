"""Retrieval benchmark: BM25 vs dense vs hybrid on the labeled query set.

    python eval/run_eval.py                      # writes eval/results.md and eval/results.json

Metrics are computed per candidate (a recruiter wants people, not chunks): the chunk ranking
is collapsed to distinct candidates, best chunk first.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

from ragrecruiter.ingest import chunk_resumes, load_dir
from ragrecruiter.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    SentenceTransformerEmbedder,
    rank_candidates,
)

ROOT = Path(__file__).resolve().parent.parent
K = 10


def recall_at(ranked: list[str], relevant: set[str], k: int) -> float:
    # Normalised by min(|relevant|, k) so a query with 20 relevant people can still score 1.0.
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def mrr(ranked: list[str], relevant: set[str]) -> float:
    return next((1 / i for i, c in enumerate(ranked, 1) if c in relevant), 0.0)


def ndcg_at(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def main() -> None:
    queries = [
        json.loads(line) for line in (ROOT / "eval" / "queries.jsonl").read_text().splitlines()
    ]
    chunks = chunk_resumes(load_dir(ROOT / "data" / "sample_resumes"))
    embedder = SentenceTransformerEmbedder(cache_dir=ROOT / ".cache")
    retrievers = {
        "BM25": BM25Retriever(chunks),
        "Dense (bge-small)": DenseRetriever(chunks, embedder),
        "Hybrid (RRF)": HybridRetriever(chunks, embedder, pool=60),
    }

    results: dict = {"n_queries": len(queries), "n_chunks": len(chunks), "k": K, "retrievers": {}}
    for name, r in retrievers.items():
        per_type: dict[str, list[dict]] = defaultdict(list)
        t0 = time.perf_counter()
        for q in queries:
            ranked = rank_candidates(r.search(q["query"], k=200), k=60)
            rel = set(q["relevant"])
            m = {
                "recall@5": recall_at(ranked, rel, 5),
                "recall@10": recall_at(ranked, rel, K),
                "mrr": mrr(ranked, rel),
                "ndcg@10": ndcg_at(ranked, rel, K),
            }
            per_type[q["type"]].append(m)
            per_type["all"].append(m)
        latency_ms = (time.perf_counter() - t0) * 1000 / len(queries)
        results["retrievers"][name] = {
            "latency_ms": round(latency_ms, 1),
            "by_type": {
                t: {key: round(sum(x[key] for x in ms) / len(ms), 3) for key in ms[0]}
                | {"n": len(ms)}
                for t, ms in per_type.items()
            },
        }

    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=2))

    lines = [
        f"# Retrieval results\n\n{len(queries)} labeled queries over {len(chunks)} chunks "
        f"from 60 fictional resumes. Candidate-level metrics.\n",
        "## All queries\n",
        "| Retriever | Recall@5 | Recall@10 | MRR | nDCG@10 | ms/query |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results["retrievers"].items():
        a = r["by_type"]["all"]
        lines.append(
            f"| {name} | {a['recall@5']:.3f} | {a['recall@10']:.3f} | {a['mrr']:.3f} | "
            f"{a['ndcg@10']:.3f} | {r['latency_ms']} |"
        )
    types = [t for t in results["retrievers"]["BM25"]["by_type"] if t != "all"]
    lines += [
        "\n## nDCG@10 by query type\n",
        "| Query type | n | " + " | ".join(results["retrievers"]) + " |",
        "|---|---|" + "---|" * len(results["retrievers"]),
    ]
    for t in types:
        n = results["retrievers"]["BM25"]["by_type"][t]["n"]
        row = " | ".join(
            f"{r['by_type'][t]['ndcg@10']:.3f}" for r in results["retrievers"].values()
        )
        lines.append(f"| {t} | {n} | {row} |")
    (ROOT / "eval" / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
