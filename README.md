# RAGforRecruiter

**Ask questions across a pile of resumes and get answers that cite the exact resume lines they came from.** Hybrid retrieval (BM25 + `bge-small` embeddings, fused with Reciprocal Rank Fusion) finds the right candidates; Claude writes the answer from those excerpts only.

[![CI](https://github.com/swamilalit/RAGforRecruiter/actions/workflows/ci.yml/badge.svg)](https://github.com/swamilalit/RAGforRecruiter/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Results

Retrieval measured on 64 labeled questions over 60 resumes ([`eval/results.md`](eval/results.md), reproduce with `python eval/run_eval.py`). Metrics are per candidate, because a recruiter wants people, not text chunks.

| Retriever | Recall@10 | MRR | nDCG@10 | ms / query (M1 CPU) |
|---|---|---|---|---|
| BM25 only | 0.891 | 0.915 | 0.883 | 0.2 |
| Dense only (bge-small-en-v1.5) | 0.871 | 0.910 | 0.871 | 16 |
| **Hybrid (RRF)** | **0.927** | **0.935** | **0.912** | 14 |

Where the hybrid earns its keep, by question type (nDCG@10):

| Question type | n | BM25 | Dense | Hybrid |
|---|---|---|---|---|
| Exact keyword ("Who knows PySpark?") | 21 | 0.986 | 0.967 | 0.985 |
| **Paraphrase** ("container orchestration" for Kubernetes) | 13 | 0.501 | 0.632 | **0.672** |
| Company ("Who worked at Bluepeak Bank?") | 12 | 1.000 | 0.973 | 1.000 |
| One person ("Where did Kenji Nair study?") | 15 | 1.000 | 1.000 | 1.000 |
| Compound ("led a team *and* used PyTorch") | 3 | 0.765 | 0.178 | 0.655 |

Takeaways: keyword search is already near perfect for exact terms, and the hybrid lifts nDCG on paraphrased questions from 0.501 to 0.672 (+34%), which is how hiring managers actually write. Compound questions are the open weakness (see [Limitations](#limitations)).

## How it works

```mermaid
flowchart LR
    A[Resumes<br/>PDF / MD / TXT] --> B[Section-aware chunker<br/>name + section on every chunk]
    B --> C[BM25 index]
    B --> D[bge-small embeddings]
    Q[Recruiter question] --> C & D
    C --> E[Reciprocal Rank Fusion]
    D --> E
    E --> F[Diversify<br/>max 2 chunks per candidate]
    F --> G[Claude<br/>one cited document per chunk]
    G --> H[Answer + citations<br/>candidate / section / quote]
```

| Step | Choice | Why |
|---|---|---|
| Chunking | Split on resume sections (Experience, Skills, Education...), cap 900 chars, prefix each chunk with `Name \| Section` | Keeps facts with their owner; a skills line alone doesn't say whose skills they are |
| Retrieval | BM25 + dense, fused with RRF (k=60) | No score calibration needed between the two; measured best above |
| Context | At most 2 chunks per candidate, 8 total | One long resume can't crowd out everyone else |
| Generation | Each chunk is a `document` block with citations enabled | Every sentence links back to resume text, so a recruiter can verify it in a click |
| Guardrails | System prompt refuses to infer or rank on age, gender, ethnicity, religion, health or nationality | Screening on protected attributes is unlawful in most places |

## Quickstart

```bash
git clone https://github.com/swamilalit/RAGforRecruiter.git && cd RAGforRecruiter
uv venv && uv pip install -e ".[app,dev]"        # or: python -m venv .venv && pip install -e ".[app,dev]"

# Retrieval only, no API key needed
ragrecruiter ask "Who has done container orchestration?" --retrieve-only

# Full answers with citations (needs Anthropic credentials)
export ANTHROPIC_API_KEY=...                      # or: ant auth login
ragrecruiter ask "Who has led a team and knows Kubernetes?"
streamlit run app/streamlit_app.py                # upload your own resumes in the sidebar
```

Docker (CI builds this image, checks the app's health endpoint and a retrieval query, and publishes it to GHCR):

```bash
docker build -t ragrecruiter .
docker run -p 8501:8501 -e ANTHROPIC_API_KEY ragrecruiter     # http://localhost:8501
```

Reproduce the benchmark and tests:

```bash
python scripts/make_sample_data.py   # regenerates the 60 resumes + 64 labeled questions (seeded)
python eval/run_eval.py
pytest -q && ruff check .
```

## Project layout

```
src/ragrecruiter/
  ingest.py      load PDF/MD/TXT, split into sections, chunk
  retrieval.py   BM25, dense, hybrid (RRF), candidate ranking, diversification
  answer.py      Claude call with cited documents, refusal handling
  cli.py         `ragrecruiter ask ...`
app/streamlit_app.py   chat UI with uploads and a sources panel
eval/                  labeled queries, benchmark script, results
scripts/make_sample_data.py   seeded generator for fictional resumes + ground truth
tests/                 unit tests (mocked LLM client, no network)
```

## Data

The 60 resumes in `data/sample_resumes/` are **fictional**: names, companies and universities are generated from a fixed seed. That is deliberate: the generator knows every fact it wrote, so each benchmark question has an exact answer key, and no real person's data is in the repo. Drop real resumes into the app's upload box to use it for actual screening.

## Limitations

- **Compound questions** ("led a team *and* used PyTorch") need both facts from different chunks of the same resume. Chunk-level retrieval can't intersect them; a next step is query decomposition (one retrieval per condition, intersect candidates) or candidate-level aggregation.
- The benchmark measures retrieval. Answer quality (faithfulness to the cited text) is enforced by citations but not yet scored automatically.
- The index is in memory and rebuilt on start (60 resumes index in 0.5 s on an M1 CPU). For thousands of resumes, swap in a vector database behind the same `search()` interface.

## License

MIT. Built by [Lalit Swami](https://swamilalit.github.io) · [LinkedIn](https://www.linkedin.com/in/lalit-swami/)
