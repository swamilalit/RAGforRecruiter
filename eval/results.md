# Retrieval results

64 labeled queries over 320 chunks from 60 fictional resumes. Candidate-level metrics.

## All queries

| Retriever | Recall@5 | Recall@10 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|
| BM25 | 0.882 | 0.891 | 0.915 | 0.883 | 0.2 |
| Dense (bge-small) | 0.885 | 0.871 | 0.910 | 0.871 | 16.2 |
| Hybrid (RRF) | 0.899 | 0.927 | 0.935 | 0.912 | 13.8 |

## nDCG@10 by query type

| Query type | n | BM25 | Dense (bge-small) | Hybrid (RRF) |
|---|---|---|---|---|
| keyword | 21 | 0.986 | 0.967 | 0.985 |
| paraphrase | 13 | 0.501 | 0.632 | 0.672 |
| company | 12 | 1.000 | 0.973 | 1.000 |
| person | 15 | 1.000 | 1.000 | 1.000 |
| compound | 3 | 0.765 | 0.178 | 0.655 |
