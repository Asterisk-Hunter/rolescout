# RoleScout Evaluation Report

- Generated: `2026-12-29T17:22:55Z`
- Corpus size: **40** curated jobs
- Embedding model: `gemini-embedding-001`
- Agent mode: `gemini:gemini-2.5-flash`

## Retrieval Comparison (16 Golden Queries)

| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | p95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` | 0.661 | 0.874 | 0.969 | 0.833 | 18.7 ms |
| `vector` | 0.745 | 0.944 | 1.000 | 0.896 | 15.1 ms |
| `hybrid_rrf` | 0.749 | 0.948 | 1.000 | 0.909 | 15.6 ms |
| `hybrid_rerank` | 0.751 | 0.885 | 1.000 | 0.877 | 15.1 ms |

## Agent Evaluation

- Providers observed: `['gemini:gemini-2.5-flash']`
- Tool-call accuracy: **100.0%**
- Structured-output (Pydantic) pass rate: **100.0%**
- Citation groundedness: **100.0%**
- Memory persistence rate: **100.0%**
