# RoleScout Evaluation Report

- Generated: `2026-12-29T15:58:06Z`
- Corpus size: **40** curated jobs
- Embedding model: `local-hash-semantic-768`
- Agent mode: `offline-deterministic`

## Retrieval Comparison (16 Golden Queries)

| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | p95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` | 0.661 | 0.874 | 0.969 | 0.833 | 13.6 ms |
| `vector` | 0.710 | 0.882 | 0.938 | 0.830 | 14.6 ms |
| `hybrid_rrf` | 0.705 | 0.915 | 0.938 | 0.866 | 13.5 ms |
| `hybrid_rerank` | 0.767 | 0.923 | 1.000 | 0.886 | 15.1 ms |

## Agent Evaluation

- Tool-call accuracy: **100.0%**
- Structured-output (Pydantic) pass rate: **100.0%**
- Citation groundedness: **100.0%**
- Memory persistence rate: **100.0%**
