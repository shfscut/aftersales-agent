## 检索

| 表 | 方式 | hit@1 | hit@4 | hit@10 | MRR | p50 ms | hit@4 未命中 |
|---|---|---|---|---|---|---|---|
| manual_chunks_raw | vector | 0.55 | 0.85 | 0.98 | 0.724 | 4 | rag-09, rag-10, rag-11, rag-24, rag-32, rag-45, rag-47 |
| manual_chunks_raw | bm25 | 0.53 | 0.85 | 0.98 | 0.722 | 0 | rag-01, rag-13, rag-18, rag-26, rag-31, rag-32, rag-45 |
| manual_chunks_raw | hybrid | 0.55 | 0.96 | 0.98 | 0.776 | 3 | rag-32, rag-45 |
| manual_chunks_raw | hybrid_rerank | 0.72 | 0.96 | 0.96 | 0.837 | 330 | rag-28, rag-45 |
| manual_chunks | vector | 0.79 | 0.96 | 1.00 | 0.903 | 8 | rag-32, rag-45 |
| manual_chunks | bm25 | 0.62 | 0.89 | 0.98 | 0.776 | 0 | rag-01, rag-13, rag-18, rag-22, rag-45 |
| manual_chunks | hybrid | 0.68 | 0.96 | 0.98 | 0.854 | 7 | rag-01, rag-45 |
| manual_chunks | hybrid_rerank | 0.85 | 0.98 | 0.98 | 0.936 | 325 | rag-45 |
