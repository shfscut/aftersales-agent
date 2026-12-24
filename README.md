# Nimbo 售后客服 Agent

> Nimbo 是虚构品牌，说明书、订单等数据全部为本项目自行编写。

基于 LangGraph 的耳机售后客服 Agent：产品问答（RAG）、售后诊断（工具调用 / MCP）、退货人工审批（interrupt）、长期记忆。设计见 [`docs/design.md`](docs/design.md)，评测见 [`evals/README.md`](evals/README.md)。

## 进度

- [x] M1 RAG：PDF 解析（PyMuPDF）→ 按章节分块 → BM25 + 向量 RRF 融合 → rerank → 阈值闸门 → 带引用回答 / 拒答转人工；golden 57 题评测
- [ ] M2 售后 Agent + MCP 工具
- [ ] M3 退货人工审批 + worker
- [ ] M4 长期记忆 + 上下文摘要
- [ ] M5 页面、演示

## 当前评测（57 题）

| 指标 | 数值 |
|---|---|
| 检索 hit@1 / hit@4 / MRR | 0.83 / 0.96 / 0.936 |
| 端到端正确率（3 次） | 0.91–0.96 |
| 误拒率（3 次） | 0.02–0.04 |
| 无答案题拒答率（3 次） | 1.00 |

## 本地运行

```bash
cp .env.example .env       # 填模型 key 和硅基流动 key
make up                    # Postgres(pgvector) + Redis
uv sync
make ingest                # 导入说明书
make test                  # 单元测试（假模型，不花钱）
make test-real             # 真实链路测试
make eval-full             # 评测
```
