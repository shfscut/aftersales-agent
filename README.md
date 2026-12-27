# Nimbo 售后客服 Agent

> Nimbo 是虚构品牌，说明书、订单等数据全部为本项目自行编写。

基于 LangGraph 的耳机售后客服 Agent：产品问答（RAG）、售后诊断（工具调用 / MCP）、退货人工审批（interrupt）、长期记忆。设计见 [`docs/design.md`](docs/design.md)，评测见 [`evals/README.md`](evals/README.md)。

## 进度

- [x] M1 RAG：PDF 解析（PyMuPDF）→ 按章节分块 → BM25 + 向量 RRF 融合 → rerank → 阈值闸门 → 带引用回答 / 拒答转人工；golden 57 题评测
- [x] M2 售后 Agent + MCP：router（规则 + 便宜模型）→ RAG 子图 / `create_agent` 售后 agent（强模型 + FastMCP 业务工具 + 说明书检索）；middleware 写槽位、工具超时代码兜底转人工；6 道轨迹题 + 路由评测
- [ ] M3 退货人工审批 + worker
- [ ] M4 长期记忆 + 上下文摘要
- [ ] M5 页面、演示

## 当前评测

产品问答（57 题）：

| 指标 | 数值 |
|---|---|
| 检索 hit@1 / hit@4 / MRR | 0.83 / 0.96 / 0.936 |
| 端到端正确率（3 次） | 0.91–0.96 |
| 误拒率（3 次） | 0.02–0.04 |
| 无答案题拒答率（3 次） | 1.00 |

售后 agent（6 道轨迹题 × 3 次，路由 73 题）：

| 指标 | 数值 |
|---|---|
| 轨迹题通过率（3 次） | 1.00 / 0.83 / 1.00 |
| 工具轨迹 / 槽位正确率 | 1.00 / 1.00 |
| 路由准确率 | 0.986 |
| 单题耗时 p50 | 10–13 秒 |

## 本地运行

```bash
cp .env.example .env       # 填模型 key 和硅基流动 key；LangSmith 追踪可选
make up                    # Postgres(pgvector) + Redis
uv sync
make ingest                # 导入说明书
make seed-biz              # 业务库：订单、退货单、工单（biz schema）
make mcp                   # 另开终端：业务工具 MCP server（:8765）
make test                  # 单元测试（假模型，不花钱）
make test-real             # 真实链路测试
make eval-full             # 产品问答评测
make eval-agent            # 售后 agent 轨迹 + 路由评测
```
