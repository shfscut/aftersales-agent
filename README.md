# Nimbo 售后客服 Agent

> Nimbo 是虚构品牌，说明书、订单等数据全部为本项目自行编写。

基于 LangGraph 的耳机售后客服 Agent：产品问答（RAG）、售后诊断（工具调用 / MCP）、退货人工审批（interrupt）、长期记忆。设计见 [`docs/design.md`](docs/design.md)，评测见 [`evals/README.md`](evals/README.md)。

## 进度

- [x] M1 RAG：PDF 解析（PyMuPDF）→ 按章节分块 → BM25 + 向量 RRF 融合 → rerank → 阈值闸门 → 带引用回答 / 拒答转人工；golden 57 题评测
- [x] M2 售后 Agent + MCP：router（规则 + 便宜模型）→ RAG 子图 / `create_agent` 售后 agent（强模型 + FastMCP 业务工具 + 说明书检索）；middleware 写槽位、工具超时代码兜底转人工；6 道轨迹题 + 路由评测
- [x] M3 退货人工审批：`create_rma` 前 interrupt → Postgres checkpointer + 审批表 → 主管 API → Redis / arq worker 恢复会话；24 小时过期、失败重试后转人工；4 道审批轨迹题
- [x] M4 长期记忆 + 上下文摘要：每轮回复后 worker 抽取用户的手机系统 / 产品 / 场景 → Postgres Store，新会话直接用，用户可查看和删除；长对话在路由前压成摘要，原始消息保留
- [ ] M5 页面、演示

## 当前评测

产品问答（57 题）：

| 指标 | 数值 |
|---|---|
| 检索 hit@1 / hit@4 / MRR（M4 补说明书后） | 0.83 / 0.98 / 0.936 |
| 端到端正确率（3 次） | 0.91–0.96 |
| 误拒率（3 次） | 0.02–0.04 |
| 无答案题拒答率（3 次） | 1.00 |

售后 agent（10 道轨迹题 × 3 次，路由 73 题）：

| 指标 | 数值 |
|---|---|
| 轨迹题通过率（3 次） | 1.00 / 1.00 / 1.00 |
| 工具轨迹 / 槽位 / 审批停顿正确率 | 1.00 / 1.00 / 1.00 |
| 路由准确率（M4 重跑） | 0.986 |
| 单题耗时 p50 | 9–11 秒 |

记忆和摘要（M4）：

| 指标 | 数值 |
|---|---|
| 记忆抽取正确率（22 题 × 4 次） | 0.977（记错 0，漏记 2） |
| 记忆使用正确率（5 题 × 4 次，含场景 4） | 1.00 |
| 摘要后仍记得开头的事（4 题 × 4 次） | 16/16，对话约 8900 → 1400 token |

## 本地运行

```bash
cp .env.example .env       # 填模型 key、硅基流动 key、SUPERVISOR_TOKEN（主管令牌）；LangSmith 追踪可选
make up                    # Postgres(pgvector) + Redis
uv sync
make ingest                # 导入说明书
make seed-biz              # 业务库（biz schema）和会话表
make mcp                   # 另开终端：业务工具 MCP server（:8765）
make api                   # 另开终端：页面（:8000）和接口文档（:8000/docs）
make worker                # 另开终端：审批后恢复会话、处理过期、抽取记忆
make chat                  # 或者不用 API，直接在命令行对话
make test                  # 单元测试（假模型，不花钱）
make test-real             # 真实链路测试
make eval-full             # 产品问答评测
make eval-agent            # 售后 agent 轨迹 + 路由评测
make eval-memory           # 长期记忆 + 会话摘要评测
```
