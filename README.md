# Nimbo 售后客服 Agent

> Nimbo 是虚构品牌，说明书、订单等数据全部为本项目自行编写。

基于 LangGraph 的耳机售后客服 Agent：产品问答（RAG）、售后诊断（工具调用 / MCP）、退货人工审批（interrupt）、长期记忆。架构见 [`docs/architecture.md`](docs/architecture.md)，关键决定见 [`docs/adr/`](docs/adr/README.md)，评测见 [`evals/README.md`](evals/README.md)。

![演示：问答、诊断、退货审批、长期记忆](docs/images/demo.gif)

## 架构

```mermaid
flowchart TD
    UI["页面：客户 / 主管审批"] -->|"HTTP + SSE"| API["API（FastAPI）"]
    API --> SUM["摘要：对话太长时压缩"]
    subgraph G["LangGraph 顶层图"]
        SUM --> R{"路由：规则 + 便宜模型"}
        R -->|产品问答| QA["RAG 子图：改写 → 混合检索 → rerank → 阈值闸门 → 回答"]
        R -->|售后| AG["售后 agent（强模型）"]
        R -->|无关| OUT["固定话术"]
        AG -->|建退货单之前| STOP["停下，等主管审批"]
    end
    AG --> MCP["MCP 业务服务：订单、保修、退货单、工单"]
    API -->|"审批结果、记忆抽取入队"| Q["Redis"]
    Q --> W["worker（arq）"]
    W -->|主管决定后恢复会话| G
    G --> PG[("Postgres + pgvector：会话、审批、长期记忆、说明书")]
    W -->|写长期记忆| PG
    MCP --> PG
```

每个阶段的讲解页在 [`docs/explain/`](docs/explain/)，下载后用浏览器打开。

## 进度

- [x] M1 RAG：PDF 解析（PyMuPDF）→ 按章节分块 → BM25 + 向量 RRF 融合 → rerank → 阈值闸门 → 带引用回答 / 拒答转人工；golden 57 题评测
- [x] M2 售后 Agent + MCP：router（规则 + 便宜模型）→ RAG 子图 / `create_agent` 售后 agent（强模型 + FastMCP 业务工具 + 说明书检索）；middleware 写槽位、工具超时代码兜底转人工；6 道轨迹题 + 路由评测
- [x] M3 退货人工审批：`create_rma` 前 interrupt → Postgres checkpointer + 审批表 → 主管 API → Redis / arq worker 恢复会话；24 小时过期、失败重试后转人工；4 道审批轨迹题
- [x] M4 长期记忆 + 上下文摘要：每轮回复后 worker 抽取用户的手机系统 / 产品 / 场景 → Postgres Store，新会话直接用，用户可查看和删除；长对话在路由前压成摘要，原始消息保留
- [x] M5 页面和部署：客户 / 主管页面、会话归属校验、限流、每轮 token 和耗时；`docker compose up` 一键启动；CI

## 当前评测

便宜模型为 `deepseek-v4.1-flash`（2026-12-29）。

产品问答（71 题）：

| 指标 | 数值 |
|---|---|
| 检索 hit@1 / hit@4 / MRR（整句检索，最初的 47 道可回答题） | 0.83 / 0.98 / 0.936 |
| 端到端正确率（3 次） | 0.98–1.00 |
| 其中跨产品比较题（7 题 × 3 次） | 20/21，改进前 7/21 |
| 其中「哪款有某功能」（4 题 × 3 次） | 11/12，没答出的转人工 |
| 误拒率（3 次） | 0.00–0.02 |
| 无答案题拒答率（3 次） | 1.00（换模型前，其中一题单独重复 45 次，漏拒 3 次，见 [`evals/README.md`](evals/README.md)） |

售后 agent（10 道轨迹题 × 3 次，路由 87 题）：

| 指标 | 数值 |
|---|---|
| 轨迹题通过率（3 次） | 1.00 / 1.00 / 1.00 |
| 工具轨迹 / 槽位 / 审批停顿正确率 | 1.00 / 1.00 / 1.00 |
| 路由准确率（3 次） | 0.977–0.989 |
| 单题耗时 p50 | 9–11 秒 |

记忆和摘要（M4）：

| 指标 | 数值 |
|---|---|
| 记忆抽取正确率（22 题 × 4 次） | 1.00 |
| 记忆使用正确率（5 题 × 4 次，含场景 4） | 1.00 |
| 摘要后仍记得开头的事（4 题 × 4 次） | 16/16，对话约 8900 → 1500 token |

## 一键启动

需要 Docker、一个 OpenAI 兼容接口的 key、一个硅基流动 key。

```bash
cp .env.example .env       # 填 LLM_API_KEY、SILICONFLOW_API_KEY、SUPERVISOR_TOKEN（主管令牌）
docker compose up          # 第一次会构建镜像、建表、导入说明书
```

打开 http://127.0.0.1:8000 。可以试：「X2 能游泳戴吗？」「订单 1001 左耳没声音」「订单 1002 我想退货」，再到「主管审批」批准。
端口都只对本机开放。公司网络替换过证书时，看 `docker-compose.ca.yml` 开头的说明。

## 本地开发

```bash
cp .env.example .env       # 填模型 key、硅基流动 key、SUPERVISOR_TOKEN（主管令牌）；LangSmith 追踪可选
make up                    # 只启动 Postgres(pgvector) + Redis
uv sync
make ingest                # 导入说明书
make seed-biz              # 业务库（biz schema）和会话表
make mcp                   # 另开终端：业务工具 MCP server（:8765）
make api                   # 另开终端：页面（:8000）和接口文档（:8000/docs）
make worker                # 另开终端：审批后恢复会话、处理过期、抽取记忆
make chat                  # 或者不用 API，直接在命令行对话
make lint                  # ruff + pyright
make test                  # 单元测试（假模型，不花钱）
make test-real             # 真实链路测试
make eval-full             # 产品问答评测
make eval-agent            # 售后 agent 轨迹 + 路由评测
make eval-memory           # 长期记忆 + 会话摘要评测
```

## 许可

[MIT](LICENSE)
