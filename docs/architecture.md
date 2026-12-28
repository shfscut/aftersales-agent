# 架构说明

这一页写**现在的实现**。每个关键选择的理由见 [`adr/`](adr/README.md)；从零到现在的完整设计过程见 [`archive/`](archive/design.md)，代码注释里的 D 编号和 L0–L5 也在那里。

## 要解决的问题

虚构耳机品牌 Nimbo 的售后客服，覆盖五个场景：

| # | 场景 | 要求 |
|---|---|---|
| 1 | 产品问答 | 按说明书回答并给出引用；资料里没有就拒答，不编造 |
| 2 | 售后诊断 | 缺订单号先追问，再查订单、查保修、给排障步骤 |
| 3 | 退货 | 主管批准后才写退货单，拒绝则不写 |
| 4 | 长期记忆 | 新会话直接用以前说过的手机系统、产品、使用场景 |
| 5 | 异常 | 工具故障、审批过期、恢复失败时转人工，不让会话卡住 |

不做：登录系统、真实支付、多租户、语音、K8s。

## 进程

| 进程 | 职责 | 代码 |
|---|---|---|
| `api` | HTTP + SSE、页面、归属校验、限流；跑图；写审批记录 | `api.py`、`service.py` |
| `worker` | 主管决定后恢复会话；每分钟处理过期和漏掉的审批；抽取长期记忆 | `worker.py` |
| `mcp` | 订单、保修、退货单、工单的读写，不调用模型 | `mcp_biz/server.py` |
| `postgres` | 会话 checkpoint、长期记忆、业务表（`biz` schema）、说明书向量 | `checkpoint.py`、`biz/db.py` |
| `redis` | 任务队列、限流计数。数据丢了不影响正确性 | |

`setup` 是一次性任务，建表并导入数据，其他服务等它完成后再启动。

## 一条消息怎么走

```mermaid
flowchart LR
    M[用户消息] --> C["归属、限流、会话锁<br/>等审批时返回 409"]
    C --> S["summarize<br/>太长才压缩"]
    S --> R{"router<br/>规则 → 便宜模型"}
    R -->|product_qa| Q["改写 → 比较题按产品拆开<br/>→ BM25 + 向量 → rerank"]
    Q --> T{"每个子问题的<br/>最高分 ≥ 阈值？"}
    T -->|是| A[带引用回答]
    T -->|否| H[拒答并建工单]
    R -->|aftersales| G["售后 agent<br/>强模型 + 工具"]
    R -->|out_of_scope| O[固定话术]
```

模型判断答不了，或比较题里有一款产品缺原文依据时，也走「拒答并建工单」（[ADR 0009](adr/0009-split-comparison-questions.md)）。「哪款有某个功能」例外：有原文的直接引用，其余说没有查到（[ADR 0010](adr/0010-which-product-has-feature.md)）。每轮结束后，`api` 把记忆抽取任务放进队列。

## 退货审批

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as api
    participant P as Postgres
    participant S as 主管
    participant W as worker
    U->>A: 我要退货
    A->>A: agent 提出 create_rma，代码核对资格
    A->>P: 图停下，checkpoint 落库；写审批记录
    A-->>U: 已提交，等主管审批
    S->>A: 批准 / 拒绝
    A->>P: 写决定
    A->>W: 入队（丢了由每分钟的 sweep 补上）
    W->>P: 从 checkpoint 恢复，批准才执行 create_rma
    U->>A: 页面轮询，看到结果
```

## 状态存在哪

| 数据 | 位置 | 说明 |
|---|---|---|
| 消息、槽位、摘要、中断 | checkpointer，按 `thread_id` | 会话状态以它为准 |
| 用户画像 | LangGraph Store，按 `user_id` | 只有固定选项 |
| 会话归属、标题、列表状态 | `biz.threads` | 列表用，可能短暂过时 |
| 审批 | `biz.approvals` | pending → approved / rejected / expired，只能改一次 |
| 退货单、工单 | `biz.rma`、`biz.tickets` | 每个订单最多一张进行中的退货单；同一会话同一原因只建一张工单 |

## 出错时怎么办

| 故障 | 处理 |
|---|---|
| 工具超时或报错 | 5 秒超时，重试 1 次；仍失败由代码建工单并结束这一轮 |
| 强模型失败 | 降级到便宜模型，`meta` 事件标出 |
| 恢复会话失败 | 5、10、20 秒后重试；用尽后建工单收尾 |
| 审批 24 小时没处理 | 置为过期，建工单收尾 |
| 入队失败或 Redis 丢数据 | `sweep` 按数据库里的记录重新入队 |
| 同一会话并发 | Postgres 会话级锁，后到的返回 409 |
| 摘要失败 / 记忆抽取失败 | 这一轮用原文 / 保留旧记忆 |
| Redis 不可用时限流 | 放行 |

## 已知限制

- 比较题只按产品拆，同一产品内需要多步检索的问题还不支持；产品名写死在代码里。
- 没有登录，拿到用户号就能读写该用户的会话和记忆；主管共用一个令牌。
- 评测集是自建的，产品问答 71 题，阈值有过拟合的可能。
- BM25 把全部文本块读进内存，只适合现在的数据量。
