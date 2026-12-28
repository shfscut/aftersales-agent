# 架构决策记录（ADR）

只收影响整体结构、最值得讨论的决定。前 8 篇整理自开发时的记录，日期是当时做决定的日期；全部 65 条见 [`../archive/design.md`](../archive/design.md)。

新决定继续往下编号。推翻旧决定时不改原文，只把状态改为「已被 00XX 取代」。

| 编号 | 决定 |
|---|---|
| [0001](./0001-router-two-paths.md) | 先路由，再分产品问答和售后两条路 |
| [0002](./0002-no-answer-gate.md) | 没有答案时，先由代码按阈值拒答 |
| [0003](./0003-approval-outside-graph.md) | 审批记录放在图外，由 worker 恢复会话 |
| [0004](./0004-deterministic-guards.md) | 资格判断和故障兜底由代码负责 |
| [0005](./0005-fixed-field-memory.md) | 长期记忆只存固定选项 |
| [0006](./0006-summary-in-top-graph.md) | 会话摘要放在顶层图，不用自带的中间件 |
| [0007](./0007-separate-mcp-server.md) | 业务工具放在独立的 MCP 服务，审批留在图里 |
| [0008](./0008-postgres-thread-lock.md) | 用 Postgres 会话级锁保证同一会话串行 |
| [0009](./0009-split-comparison-questions.md) | 比较题按产品拆开检索，每一款都有依据才回答 |
| [0010](./0010-which-product-has-feature.md) | 「哪款有某个功能」只给顾客看说明书原文 |
