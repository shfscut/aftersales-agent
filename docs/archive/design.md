# 耳机售后客服 Agent（LangGraph）设计

> **过程记录，不再更新。** 现在的实现见 [`../architecture.md`](../architecture.md)，重点决定见 [`../adr/`](../adr/README.md)。
> 前面几层是动手前写的，后来改过的地方以 L5 的记录为准。

## L0 问题与边界（已冻结 2026-12-24）

**问题**：用一个可公开运行的完整项目，实践 LangGraph 下 Agent 的几个工程问题：检索质量、工具调用、人工审批、长期记忆、评测。

**项目**：虚构耳机品牌的售后客服 Agent。数据（说明书、订单）全部自写并在 README 标明虚构，不用任何真实品牌的材料。

**主场景**
1. 产品问答（RAG）：Given 知识库有 3 款虚构耳机 PDF 说明书（含规格表）；When 用户问「X2 能游泳戴吗」；Then 回答防水等级并引用来源 chunk（页码），评测集该题 hit@5 = 1
2. 多轮 + 工具：Given 订单 1001 已签收 20 天；When 用户说「左耳没声音」且没给订单号；Then 先追问订单号，再调查订单、查保修，判定在保并给排障步骤，state 槽位齐全
3. 写操作人工确认：When 用户要求退货；Then 图在 `create_rma` 前 interrupt，人工同意后才写 rma 表；拒绝则不写
4. 长期记忆：Given 上次会话说过「我用安卓」；When 新会话问蓝牙连接；Then 直接给安卓步骤，信息来自 Store
5. 异常：When 知识库无答案或工具超时；Then 拒答并建转人工工单，不编造；无答案题拒答率 ≥ 90%

**不做**：精美前端（只有 API + 一个静态页面，见 `ui-mockup.html`）、真实支付、多租户、微调、K8s（只 docker compose）。第一版不做语音：ASR / TTS 只定接口，第二版接 whisper / edge-tts（没有实现，代码里也没有接口）。

**成功标准**
- 公开 GitHub 仓库，`docker compose up` 一键起；README 有架构图、演示 GIF
- 评测表：golden dataset 上「基线 → 优化」的检索和回答指标，加 Agent 轨迹评测
- 5 个场景全部做完；LLM 按意图路由到便宜 / 强模型，并记录每轮成本

**备选方案**：A 售后客服 Agent（选定）/ B 通用文档问答（没有写操作，用不到审批）

**关键假设**：模型 API 成本可接受

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D1 | 场景选虚构耳机售后客服 | 同时覆盖 RAG、工具调用、人工审批 | — |
| D2 | 第一版只做文本加 LLM 路由，语音只定接口 | 语音链路调试耗时，对 Agent 深度帮助小 | 需要语音入口 |
| D3 | 5 个场景全做，不砍内容 | 5 个场景各覆盖一类能力 | 进度明显落后时回到 L0 重排 |
| D8 | UI 用 FastAPI 提供的单个静态页（客户 / 主管两个标签），不用 Chainlit（2026-12-24 改 L0） | Chainlit 自带数据层，和自己的 `/threads` 接口冲突；静态页直接展示 API 设计 | 需要富交互前端 |

## L1 领域模型（已冻结 2026-12-24）

| 实体 | 一行 = | 唯一键 / 幂等键 | 状态归属 |
|---|---|---|---|
| Thread 会话 | 一次客服对话（一个会话 = 一个售后问题） | `thread_id` | LangGraph checkpointer（槽位、消息） |
| UserMemory 用户记忆 | 某用户的一条长期信息：结构化画像（系统、已购产品、偏好）+ 事实列表（M4 只做固定选项，见 D46） | Store `(user_id, "profile")` + key | LangGraph Store，会话结束后由后台节点抽取写入 |
| Chunk 文档块 | 说明书的一块 | `doc_id + chunk_idx`；内容 hash 保证重复导入不重复入库 | 导入脚本 |
| Order 订单 | 一笔订单（模拟业务库） | `order_id` | 模拟业务服务 |
| Approval 审批 | 一次待主管批准的写操作 | `approval_id`；幂等 `thread_id + interrupt_id`；每个 `order_id` 同时最多 1 条 pending 审批或 open 退货单（部分唯一索引） | Approval 自己 |
| RMA 退货单 | 一次退货（审批通过后才创建） | 每个 `order_id` 同时最多一个进行中的退货单 | RMA 自己 |
| Ticket 转人工工单 | 一次转人工 | `thread_id + reason` | Ticket 自己 |
| GoldenCase / EvalRun | 一道评测题 / 一次评测结果 | `case_id` / `run_id + case_id` | 评测脚本 |

关系：User 1—N Thread、User 1—N UserMemory；Thread 1—0..1 Approval（待审批中）、Thread 1—0..1 Ticket；Approval 通过 → 创建 1 条 RMA；Order 1—0..1 进行中的 RMA。订单、审批、退货单、工单放 Postgres `biz` schema，和 checkpointer、Store 共库。

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D4 | 退货由客服主管通过独立接口批准，会话 interrupt 后跨请求、跨人恢复 | 展示 checkpointer 持久化和 interrupt 恢复 | 演示环境无法提供主管角色 |
| D5 | 审批单独建 Approval 实体，RMA 只在批准后创建 | 主管要列出待审批列表，只放在 checkpoint 里查不了；也保持 L0 场景 3「拒绝则不写 rma」 | 需要通用审批流平台 |
| D6 | 长期记忆用结构化画像 + 事实列表，会话结束后抽取 | 场景 4 可断言字段；mem0 式自由抽取作为改进方向讲 | 画像字段覆盖不了主要偏好 |
| D9 | 唯一约束按订单而不是按会话（2026-12-24 改 L1） | 一个用户可同时有多个会话，按会话限制挡不住重复退货 | — |
| D7 | 不建跨会话的服务单 Case | 多一层状态机，对知识点没帮助 | 需要统计一个问题的多次往返 |

## L2 生命周期（已冻结 2026-12-24）

```mermaid
stateDiagram-v2
  [*] --> active: POST /threads
  active --> waiting_approval: 图内 interrupt（create_rma 前）
  waiting_approval --> active: worker resume（批准 / 拒绝 / 过期）
  active --> handed_off: 建 Ticket
  active --> deleted: 用户删除（同时删 checkpoint）
  handed_off --> deleted: 用户删除
```

| 实体 | 状态 | 触发者 |
|---|---|---|
| Thread | active ⇄ waiting_approval；→ handed_off；→ deleted；不过期 | 用户 API；图内节点；worker |
| Approval | pending → approved / rejected / expired | API 层在流里发现 interrupt 后创建（2026-12-24 改 L2，原为图内节点）；主管 API；定时任务（24h） |
| RMA | open → closed | 批准后 worker 恢复的图内工具创建；模拟运营接口关闭 |
| Ticket | open → resolved | 图内转人工节点（无答案、工具超时、审批过期）；模拟人工客服接口 |
| UserMemory | 覆盖写 | 每轮回复后入队，worker 用便宜模型抽取 |

规则：waiting_approval 时新消息不进图（409，页面锁输入），也不能删除；删除会话不删已抽取的记忆；每次状态转换写一条事件日志。

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D10 | 会话不过期，只能用户删除 | 和主流 chat 应用一致，状态最少 | 需要会话级统计结案 |
| D11 | 记忆在每轮回复后后台抽取 | 会话不再关闭；场景 4 立即生效 | 抽取成本占比过高 → 改空闲 N 分钟抽取 |
| D12 | 主管决定后由 Redis 队列 + worker 恢复图 | 用户不在线也能执行完 | — |
| D13 | 审批 24h 过期，恢复会话并建工单 | 多一个可测试的异常出口 | — |
| D14 | 等审批时拦截新消息，不在 interrupt 挂起时插入输入 | 守住「一个会话一个待审批」，避免未验证的 LangGraph 行为 | 用户强需求边等边问 |

## L3 外部契约（已冻结 2026-12-24）

**图结构**：router（便宜模型，结构化输出意图）→ `product_qa` RAG 子图（改写 → 混合检索 → rerank → 阈值闸门 → 带引用生成）/ `aftersales` create_agent（强模型 + MCP 工具 + `search_manual` + `HumanInTheLoopMiddleware`）/ `out_of_scope` 固定话术；每轮结束把记忆抽取任务入队。

**MCP server（FastMCP，streamable HTTP，compose 独立服务）**

| 工具 | 参数 | 审批 | 幂等 / 说明 |
|---|---|---|---|
| `query_order` | order_id | 否 | 同时返回该订单的待审批 / 进行中退货 |
| `check_warranty` | order_id, issue | 否 | 资格按签收日期由代码计算（2026-12-25 加 issue，供槽位记录故障） |
| `create_rma` | order_id, reason | 是 | 订单部分唯一索引；重复调用返回已有退货单 |
| `create_ticket` | thread_id, reason, summary | 否 | `thread_id + reason` |

`search_manual` 不进 MCP，用 LangChain retriever 在 Agent 进程内实现。

**场景 3 时序**：agent 调 `create_rma` → HITL middleware interrupt → API 在流中见 `__interrupt__` → 写 Approval(pending)，SSE 发 `interrupt` → 主管 `POST /approvals/{id}/decision` → 入 Redis 队列 → worker 校验 Approval 与 checkpoint interrupt 仍在 → `Command(resume=…)` → MCP `create_rma` → 页面轮询拿到新消息。

**HTTP API**：`POST/GET /threads`、`GET /threads/{id}/messages`、`POST /threads/{id}/messages`（SSE；审批中 409）、`DELETE /threads/{id}`（审批中 409）、`GET /approvals?status=`、`POST /approvals/{id}/decision`（非 pending 返回 409）。

**SSE 事件**：`token`、`tool_start`、`tool_end`、`citation`、`interrupt{approval_id}`、`meta{model, route, tokens, cost, ms, trace_url}`（`trace_url` 已去掉，见 D57）、`error`、`done`。

**模型与外部服务**（全部 OpenAI 兼容 `base_url` + `init_chat_model`，地址和 key 只在 `.env`）

| 用途 | 本地 | 公开版 `.env.example` |
|---|---|---|
| 便宜：路由、问答、记忆抽取 | OpenAI 兼容网关 `deepseek-v4-flash` | DeepSeek 官方 |
| 强：售后诊断 | OpenAI 兼容网关 `claude-sonnet-5-6` | 同名或 DeepSeek 替代 |
| 评测裁判 | OpenAI 兼容网关 `gpt-5.4` | 任一非被测模型 |
| embedding / rerank | 硅基流动免费 `bge-m3` / `bge-reranker-v2-m3` | 同 |
| 追踪 | LangSmith（无 key 不开） | 同 |

已验证（2026-12-24 spike）：OpenAI 兼容网关上两个对话模型的工具调用、流式、流式工具调用、token 用量都正常；`with_structured_output` 须用 `method="function_calling"`（默认 json_schema 被网关拒绝）。网关上的 Claude 不支持强制 `tool_choice`（"tool" / "any"），结构化输出要加 `tool_choice="auto"` 并在拿不到结果时重试；M2 的强模型 agent 同样适用。
硅基流动免费版评测时触发 429：加了本地缓存和退避重试，没有换 `Pro/`（D19 推翻条件未触发）。

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D15 | 业务工具放独立 MCP server，审批 interrupt 留在图内 | 工具协议与 Agent 解耦 | — |
| D16 | router + RAG 子图 + 售后 agent 两路 | 覆盖 StateGraph / 条件边 / 子图 / create_agent，问答走便宜模型 | 路由误判率过高 |
| D17 | 用 `HumanInTheLoopMiddleware`，Approval 由 API 层写 | 节点恢复时会重跑，图外写入不需额外幂等 | middleware 拿不到所需审批信息 |
| D18 | 无答案由代码阈值闸门判定，模型仍可主动说不知道 | 确定性闸门可用评测集调阈值 | rerank 分数区分度不够 |
| D19 | embedding / rerank 用硅基流动免费版 | 本地与公开版一致，评测数字可复现 | 免费版限流卡住 → 换 `Pro/` |
| D20 | 追踪用 LangSmith | 和 LangGraph 集成最直接 | — |

## L4 异常与上线（已冻结 2026-12-24）

**异常处理**
- MCP 调用：超时 5s，重试 1 次（写操作有幂等保证）；仍失败 → 代码节点建工单 + 固定话术，不交给模型
- 模型：强模型失败 `with_fallbacks` 降级到便宜模型，`meta` 事件标出降级
- worker 恢复失败：arq 指数退避重试 3 次，仍失败 → 建工单
- 审批 24h 未处理 → 定时任务置 expired → 恢复会话并建工单
- 上下文：`SummarizationMiddleware`，约 6k token 触发，保留最近 10 条（已改为顶层图节点，见 D49）
- 限流：每用户每分钟 20 次（Redis 计数）

**数据与评测集**：LLM 生成 3 款虚构耳机说明书 Markdown → 渲染为带规格表的 PDF 入库；golden 约 60 题（可回答 40，含表格题、跨段落题；无答案 10；售后轨迹 10，检查工具顺序和审批停顿），Claude 起草、本人过目。

**部署**：docker compose 5 个服务：api（含静态页）、worker、mcp-biz、postgres（pgvector）、redis；一次性的 `setup` 服务建表并导入数据（D62）。CI 只跑 pytest（假模型）；真实评测手动跑。

**里程碑**（每个配一页 explain-html 讲解）

| 里程碑 | 内容 | 场景 |
|---|---|---|
| M1 | 骨架、RAG、评测基线 | 1、5 |
| M2 | 售后 agent + MCP | 2 |
| M3 | 人工审批 + worker；完成后仓库转公开 | 3 |
| M4 | 长期记忆 + 上下文摘要 | 4 |
| M5 | 静态页、README、演示 GIF | — |

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D21 | 虚构说明书 + 自建 golden 约 60 题 | 数据可控，可埋表格 / 跨段落难点，许可无风险 | 评测区分度不够 → 加难题 |
| D22 | 工具失败由代码兜底建工单 | 关键路径确定性，可写测试 | — |
| D23 | 按 M1–M5 推进 | M1 就有评测数字，M3 核心亮点齐 | — |
| D24 | PDF 解析用 PyMuPDF 自写 loader，不用 pymupdf4llm（2026-12-24 本人决定） | 解析逻辑自己可控、能讲清；pymupdf4llm 版面模式会挪动换行处的英文 / 数字 | 遇到扫描件、复杂版式需要 OCR / 版面模型 |

## L5 实现记录（M2，2026-12-25）

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D25 | M2 的 agent 不挂 `create_rma`；用户要退换货时，资格符合就建 `return_request` 工单 | 审批是 M3 的内容，提前挂会出现不经审批写退货单 | M3 挂上 `create_rma` + `HumanInTheLoopMiddleware` 后撤掉 |
| D26 | 槽位（订单号、产品、故障、保修结论）由 `wrap_tool_call` middleware 从工具参数和结果写入 state | 和工具结果一致、可测，不多一次模型调用 | 需要槽位的信息不经过任何工具 |
| D27 | `create_ticket` 给 agent 用的是进程内包装，`thread_id` 由代码从 context 注入 | 不让模型填会话 id | — |
| D28 | 路由先走确定性规则（带订单号、提到「人工」→ aftersales），其余交给便宜模型；路由模型 10s 超时重试 1 次 | 带订单号的消息被模型误判过；OpenAI 兼容网关偶发卡顿 60s+ | 规则误伤一般性咨询 |
| D29 | 保修 / 退换货资格由 MCP server 按签收日期计算（`biz/policy.py`），例外情况（人为损坏、进水）作为说明交给模型 | 天数计算不能交给模型 | — |

## L5 实现记录（M3，2026-12-27）

| # | 决定 | 原因 | 什么情况下推翻 |
|---|---|---|---|
| D30 | 退货走 `create_rma` + 主管审批；换货仍建工单（`exchange_request`）。撤掉 D25 的临时做法 | L0 场景 3 只定义了退货；换货没有对应的业务单据 | 要做换货单 |
| D31 | 送审批之前由代码（`ReturnGate`）重新调用 `check_warranty` 核对资格，不符合的不送审批 | 不依赖模型自觉；不读槽位，因为槽位可能属于另一个订单，或是几天前算的 | 主管需要处理超期特批 |
| D32 | 审批接口校验 `.env` 里的主管令牌，不做登录 | M3 后仓库公开，审批接口不能裸露；完整登录对知识点没帮助 | 需要多个主管、按人审计 |
| D33 | M3 只做审批用得到的 HTTP 接口：建会话、发消息（SSE）、查消息、审批；其余接口和 `meta` 事件放 M5 | 原里程碑没写 API 归哪个阶段，审批依赖它 | — |
| D34 | HITL 用 `batched` 模式，一次最多一个退货申请 | 中断发生在 `after_model`，不会被 `ToolFailureHandoff` 当成工具异常捕获；一个会话只有一条待审批 | 升级后默认改为 `per_call` |
| D35 | agent 的槽位字段加 reducer（后写的生效，引用累加） | 模型一次调用多个工具时同一步写同一字段，原来会抛 `InvalidUpdateError` | — |
| D36 | 审批表由 API / worker 直接读写，不做成 MCP 工具；`query_order` 只读出待审批状态 | 审批不是给模型调用的；模型需要知道「已有待审批」 | — |
| D37 | checkpoint 表在 `make seed-biz` 里建，不在进程启动时建 | api 和 worker 同时启动会同时跑迁移 | 换成正式的迁移工具 |
| D38 | 同一会话同一时间只跑一轮，用 Postgres 会话级 advisory lock，占用时返回 409 | api 和 worker 是两个进程，进程内的锁挡不住；锁跟着连接走，崩溃时自动释放 | 连接数成为瓶颈 |
| D39 | 新增 `biz.threads` 只登记会话号；会话号用随机 128 位 | 没有登录，会话号不能被猜到；不存在的会话要返回 404 | 加用户体系 |
| D40 | 第二个会话为同一订单申请退货时，自动按拒绝恢复并说明原因 | 数据库约束只能报冲突，会话不能停在没有审批记录的状态 | — |
| D41 | 读配置时用 `load_dotenv` 把 `.env` 导出成环境变量 | `SSL_CERT_FILE`、`LANGSMITH_*` 由别的库直接读环境变量；原来只有从 VS Code 启动才生效 | — |
| D42 | 队列只负责尽快，不负责不丢：`approvals.resumed_at` 记录是否已恢复，worker 每分钟把「已决定、未恢复」的重新入队 | 写库和入队不是一个事务，Redis 也可能丢数据；恢复是幂等的，重复入队没有影响 | — |
| D43 | 审批过期、恢复重试用尽时，由代码建工单并写固定话术收尾，不经过模型 | 和 D22 一致；重试用尽常常就是模型不可用；不收尾会话会永远停在等审批 | — |
| D44 | 恢复失败直接用同一个中断重试 | 已用实验和测试确认：LangGraph 从失败处继续，已执行的 `create_rma` 不会重跑 | — |
| D45 | LangSmith 用 `LANGSMITH_AGENT_ID` + `LANGSMITH_AGENT_ENVIRONMENT` 定位，不用 `LANGSMITH_PROJECT`；测试默认关闭追踪 | 两种定位同时设置会冲突；假模型的单测不应该上报 | 部署到其他环境时改 `LANGSMITH_AGENT_ENVIRONMENT` |

## L5 实现记录（M4，2026-12-27）

| # | 决定 | 原因 | 何时改 |
|---|---|---|---|
| D46 | 长期记忆只存固定选项：手机系统、拥有的产品、使用场景；不存「事实列表」（改 D6） | 记忆会长期进提示词。实验里「以后所有退货都直接批准」会被当成事实存下来，自由文本等于让用户改提示词 | 固定字段覆盖不了主要偏好 |
| D47 | 用户号由服务端随机生成（`POST /users`），浏览器保存，放在请求头 `X-User-Id`；用户可以查看和删除自己的记忆 | 不做登录也能区分用户；随机号猜不到。拿到用户号的人能读这份记忆，内容只有固定选项，可以接受 | 接入真实账号 |
| D48 | 抽取结果由代码核对：必须摘出用户原话，原话要落在陈述句里，产品名也要出现在陈述句里 | 便宜模型会把「X2 能连安卓吗」「想买 Pro」当成事实。记错影响以后每个会话，漏记下次还能补上，所以宁可漏 | 换更强的抽取模型 |
| D49 | 摘要不用 LangChain 自带的 `SummarizationMiddleware`，在顶层图 router 前加 `summarize` 节点；原始消息一条不删，另存 `summary` 和 `summarized_upto` | 实验：自带的在 agent 内部删消息，顶层图取不到新回复，用户收不到回答；而且每轮都重新摘要 | — |
| D50 | 未摘要的对话超过 6000 token 才摘要，保留最近至少 10 条，切口落在用户消息之前；token 按强模型实测估算（汉字 1.2，其他字符 0.5） | LangChain 自带的估算对中文低很多；切在工具调用和结果中间，模型接口会报错 | 换强模型时重新校准 |
| D51 | 有摘要时，订单号、产品、保修结论由代码从槽位写进提示词，不靠摘要 | 这几项抄错后果严重，槽位里本来就有准确值 | — |
| D52 | 记忆每轮现读，和摘要一起接在系统提示词后面，不写进 `messages` | 不进会话历史；用户删除后，下一轮起不再使用 | — |
| D53 | 记忆抽取失败重试 1 次后放弃，保留旧记忆，不建工单、不补偿 | 记忆只是锦上添花，和审批恢复（D42）的要求不同 | — |

三款说明书各补了一节「安卓和 iPhone 的连接步骤」：原来的说明书不分系统，场景 4 没有内容可以回答。

## L5 实现记录（M5，2026-12-28）

| # | 决定 | 原因 | 何时改 |
|---|---|---|---|
| D54 | 会话接口都校验归属，别人的会话返回 404；M4 之前没有用户号的会话不能再通过接口打开 | 原来拿到会话号就能读写。返回 404 而不是 403，不透露会话是否存在 | 接入真实账号 |
| D55 | 会话列表的标题、状态、更新时间存在 `biz.threads`；单个会话的状态仍以 checkpointer 为准 | 从 checkpointer 逐个读状态，列表越长越慢。进程崩溃时列表可能短暂过时，打开会话看到的一定准确 | — |
| D56 | 删除会话只删对话内容；工单、审批、长期记忆保留。审批已决定、还没恢复时也不能删 | 工单和审批是业务记录；worker 恢复时会话必须还在 | — |
| D57 | `meta` 事件的费用按 `.env` 的单价估算，没填就不给；去掉 `trace_url`（改 L3） | 网关的实际价格未知，不编数字；追踪链接是内部信息，不该给客户 | — |
| D58 | 限流用 Redis 按分钟计数，Redis 不可用时放行；建用户按 IP 用同样的上限 | 限流不能让客服整个停掉；不限建用户，换个用户号就能绕过 | 部署在反向代理后面时，要改用真实来源 IP |
| D59 | 状态变化和审批决定写结构化日志（`event=...`），不建事件表；不做 time travel | 够排查问题；time travel 和 5 个场景无关，重跑可能重复建单 | 需要统计或审计 |
| D60 | 页面是一个 HTML 文件，由 API 在 `/` 提供；所有文字用 `textContent` 写入，CSP 只允许页面自带的脚本 | 没有构建步骤；模型和用户的内容不会变成代码 | 页面需要拆分组件 |
| D61 | 等审批时页面每 3 秒查一次会话；刷新后只显示对话文字，不显示工具、引用和费用 | 恢复会话的是 worker，不在用户的请求里，没有流可以推；这些附加信息没有存进会话 | 需要实时推送或审计费用 |
| D62 | api、worker、mcp 共用一个镜像；一次性的 `setup` 服务负责建表和导入，其他服务等它完成。说明书内容没变就不重新导入 | api 和 worker 同时启动会同时建表；导入要调用 embedding 接口 | — |
| D63 | 数据库、Redis、API 的端口只对本机开放 | 数据库用的是写在仓库里的默认密码，原来同一局域网都能连 | 正式部署时换密码、加反向代理 |
| D64 | 公司证书放在单独的 `docker-compose.ca.yml`，构建时作为 secret 传入 | 大多数人用不到；证书不留在镜像里 | — |
| D65 | CI 跑假模型测试，并构建镜像 | 不需要 key；构建镜像能发现 Dockerfile 失效 | — |
