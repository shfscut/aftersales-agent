# 跨产品比较题 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 比较多款产品的问题能答对并引用每一款的说明书，任何一款缺资料就拒答。

**Architecture:** 在产品问答子图的 `rewrite` 和 `retrieve` 之间加 `split` 节点：规则判断要不要拆，便宜模型负责拆，代码核对拆得对不对。每个子问题单独检索、单独过阈值，资料合并后用原问题回答。

**Tech Stack:** Python 3.12、LangGraph、LangChain、Pydantic、pytest、uv

**Spec:** `docs/superpowers/specs/2026-12-28-comparison-questions-design.md`

## Global Constraints

- 普通问题的模型调用次数和检索问题都不变。
- 不改 `no_answer_threshold`（0.05），不改售后 agent 和 `search_manual`，不加依赖。
- 子问题 2–3 个，每个只问一款产品；每个取 4 条，合并去重，最多 12 条。
- 不用拆、拆分失败、拆得不对：按原问题检索。
- 实现开始后，不为了过标准而改题目、参考答案或阈值。
- 评测只读开发库；**不要跑 `make test-real`**，它会清空本地的退货单、工单和审批表。
- 每次提交前 `make lint` 和 `make test` 都要通过。

## Review Focus

1. 模型拆漏一款（问三款只拆出两款）：不能用不全的资料下结论，应回到原问题。→ Task 2
2. 「X1 能连 iPhone 15 Pro 吗」：Pro 是手机型号，模型判断不用拆时按原问题检索。→ Task 2
3. 多轮追问「那和 Pro 比呢」：要按改写后的完整问题判断和拆分。→ Task 2
4. 拆分调用超时或报错：这一轮不能失败，应回到原问题。→ Task 2
5. 两个子问题查到同一段：资料只出现一次，引用编号不能错位。→ Task 2

---

### Task 1: 补题、改评测脚本、测旧代码基线

**Files:**
- Modify: `evals/golden/rag.py`、`evals/golden/rag.jsonl`（由脚本生成）
- Modify: `evals/run_rag.py`
- Create: `evals/results/*-compare-base-{1,2,3}.md`

**Interfaces:**
- Produces: 端到端 summary 新增 `evidence_complete: float`、`failed: list[str]`；命令行新增 `--workers`（默认 4）。

- [x] **Step 1:** 在 `CASES` 末尾按顺序追加 8 题，不动前面的顺序：

```python
    # --- 跨产品比较（2026-12-28 人工核对） ---
    ("compare", "X1 和 Pro 哪个续航更长？", [ev(X1, "音乐续航", "8 小时"), ev(PRO, "单次音乐续航", "10 小时")], "Pro 更长：单次 10 小时，X1 是 8 小时。Pro 配合充电盒共 30 小时。"),
    ("compare", "X1 和 X2 哪个充满电更快？", [ev(X1, "约 1.5 小时充满"), ev(X2, "约 2 小时充满")], "X1 更快：约 1.5 小时，X2 约 2 小时。"),
    ("compare", "三款耳机哪个防水等级最高？", [ev(X1, "IP55"), ev(X2, "IP68"), ev(PRO, "IP54")], "X2 最高，IP68；X1 是 IP55，Pro 耳机是 IP54。"),
    ("compare", "X1 和 Pro 都能戴着游泳吗？", [ev(X1, "不支持游泳"), ev(PRO, "不能游泳")], "都不能。"),
    ("compare", "Pro 和 X2 的蓝牙版本一样吗？", [ev(PRO, "蓝牙版本", "5.4"), ev(X2, "蓝牙版本", "5.3")], "不一样：Pro 是 5.4，X2 是 5.3。"),
    ("no_answer", "X1 和 X2 哪个更便宜？", [], ""),
    # 只写了 Pro 开 LE Audio 后延迟更低，没有数值，也没提 X2
    ("no_answer", "Pro 和 X2 哪个蓝牙延迟更低？", [], ""),
    # 只写了 Pro 能用 App，没提 X1：不能推断「不能」
    ("no_answer", "X1 和 Pro 都能用 Nimbo Link App 吗？", [], ""),
```

- [x] **Step 2:** 运行 `uv run python evals/golden/rag.py`。Expected: 输出 `65`；`git diff evals/golden/rag.jsonl` 只有新增 8 行，编号 rag-58 到 rag-65。
- [x] **Step 3:** 运行 `make golden-check`。Expected: 新题没有 E 开头的规则错误（关键词找不到、太宽）。
- [x] **Step 4:** 改 `eval_answers(cases, table, workers=4)`：用 `ThreadPoolExecutor` 并发跑题，结果按题目原顺序排列；每题用 `contextvars.copy_context().run` 提交，否则 token 统计会丢。
- [x] **Step 5:** 加两项指标，写进 summary 和 Markdown：
  - `evidence_complete`：可回答题里，`out["docs"]` 覆盖全部 evidence 组的比例。
  - `failed`：可回答题里 verdict 不是 `correct` 的题号，加上无答案题里没有拒答的题号。
- [x] **Step 6:** 运行 `uv run python evals/run_rag.py --skip-retrieval --answer --tables manual_chunks --limit 4 --tag smoke`。Expected: 正常输出，token 统计不为 0。删掉 smoke 结果文件。
- [x] **Step 7:** 不改产品代码，用同样的参数（去掉 `--limit`）跑 3 次，tag 为 `compare-base-1`、`-2`、`-3`。Expected: rag-45 在 `failed` 里。记下三次「其余可回答题」（rag-01 到 47 去掉 rag-45、47，共 45 题）的正确率，最低值就是 Task 4 的门槛。
- [x] **Step 8:** 提交：`eval: 补 8 道跨产品比较题，测旧代码基线`

### Task 2: 拆分、分别检索、逐个过闸门

**Files:**
- Modify: `src/aftersales/graphs/product_qa.py`
- Test: `tests/test_product_qa.py`

**Interfaces:**
- Produces:
  - `class SubQuestions(BaseModel)`，字段 `questions: list[str]`，默认空列表
  - `products_in(text: str) -> set[str]`，返回 `{"x1", "x2", "pro"}` 的子集，不分大小写，前后不能紧跟字母或数字
  - `products_to_compare(query: str) -> set[str]`：点名 2 款以上返回这些产品；一款都没点名、但出现「三款」「哪款」「哪一款」「哪几款」「每款」时返回全部三款；其他情况返回空集合
  - `split(state, runtime) -> dict`，返回 `{"queries": list[str]}`
  - `QAState` 新增 `queries: list[str]`、`groups: list[list[Document]]`（每个子问题查到的资料）；`docs` 仍是合并后的列表

- [x] **Step 1:** 改测试里的假对象：`FakeLLM.__init__` 增加 `split: SubQuestions | Exception | None = None` 和计数 `split_calls`，`with_structured_output` 在 schema 是 `SubQuestions` 时返回它（是异常就抛出）；`FakeRetriever` 增加 `by_query: dict[str, list[Document]] = {}`，优先按问题返回。
- [x] **Step 2:** 写失败的测试（下面的 `ok` 是能回答的 `Answer`，`X1Q, X2Q = "X1 有多重？", "X2 有多重？"`）：

```python
@pytest.mark.parametrize(("q", "expected"), [
    ("X1 和 X2 哪个更轻？", {"x1", "x2"}),
    ("Nimbo Air X1 比 nimbo pro 重吗", {"x1", "pro"}),
    ("三款耳机哪个防水等级最高？", {"x1", "x2", "pro"}),
    ("X1 和 Pro 哪款更轻？", {"x1", "pro"}),
    ("X2 能游泳戴吗？", set()),
    ("X1 是哪款充电头？", set()),
    ("充电线坏了保修多久？", set()),
])
def test_products_to_compare(q, expected):
    assert products_to_compare(q) == expected

def test_compare_retrieves_each_product_and_merges_without_duplicates():
    # by_query: X1Q -> [c1 0.8, c9 0.4]，X2Q -> [c2 0.8, c9 0.35]
    assert sorted(retriever.seen) == [X1Q, X2Q]
    assert [d.id for d in out["docs"]] == ["c1", "c9", "c2"]
    assert out["outcome"] == "answered"

def test_compare_refuses_when_one_product_is_below_threshold():
    # X1Q -> 0.8，X2Q -> 0.1（测试里的阈值是 0.3）
    assert out["outcome"] == "no_answer" and llm.generate_calls == 0

def test_compare_refuses_when_one_product_finds_nothing():
    # X2Q -> []
    assert out["outcome"] == "no_answer" and llm.generate_calls == 0

@pytest.mark.parametrize("split", [
    None,
    TimeoutError(),
    SubQuestions(questions=[]),
    SubQuestions(questions=["X1 有多重？"]),
    SubQuestions(questions=["X1 有多重？", "X1 多少克？"]),           # 漏了 X2
    SubQuestions(questions=["X1 有多重？", "X1 和 X2 哪个更轻？"]),   # 有一个问了两款
    SubQuestions(questions=["X1 有多重？", "X2 有多重？", "X1 多大？", "X2 多大？"]),
])
def test_bad_split_falls_back_to_original_question(split):
    assert retriever.seen == ["X1 和 X2 哪个更轻？"]

def test_phone_model_named_pro_is_not_split():
    # 问题 "X1 能连 iPhone 15 Pro 吗？"，split 返回 SubQuestions(questions=[])
    assert retriever.seen == ["X1 能连 iPhone 15 Pro 吗？"] and out["outcome"] == "answered"

def test_ordinary_question_does_not_call_split():
    # 问题 "X2 能游泳戴吗？"
    assert llm.split_calls == 0

def test_follow_up_is_split_from_the_rewritten_question():
    # 历史 "X1 有多重" / "26 克" / "那和 X2 比呢"，rewrite="X1 和 X2 哪个更轻？"
    assert sorted(retriever.seen) == [X1Q, X2Q]
```

- [x] **Step 3:** 运行 `uv run pytest -q tests/test_product_qa.py`。Expected: 因为导入不到 `SubQuestions`、`products_to_compare` 而失败。
- [x] **Step 4:** 实现 `products_in`、`products_to_compare`、`split`。`split` 只在 `products_to_compare(state["query"])` 非空时调用一次 `with_structured_output(SubQuestions, method="function_calling")`。接受结果的条件（全部满足，否则返回原问题，异常要记 warning）：2–3 个；每个 `products_in` 恰好一款；合起来正好等于要比较的产品。提示词：

```python
SPLIT_PROMPT = """Nimbo 有三款耳机：Nimbo Air X1、Nimbo Swim X2、Nimbo Pro。
用户的问题可能要比较其中几款。需要比较时，拆成 2 到 3 个子问题：每款产品一个，只问这一款，
直接问要比较的那一项，不要带「哪个更」「比」这类说法。
例：「X1 和 X2 哪个更轻」→「X1 有多重？」「X2 有多重？」
不是在比较这几款产品时（例如 Pro 指的是手机型号），questions 留空。"""
```

- [x] **Step 5:** 改 `retrieve`：`runtime.context.retriever.batch(state["queries"])` 得到 `groups`，按子问题顺序合并，按 `Document.id` 去重保留第一个。改 `gate`：每一组都要通过现有规则（非空；有 rerank 分数时最高分不低于阈值），有一组不过就 `no_answer`。接线：`rewrite → split → retrieve`，更新文件开头的流程图。
- [x] **Step 6:** 运行 `make lint && make test`。Expected: 全部通过，原有测试不改断言。
- [x] **Step 7:** 提交：`feat: 跨产品比较题拆成子问题分别检索，逐个过闸门`

### Task 3: 比较题的回答从严

**Files:**
- Modify: `src/aftersales/graphs/product_qa.py`（`generate`）
- Test: `tests/test_product_qa.py`

**Interfaces:**
- Consumes: Task 2 的 `QAState["queries"]`；长度大于 1 表示拆分过。
- Produces: 常量 `ANSWER_COMPARE: str`

- [x] **Step 1:** 让 `FakeLLM` 把收到的生成提示词存进 `answer_prompts: list`，写失败的测试：

```python
def test_compare_answer_requires_evidence_for_every_product():
    assert ANSWER_COMPARE in llm.answer_prompts[0][0].content
    assert llm.answer_prompts[0][1].content == "X1 和 X2 哪个更轻？"  # 仍用原问题

def test_ordinary_answer_prompt_is_unchanged():
    assert ANSWER_COMPARE not in llm.answer_prompts[0][0].content
```

- [x] **Step 2:** 运行 `uv run pytest -q tests/test_product_qa.py`。Expected: 导入不到 `ANSWER_COMPARE` 而失败。
- [x] **Step 3:** 拆分过的问题，把下面这段接在 `ANSWER_PROMPT` 的 `{memory}` 内容后面；没拆分时提示词逐字不变：

```python
ANSWER_COMPARE = """
这个问题在比较多款产品，以这一条为准：每一款都要在资料里有原文依据，quote 把每一款的原文都摘出来，cited 填全。
只要有一款的资料没写，answerable 就填 false：不能只答其中一款，也不能从「没写」推断「不支持」。
"""
```

- [x] **Step 4:** 运行 `make lint && make test`。Expected: 全部通过。
- [x] **Step 5:** 提交：`feat: 比较题每一款都有依据才回答`

### Task 4: 评测对比和文档

**Files:**
- Create: `evals/results/*-compare-split-{1,2,3}.md`、路由评测结果、`docs/adr/0009-split-comparison-questions.md`
- Modify: `docs/adr/README.md`、`docs/architecture.md`、`evals/README.md`、`README.md`、设计文档的状态

**Interfaces:**
- Consumes: Task 1 的三份基线和「其余可回答题」门槛。

- [x] **Step 1:** 用 Task 1 Step 7 的参数跑 3 次，tag 为 `compare-split-1`、`-2`、`-3`。逐条核对：
  - rag-45、47、58–62 每次至少对 6 题，rag-45 三次都对
  - rag-48 到 57、rag-63 到 65 每次全部拒答
  - 其余 45 道可回答题，每次正确率不低于基线最低值
- [x] **Step 2:** 有一条不满足就停下：用 superpowers:systematic-debugging 看 `.json` 明细，先分清是资料没找到（`evidence_complete`）还是模型没答好，再决定改哪里。改完 3 次全部重跑，失败的那几次也保留记录。仍不满足就如实报告，由用户决定。
- [x] **Step 3:** 先启动 `make mcp`，再运行 `uv run python evals/run_agent.py --repeat 0 --tag compare-router`（只评路由，81 题）。Expected: 新增 8 题都路由到 product_qa；有误判就写进 `evals/README.md`，不在这个 PR 里改路由。
- [x] **Step 4:** 更新文档：
  - ADR 0009，格式同前 8 篇，写明「拒答从严」的代价；加进索引
  - `architecture.md`：流程图加「拆分」，已知限制删掉跨文档比较题、题数改 65
  - `evals/README.md`：新增一节放前后对比表（3 次的原始数字），删掉 rag-45 的「待处理」，题数改 65 = 52 可回答 + 13 无答案；历史结果里的 57 题不改
  - `README.md`：更新产品问答和路由的数字、题数
  - 设计文档状态改为「已实现」
- [x] **Step 5:** 运行 `make lint && make test`，确认文档链接有效。提交：`docs: 比较题评测对比和 ADR 0009`
