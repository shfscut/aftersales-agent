"""L0 场景 1、5（无答案部分）的验收测试。模型和检索都用假的，只测图的逻辑。"""

import asyncio

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.product_qa import (
    ANSWER_COMPARE,
    ANSWER_PROMPT,
    Answer,
    CompareAnswer,
    ProductQuote,
    QAContext,
    SubQuestions,
    build_product_qa_graph,
    products_to_compare,
)


class FakeRetriever(BaseRetriever):
    docs: list[Document]
    by_query: dict[str, list[Document]] = {}  # 按问题返回；没写的问题返回 docs
    seen: list[str] = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.seen.append(query)
        return self.by_query.get(query, self.docs)


class FakeLLM:
    """只实现图用到的两个接口：invoke（改写 query）和 with_structured_output（拆子问题、生成答案）。"""

    def __init__(self, answer: Answer | None = None, rewrite: str = "改写后的问题",
                 split: SubQuestions | Exception | None = None):
        self.answer = answer
        self.rewrite = rewrite
        self.split = split
        self.generate_calls = self.split_calls = 0
        self.answer_prompts: list = []

    def invoke(self, _messages, config=None):
        return AIMessage(self.rewrite)

    def with_structured_output(self, schema, **_):
        def run(prompt):
            if schema is SubQuestions:
                self.split_calls += 1
                if isinstance(self.split, Exception):
                    raise self.split
                return self.split
            self.generate_calls += 1
            self.answer_prompts.append(prompt)
            if schema is Answer and isinstance(self.answer, CompareAnswer):  # 没拆分时，按普通回答的格式返回
                return Answer(**self.answer.model_dump(exclude={"quotes"}))
            return self.answer

        return RunnableLambda(run)


def doc(i, text, score, page=1, doc_id="nimbo-swim-x2", section="9. 防水说明与保养"):
    return Document(
        id=f"c{i}",
        page_content=text,
        metadata={"doc_id": doc_id, "title": "Nimbo Swim X2 使用说明书", "section": section, "page": page, "rerank_score": score},
    )


def run(llm, docs, messages, thread_id="th_1", by_query=None):
    tickets = InMemoryTicketService()
    retriever = FakeRetriever(docs=docs, by_query=by_query or {})
    ctx = QAContext(retriever=retriever, llm=llm, tickets=tickets, thread_id=thread_id, no_answer_threshold=0.3)
    out = asyncio.run(build_product_qa_graph().ainvoke({"messages": messages}, context=ctx))
    return out, tickets, retriever


def test_s1_answer_with_citation():
    docs = [doc(1, "X2 防护等级 IP68，2 米水深内可持续使用 2 小时", 0.92, page=3), doc(2, "游泳时切换到 MP3 模式", 0.71, page=2)]
    llm = FakeLLM(Answer(answerable=True, answer="可以，X2 是 IP68。", cited=[1]))
    out, tickets, _ = run(llm, docs, [HumanMessage("X2 能游泳戴吗？")])

    assert out["outcome"] == "answered"
    assert out["messages"][-1].content == "可以，X2 是 IP68。"
    assert out["citations"] == [{"chunk_id": "c1", "title": "Nimbo Swim X2 使用说明书", "section": "9. 防水说明与保养", "page": 3}]
    assert tickets.tickets == {}


def test_s1_single_turn_skips_rewrite():
    llm = FakeLLM(Answer(answerable=True, answer="ok", cited=[1]))
    _, _, retriever = run(llm, [doc(1, "x", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert retriever.seen == ["X2 能游泳戴吗？"]


def test_s1_multi_turn_uses_rewritten_query():
    llm = FakeLLM(Answer(answerable=True, answer="ok", cited=[1]), rewrite="Nimbo Swim X2 的充电时间")
    history = [HumanMessage("X2 能游泳吗"), AIMessage("可以"), HumanMessage("那它充电要多久")]
    _, _, retriever = run(llm, [doc(1, "x", 0.9)], history)
    assert retriever.seen == ["Nimbo Swim X2 的充电时间"]


def test_s5_low_score_refuses_without_calling_llm_and_creates_ticket():
    llm = FakeLLM(Answer(answerable=True, answer="编造的答案", cited=[1]))
    out, tickets, _ = run(llm, [doc(1, "无关内容", 0.12)], [HumanMessage("充电盒红灯一直闪是什么意思")], thread_id="th_9")

    assert out["outcome"] == "no_answer"
    assert llm.generate_calls == 0
    assert out["ticket_id"] in out["messages"][-1].content
    assert tickets.tickets[("th_9", "no_answer")]["summary"] == "充电盒红灯一直闪是什么意思"


def test_s5_llm_says_unanswerable_creates_ticket():
    llm = FakeLLM(Answer(answerable=False, answer="", cited=[]))
    out, tickets, _ = run(llm, [doc(1, "相关但没有答案", 0.6)], [HumanMessage("Pro 支持 aptX 吗")])
    assert out["outcome"] == "no_answer"
    assert len(tickets.tickets) == 1


def test_s5_ticket_is_idempotent_per_thread_and_reason():
    tickets = InMemoryTicketService()
    a = asyncio.run(tickets.create("th_1", "no_answer", "q1"))
    b = asyncio.run(tickets.create("th_1", "no_answer", "q2"))
    assert a == b and len(tickets.tickets) == 1


class FlakyLLM(FakeLLM):
    """第一次结构化输出返回 None（模型没调用工具），第二次正常。"""

    def with_structured_output(self, schema, **_):
        def run(_):
            self.generate_calls += 1
            return None if self.generate_calls == 1 else self.answer

        return RunnableLambda(run)


def test_s1_retries_when_structured_output_missing():
    llm = FlakyLLM(Answer(answerable=True, answer="ok", cited=[1]))
    out, _, _ = run(llm, [doc(1, "x", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert out["outcome"] == "answered" and llm.generate_calls == 2


def test_s5_structured_output_always_missing_falls_back_to_ticket():
    llm = FakeLLM(None)
    out, tickets, _ = run(llm, [doc(1, "x", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert out["outcome"] == "no_answer" and len(tickets.tickets) == 1


# ---------- 跨产品比较 ----------

COMPARE, X1Q, X2Q = "X1 和 X2 哪个更轻？", "X1 有多重？", "X2 有多重？"
SPLIT = SubQuestions(questions=[X1Q, X2Q])


def comparing(split=SPLIT, **kw):
    return FakeLLM(compare_answer({"Nimbo Air X1": "X1 26 克", "Nimbo Swim X2": "X2 29 克"}), split=split, **kw)


def compare_answer(quotes: dict[str, str]) -> CompareAnswer:
    return CompareAnswer(quotes=[ProductQuote(product=p, quote=q) for p, q in quotes.items()],
                         answer="X1 更轻。", answerable=True, cited=[1, 3])


@pytest.mark.parametrize(("q", "expected"), [
    (COMPARE, {"x1", "x2"}),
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
    by_query = {X1Q: [doc(1, "X1 26 克", 0.8), doc(9, "两款都有", 0.4)], X2Q: [doc(2, "X2 29 克", 0.8), doc(9, "两款都有", 0.35)]}
    out, _, retriever = run(comparing(), [], [HumanMessage(COMPARE)], by_query=by_query)
    assert sorted(retriever.seen) == [X1Q, X2Q]
    assert [d.id for d in out["docs"]] == ["c1", "c9", "c2"]
    assert out["outcome"] == "answered"
    assert [c["chunk_id"] for c in out["citations"]] == ["c1", "c2"]


@pytest.mark.parametrize("x2_docs", [[doc(2, "无关", 0.1)], []])
def test_compare_refuses_when_one_product_has_no_evidence(x2_docs):
    llm = comparing()
    out, tickets, _ = run(llm, [], [HumanMessage(COMPARE)], by_query={X1Q: [doc(1, "X1 26 克", 0.8)], X2Q: x2_docs})
    assert out["outcome"] == "no_answer" and llm.generate_calls == 0
    assert tickets.tickets[("th_1", "no_answer")]["summary"] == COMPARE


@pytest.mark.parametrize("split", [
    None,
    TimeoutError(),
    SubQuestions(questions=[]),
    SubQuestions(questions=[X1Q]),
    SubQuestions(questions=[X1Q, "X1 多少克？"]),  # 漏了 X2
    SubQuestions(questions=[X1Q, COMPARE]),  # 有一个问了两款
    SubQuestions(questions=[X1Q, X2Q, "X1 多大？", "X2 多大？"]),
])
def test_bad_split_falls_back_to_original_question(split):
    llm = comparing(split)
    out, _, retriever = run(llm, [doc(1, "x", 0.9)], [HumanMessage(COMPARE)])
    assert retriever.seen == [COMPARE] and out["outcome"] == "answered"


def test_three_products_split_into_two_falls_back():
    q = "三款耳机哪个防水等级最高？"
    _, _, retriever = run(comparing(), [doc(1, "x", 0.9)], [HumanMessage(q)])
    assert retriever.seen == [q]


def test_phone_model_named_pro_is_not_split():
    q = "X1 能连 iPhone 15 Pro 吗？"
    out, _, retriever = run(comparing(SubQuestions(questions=[])), [doc(1, "x", 0.9)], [HumanMessage(q)])
    assert retriever.seen == [q] and out["outcome"] == "answered"


def test_ordinary_question_does_not_call_split():
    llm = comparing()
    run(llm, [doc(1, "x", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert llm.split_calls == 0


def test_follow_up_is_split_from_the_rewritten_question():
    history = [HumanMessage("X1 有多重"), AIMessage("26 克"), HumanMessage("那和 X2 比呢")]
    _, _, retriever = run(comparing(rewrite=COMPARE), [doc(1, "x", 0.9)], history)
    assert sorted(retriever.seen) == [X1Q, X2Q]


def test_compare_answer_requires_evidence_for_every_product():
    llm = comparing()
    run(llm, [doc(1, "x", 0.9)], [HumanMessage(COMPARE)])
    system, question = llm.answer_prompts[0]
    assert ANSWER_COMPARE in system.content
    assert question.content == COMPARE  # 仍用原问题，不是子问题


def test_ordinary_answer_prompt_is_unchanged():
    llm = comparing()
    run(llm, [doc(1, "资料正文", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert llm.answer_prompts[0][0].content == ANSWER_PROMPT.format(memory="", context="[1] 资料正文")


def test_split_retries_once_when_structured_output_missing():
    llm = comparing()
    outputs = [None, SPLIT]
    llm.with_structured_output = lambda schema, **_: RunnableLambda(
        lambda _: outputs.pop(0) if schema is SubQuestions else llm.answer)
    _, _, retriever = run(llm, [doc(1, "x", 0.9)], [HumanMessage(COMPARE)])
    assert sorted(retriever.seen) == [X1Q, X2Q]


BY_PRODUCT = {X1Q: [doc(1, "| 重量 | 26 克 |\n| 蓝牙版本 | 5.3 |", 0.8)], X2Q: [doc(2, "| 重量 | 29 克 |", 0.8)]}


@pytest.mark.parametrize(("quotes", "outcome"), [
    ({"Nimbo Air X1": "| 重量 | 26 克 |", "Nimbo Swim X2": "重量：29 克"}, "answered"),  # 表格符号、标点不影响
    ({"X1": "重量 26 克；蓝牙版本 5.3", "X2": "重量 29 克"}, "answered"),  # 摘了几处
    ({"Nimbo Air X1": "重量 26 克"}, "no_answer"),  # 少一款
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": ""}, "no_answer"),
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "资料里没有提到重量"}, "no_answer"),  # 不是原文
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "重量 26 克"}, "no_answer"),  # 拿另一款的原文充数
])
def test_compare_needs_a_real_quote_for_every_product(quotes, outcome):
    out, _, _ = run(FakeLLM(compare_answer(quotes), split=SPLIT), [], [HumanMessage(COMPARE)], by_query=BY_PRODUCT)
    assert out["outcome"] == outcome


@pytest.mark.parametrize(("bad_replies", "outcome"), [(1, "answered"), (2, "no_answer")])
def test_malformed_answer_is_retried_then_refused(bad_replies, outcome):
    """模型漏填 answerable 时，解析会抛 ValidationError，不能变成系统错误。"""
    llm = FakeLLM()
    replies = [{"answer": "可以"}] * bad_replies + [{"answer": "可以", "answerable": True, "cited": [1]}]
    llm.with_structured_output = lambda schema, **_: RunnableLambda(lambda _: schema.model_validate(replies.pop(0)))
    out, _, _ = run(llm, [doc(1, "x", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert out["outcome"] == outcome
