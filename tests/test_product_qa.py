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
    FeatureAnswer,
    ProductFeature,
    ProductQuote,
    QAContext,
    SubQuestions,
    asks_which_has,
    build_product_qa_graph,
    on_topic,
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


def x1_doc(i, text, score=0.8):
    return doc(i, f"【Nimbo Air X1 使用说明书 > 3. 规格参数】\n{text}", score, doc_id="nimbo-air-x1")


def x2_doc(i, text, score=0.8):
    return doc(i, f"【Nimbo Swim X2 使用说明书 > 3. 规格参数】\n{text}", score)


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
    by_query = {X1Q: [x1_doc(1, "X1 26 克"), x2_doc(9, "其他", 0.4)], X2Q: [x2_doc(2, "X2 29 克"), x2_doc(9, "其他", 0.35)]}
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


BAD_SPLITS = [
    None,
    TimeoutError(),
    SubQuestions(questions=[X1Q]),  # 漏了 X2
    SubQuestions(questions=[X1Q, "X1 多少克？"]),
    SubQuestions(questions=[X1Q, COMPARE]),  # 有一个问了两款
    SubQuestions(questions=[X1Q, X2Q, "X1 多大？", "X2 多大？"]),
]


@pytest.mark.parametrize("split", BAD_SPLITS)
def test_bad_split_searches_original_question_but_stays_strict(split):
    both, only_x1 = [x1_doc(1, "X1 26 克"), x2_doc(2, "X2 29 克")], [x1_doc(1, "X1 26 克")]
    out, _, retriever = run(comparing(split), both, [HumanMessage(COMPARE)])
    assert retriever.seen == [COMPARE] and out["outcome"] == "answered"
    out, _, _ = run(comparing(split), only_x1, [HumanMessage(COMPARE)])
    assert out["outcome"] == "no_answer"


def test_three_products_split_into_two_falls_back():
    q = "三款耳机哪个防水等级最高？"
    _, _, retriever = run(comparing(), [doc(1, "x", 0.9)], [HumanMessage(q)])
    assert retriever.seen == [q]


def test_known_phone_model_named_pro_does_not_look_like_a_comparison():
    assert products_to_compare("X1 能连 iPhone 15 Pro 吗？") == set()
    assert products_to_compare("X1 能连小米 15 Pro 吗") == set()
    assert products_to_compare("X1 能连 MacBook Pro 吗") == set()
    assert products_to_compare("X1 和 X2 哪个连 iPhone 15 Pro Max 更稳？") == {"x1", "x2"}
    assert products_to_compare("iPhone 连 X1 和 Pro 哪个更稳？") == {"x1", "pro"}


@pytest.mark.parametrize("questions", [[], ["X1 能连一加 12 Pro 吗？"]])
def test_model_decides_other_phone_is_not_a_comparison(questions):
    q = "X1 能连一加 12 Pro 吗？"
    out, _, retriever = run(comparing(SubQuestions(questions=questions)), [doc(1, "x", 0.9)], [HumanMessage(q)])
    assert retriever.seen == [q] and out["outcome"] == "answered"


def test_ordinary_question_does_not_call_split():
    llm = comparing()
    run(llm, [doc(1, "x", 0.9)], [HumanMessage("X2 能游泳戴吗？")])
    assert llm.split_calls == 0


def test_follow_up_is_split_from_the_rewritten_question():
    history = [HumanMessage("X1 有多重"), AIMessage("26 克"), HumanMessage("那和 X2 比呢")]
    llm = comparing(rewrite=COMPARE)
    _, _, retriever = run(llm, [doc(1, "x", 0.9)], history)
    assert sorted(retriever.seen) == [X1Q, X2Q]
    assert COMPARE in llm.answer_prompts[0][1].content  # 只给「那和 X2 比呢」，模型不知道比什么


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


X1_SPEC, X2_SPEC = x1_doc(1, "| 重量 | 26 克 |\n| 蓝牙版本 | 5.3 |"), x2_doc(2, "| 重量 | 29 克 |")
BY_PRODUCT = {X1Q: [X1_SPEC, X2_SPEC], X2Q: [X2_SPEC, X1_SPEC]}  # 真实检索里，两个子问题常查到对方的资料


@pytest.mark.parametrize(("quotes", "outcome"), [
    ({"Nimbo Air X1": "| 重量 | 26 克 |", "Nimbo Swim X2": "重量：29 克"}, "answered"),  # 表格符号、标点不影响
    ({"X1": "重量 26 克；蓝牙版本 5.3", "X2": "重量 29 克"}, "answered"),  # 摘了几处
    ({"X1": "[1] 重量 26 克", "X2": "[2] 重量 29 克"}, "answered"),  # 把资料编号也抄了进来
    ({"X1": "Nimbo Air X1 使用说明书 > 3. 规格参数：重量 26 克", "X2": "重量 29 克...其他"}, "answered"),  # 带标题、省略号
    ({"Nimbo Air X1": "重量 26 克"}, "no_answer"),  # 少一款
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": ""}, "no_answer"),
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "资料里没有提到重量"}, "no_answer"),  # 不是原文
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "重量 26 克"}, "no_answer"),  # 拿另一款的原文充数
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "Nimbo Swim X2"}, "no_answer"),  # 只有产品名
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "资料未提及；X2"}, "no_answer"),
    ({"Nimbo Air X1": "重量 26 克", "Nimbo Swim X2": "Nimbo Swim X2 使用说明书 > 3. 规格参数"}, "no_answer"),  # 只有标题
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


def test_policy_text_counts_as_evidence_for_any_product():
    policy = doc(3, "整机保修 1 年", 0.8, doc_id="nimbo-service-policy")
    llm = FakeLLM(compare_answer({"X1": "整机保修 1 年", "X2": "整机保修 1 年"}), split=SPLIT)
    out, _, _ = run(llm, [policy], [HumanMessage("X1 和 X2 哪个保修更久？")])
    assert out["outcome"] == "answered"


@pytest.mark.parametrize("cited", [[], [1], [1, 2]])
def test_compare_always_cites_every_product(cited):
    answer = compare_answer({"X1": "重量 26 克", "X2": "重量 29 克"}).model_copy(update={"cited": cited})
    out, _, _ = run(FakeLLM(answer, split=SPLIT), [], [HumanMessage(COMPARE)], by_query=BY_PRODUCT)
    assert sorted(c["chunk_id"] for c in out["citations"]) == ["c1", "c2"]


BLANK = CompareAnswer(answerable=False)


@pytest.mark.parametrize(("replies", "outcome"), [
    ([BLANK, compare_answer({"X1": "重量 26 克", "X2": "重量 29 克"})], "answered"),
    ([BLANK, BLANK], "no_answer"),
])
def test_blank_compare_answer_is_retried(replies, outcome):
    """资料明明有，模型偶尔一条原文都不摘就说答不了。"""
    llm, left = FakeLLM(), list(replies)
    llm.with_structured_output = lambda schema, **_: RunnableLambda(
        lambda _: SPLIT if schema is SubQuestions else left.pop(0))
    out, _, _ = run(llm, [], [HumanMessage(COMPARE)], by_query=BY_PRODUCT)
    assert out["outcome"] == outcome and not left


def test_empty_split_is_asked_again():
    llm = comparing()
    outputs = [SubQuestions(questions=[]), SPLIT]
    llm.with_structured_output = lambda schema, **_: RunnableLambda(
        lambda _: outputs.pop(0) if schema is SubQuestions else llm.answer)
    _, _, retriever = run(llm, [doc(1, "x", 0.9)], [HumanMessage(COMPARE)])
    assert sorted(retriever.seen) == [X1Q, X2Q]


# --- 哪款有某个功能：只给顾客看核对过的说明书原文，不用模型的结论 ---

WHICH = "哪款支持无线充电？"
F1, F2, FP = "X1 支持无线充电吗？", "X2 支持无线充电吗？", "Pro 支持无线充电吗？"
WHICH_SPLIT = SubQuestions(questions=[F1, F2, FP], which_has=True)
PRO_QI = doc(3, "【Nimbo Pro 使用说明书 > 3. 规格参数】\n| 无线充电 | 支持 Qi 标准 |", 0.9, doc_id="nimbo-pro")
X1_CABLE = x1_doc(1, "没有充电盒，使用磁吸充电线充电。双麦克风，通话降噪")
X2_SILENT = x2_doc(2, "约 2 小时充满", 0.1)  # 低于阈值：这一款没写，不该拦住整个问题
WHICH_DOCS = {F1: [X1_CABLE, PRO_QI], F2: [X2_SILENT], FP: [PRO_QI]}
PRO_YES = ("Pro", "无线充电 | 支持 Qi 标准", True, "Nimbo Pro 支持 Qi 无线充电。")
X1_BLANK, X2_BLANK = ("X1", "", False, ""), ("X2", "", False, "")
PRO_TEXT = "Nimbo Pro 支持，说明书写的是「无线充电：支持 Qi 标准」。"
OTHERS_UNKNOWN = "Nimbo Air X1 和 Nimbo Swim X2 没有查到明确说明，如需确认可以转人工客服。"


def feature_answer(*items):
    return FeatureAnswer(products=[ProductFeature(product=p, quote=q, supported=s, sentence=t) for p, q, s, t in items])


def ask_which(*items, question=WHICH, split=WHICH_SPLIT, by_query=WHICH_DOCS):
    llm = FakeLLM(feature_answer(*items), split=split)
    out, _, _ = run(llm, [], [HumanMessage(question)], by_query=by_query)
    return out


def test_which_product_answers_known_one_and_admits_the_rest():
    out = ask_which(PRO_YES, X1_BLANK, X2_BLANK)
    assert out["messages"][-1].content == PRO_TEXT + OTHERS_UNKNOWN
    assert [c["chunk_id"] for c in out["citations"]] == ["c3"]


@pytest.mark.parametrize("x1", [
    ("X1", "支持 Qi 标准", True, "X1 支持无线充电。"),  # 拿 Pro 的原文充数
    ("X1", "", False, "X1 不支持无线充电。"),
    ("X1", "", True, "只有 X1 支持无线充电。"),
    ("X1", "没有充电盒，使用磁吸充电线充电；支持无线充电", True, "X1 支持无线充电。"),  # 真原文里夹了一句编的
    ("X1", "双麦克风", True, "X1 有双麦克风。"),  # 原文是真的，答的是别的功能
])
def test_which_product_drops_unverified_or_unrelated_items(x1):
    assert ask_which(PRO_YES, x1, X2_BLANK)["messages"][-1].content == PRO_TEXT + OTHERS_UNKNOWN


@pytest.mark.parametrize("supported", [True, False])
def test_which_product_shows_the_quote_not_the_models_conclusion(supported):
    """「没有充电盒」不等于不支持无线充电，用充电线也不等于支持：只引原文。"""
    x1 = ("X1", "没有充电盒，使用磁吸充电线充电", supported, "Nimbo Air X1 的无线充电情况。")
    text = ask_which(PRO_YES, x1, X2_BLANK)["messages"][-1].content
    assert "Nimbo Air X1 的说明书写的是「没有充电盒，使用磁吸充电线充电」。" in text and "X1 支持" not in text


def test_similar_feature_is_never_called_supported():
    x1 = ("X1", "双麦克风，通话降噪", True, "Nimbo Air X1 支持主动降噪。")
    pro = ("Pro", "", False, "")
    text = ask_which(x1, X2_BLANK, pro, question="哪款支持主动降噪？")["messages"][-1].content
    assert text.startswith("Nimbo Air X1 的说明书写的是「双麦克风，通话降噪」。") and "支持" not in text


NO_SWIM = {F1: [x1_doc(1, "X1 不支持游泳，也不能在淋浴时佩戴")], F2: [x2_doc(2, "可以在游泳时佩戴，不能用于潜水")],
           FP: [doc(3, "耳机不能游泳、淋浴佩戴", 0.9, doc_id="nimbo-pro")]}
X1_NO = ("X1", "X1 不支持游泳", False, "X1 不能游泳。")
PRO_NO = ("Pro", "耳机不能游泳", False, "Pro 不能游泳。")


def test_which_product_states_explicit_no_and_keeps_a_yes_with_caveat():
    x2 = ("X2", "可以在游泳时佩戴，不能用于潜水", True, "X2 可以游泳，不能潜水。")
    out = ask_which(X1_NO, x2, PRO_NO, question="哪款能游泳？", by_query=NO_SWIM)
    assert out["messages"][-1].content == (
        "Nimbo Swim X2 的说明书写的是「可以在游泳时佩戴，不能用于潜水」。"
        "Nimbo Air X1 的说明书写的是「X1 不支持游泳」。Nimbo Pro 的说明书写的是「耳机不能游泳」。")
    assert [c["chunk_id"] for c in out["citations"]] == ["c2", "c1", "c3"]


def test_every_product_explicitly_ruled_out_is_still_an_answer():
    split = SubQuestions(questions=[F1, FP], which_has=True)
    out = ask_which(X1_NO, PRO_NO, question="X1 和 Pro 哪个能游泳？", split=split, by_query=NO_SWIM)
    assert out["outcome"] == "answered"


@pytest.mark.parametrize("items", [
    [],
    [X1_BLANK, X2_BLANK, ("Pro", "支持主动降噪", True, "Pro 支持无线充电。")],  # 原文是编的
    [X1_BLANK, X2_BLANK, ("Pro", "支持", True, "Pro 支持无线充电。")],  # 太短，什么都能对上
    [("X1", "没有充电盒", False, "X1 不支持无线充电。"), X2_BLANK, ("Pro", "", False, "")],  # 只排除了一款
])
def test_which_product_refuses_when_nothing_is_confirmed(items):
    assert ask_which(*items)["outcome"] == "no_answer"


def test_which_product_refuses_when_nothing_passes_the_gate():
    low = {F1: [x1_doc(1, "x", 0.1)], F2: [X2_SILENT], FP: []}
    assert ask_which(PRO_YES, X1_BLANK, X2_BLANK, by_query=low)["outcome"] == "no_answer"


@pytest.mark.parametrize("question", [
    "哪款最轻？", "哪款续航更长？", "X1、X2 和 Pro 都支持无线充电吗？",
    "哪款续航长？", "哪款便宜", "哪款充电快一点？", "X1 和 X2 哪个轻？", "哪款音质好呢？",
])
def test_value_questions_are_not_which_has(question):
    assert not asks_which_has(question)


@pytest.mark.parametrize("question", ["哪款有快充？", "哪款能更新固件？", "哪款有低延迟模式？", "X1 和 Pro 哪个支持无线充电？"])
def test_feature_questions_are_which_has(question):
    assert asks_which_has(question)


@pytest.mark.parametrize(("question", "sentence", "same"), [
    ("哪款支持 LE Audio？", "Nimbo Pro 支持 LE Audio。", True),
    ("哪款能不带手机直接听歌？", "Nimbo Swim X2 可以不连手机播放音乐。", True),
    ("Nimbo 哪几款耳机能连两台设备？", "Nimbo Pro 支持同时连接 2 台设备。", True),
    ("哪几款有快充？", "Nimbo Pro 支持快充。", True),
    ("哪款支持主动降噪？", "Nimbo Pro 支持 Qi 无线充电。", False),
    ("哪款耳机支持 NFC？", "Nimbo Pro 耳机支持 LE Audio。", False),
])
def test_on_topic(question, sentence, same):
    assert on_topic(question, sentence) is same


def test_split_is_deterministic_first_then_retries_with_default_sampling():
    """默认随机度下，模型偶尔把「主动降噪」拆成「价格」；用 0 又可能反复拿不到结果，所以只有第一次用 0。"""
    llm, seen = comparing(), []

    def structured(schema, **kw):
        if schema is not SubQuestions:
            return RunnableLambda(lambda _: llm.answer)
        return RunnableLambda(lambda _: seen.append(kw.get("temperature")) or (SPLIT if len(seen) == 2 else None))

    llm.with_structured_output = structured
    _, _, retriever = run(llm, [doc(1, "x", 0.9)], [HumanMessage(COMPARE)])
    assert seen == [0, None] and sorted(retriever.seen) == [X1Q, X2Q]


def test_which_product_treats_a_missing_product_as_not_found():
    assert ask_which(PRO_YES)["messages"][-1].content == PRO_TEXT + OTHERS_UNKNOWN


@pytest.mark.parametrize(("replies", "outcome"), [
    ([feature_answer(X1_BLANK, X2_BLANK), feature_answer(PRO_YES)], "answered"),
    ([feature_answer(X1_BLANK, X2_BLANK)] * 2, "no_answer"),
])
def test_blank_feature_answer_is_retried(replies, outcome):
    llm, left = FakeLLM(), list(replies)
    llm.with_structured_output = lambda schema, **_: RunnableLambda(
        lambda _: WHICH_SPLIT if schema is SubQuestions else left.pop(0))
    out, _, _ = run(llm, [], [HumanMessage(WHICH)], by_query=WHICH_DOCS)
    assert out["outcome"] == outcome and not left


def test_which_product_shows_the_sentence_that_names_the_feature():
    pro = ("Pro", "支持 Qi 标准的产品\n充电盒可以放在 Qi 无线充电板上充电：", True, "Nimbo Pro 支持无线充电。")
    source = doc(3, "支持 Qi 标准的产品。充电盒可以放在 Qi 无线充电板上充电：", 0.9, doc_id="nimbo-pro")
    text = ask_which(pro, by_query={F1: [X1_CABLE], F2: [X2_SILENT], FP: [source]})["messages"][-1].content
    assert text.startswith("Nimbo Pro 支持，说明书写的是「充电盒可以放在 Qi 无线充电板上充电」。")
