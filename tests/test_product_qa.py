"""L0 场景 1、5（无答案部分）的验收测试。模型和检索都用假的，只测图的逻辑。"""

import asyncio

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.product_qa import Answer, QAContext, build_product_qa_graph


class FakeRetriever(BaseRetriever):
    docs: list[Document]
    seen: list[str] = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.seen.append(query)
        return self.docs


class FakeLLM:
    """只实现图用到的两个接口：invoke（改写 query）和 with_structured_output（生成答案）。"""

    def __init__(self, answer: Answer | None = None, rewrite: str = "改写后的问题"):
        self.answer = answer
        self.rewrite = rewrite
        self.generate_calls = 0

    def invoke(self, _messages, config=None):
        return AIMessage(self.rewrite)

    def with_structured_output(self, schema, **_):
        def run(_):
            self.generate_calls += 1
            return self.answer

        return RunnableLambda(run)


def doc(i, text, score, page=1, doc_id="nimbo-swim-x2", section="9. 防水说明与保养"):
    return Document(
        id=f"c{i}",
        page_content=text,
        metadata={"doc_id": doc_id, "title": "Nimbo Swim X2 使用说明书", "section": section, "page": page, "rerank_score": score},
    )


def run(llm, docs, messages, thread_id="th_1"):
    tickets = InMemoryTicketService()
    retriever = FakeRetriever(docs=docs)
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
