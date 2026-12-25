"""场景 1、5 的真实链路测试：需要 .env 里的模型 key、硅基流动 key，并已执行 make ingest。

    uv run pytest -m real
"""

import asyncio

import pytest
from langchain_core.messages import HumanMessage

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.config import get_settings
from aftersales.graphs.product_qa import QAContext, build_product_qa_graph
from aftersales.llm import get_chat_model
from aftersales.rag.retrievers import build_retriever

pytestmark = pytest.mark.real


@pytest.fixture(scope="module")
def ask():
    retriever = build_retriever("hybrid_rerank")
    llm = get_chat_model("cheap")
    graph = build_product_qa_graph()

    def _ask(q, thread_id="t"):
        tickets = InMemoryTicketService()
        ctx = QAContext(retriever=retriever, llm=llm, tickets=tickets, thread_id=thread_id,
                        no_answer_threshold=get_settings().no_answer_threshold)
        return asyncio.run(graph.ainvoke({"messages": [HumanMessage(q)]}, context=ctx)), tickets

    return _ask


def test_s1_x2_swimming(ask):
    out, tickets = ask("X2 能游泳戴吗？")
    assert out["outcome"] == "answered"
    assert "IP68" in out["messages"][-1].content
    assert any(c["title"].startswith("Nimbo Swim X2") for c in out["citations"])
    assert out["docs"][0].metadata["doc_id"] == "nimbo-swim-x2"
    assert tickets.tickets == {}


def test_s5_no_answer_creates_ticket(ask):
    out, tickets = ask("Pro 充电盒红灯一直闪是什么意思？", thread_id="t5")
    assert out["outcome"] == "no_answer"
    assert ("t5", "no_answer") in tickets.tickets
