"""会话摘要：什么时候摘要、切在哪里、摘要后回复不丢、失败时退回原文。模型是假的。"""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import AppContext, build_main_graph
from aftersales.summary import KEEP_MESSAGES, TRIGGER_TOKENS, count_tokens, recent, split_old
from tests.fakes import FakeRetriever, FakeStructuredLLM, call, fake_mcp_tools, scripted

LONG = "耳机" * 200  # 约 480 token


def dialog(turns, text=LONG):
    return [m for i in range(turns) for m in (HumanMessage(text, id=f"h{i}"), AIMessage(text, id=f"a{i}"))]


def test_short_dialog_is_not_summarized():
    assert split_old(dialog(3)) == [] and split_old(dialog(30, "好")) == []


def test_split_keeps_recent_messages_and_tool_pairs():
    turn = [HumanMessage(LONG), AIMessage("", tool_calls=[call("query_order", {"order_id": "1001"}, id="c1")]),
            ToolMessage(LONG, tool_call_id="c1", name="query_order"), AIMessage(LONG)]
    messages = dialog(6) + turn * 3
    old = split_old(messages)
    rest = messages[len(old):]
    assert len(rest) >= KEEP_MESSAGES and isinstance(rest[0], HumanMessage)


def test_nothing_to_gain_is_skipped():
    messages = dialog(1, "好") + dialog(5, LONG * 5)  # 很长，但长的都在要保留的最近几条里
    assert count_tokens(messages) > TRIGGER_TOKENS and split_old(messages) == []


def test_recent_falls_back_to_everything_when_marker_is_missing():
    messages = dialog(2)
    assert recent(messages, "a0") == messages[2:] and recent(messages, "没有") == messages


def run(summary, replies, history=dialog(8)):  # noqa: B008  只读，不会被改
    model, qa = scripted(*replies), FakeStructuredLLM([])
    qa.summary = summary
    graph = build_main_graph(build_aftersales_agent(model, fake_mcp_tools(), tool_timeout_s=0.05), checkpointer=InMemorySaver())
    ctx = AppContext(thread_id="t", router_llm=None, qa_llm=qa, retriever=FakeRetriever(), tickets=InMemoryTicketService())
    cfg = {"configurable": {"thread_id": "t"}}

    async def go():
        await graph.aupdate_state(cfg, {"messages": history, "order_id": "1001", "warranty": {"summary": "在保修期内"}}, as_node="out_of_scope")
        return [await graph.ainvoke({"messages": [HumanMessage(f"订单 1001 第 {i} 问")]}, cfg, context=ctx) for i in range(len(replies))]

    return asyncio.run(go()), model, qa


def test_reply_survives_summary_and_history_is_complete():
    outs, model, qa = run("用户的左耳没声音，重置过两次", [AIMessage("第一次回复"), AIMessage("第二次回复")])
    assert [o["messages"][-1].content for o in outs] == ["第一次回复", "第二次回复"]
    assert len(outs[1]["messages"]) == 16 + 4  # 原始消息一条不少
    assert len(qa.summary_prompts) == 1  # 第二轮没有新的长内容，不重复摘要
    seen = model.seen[0]
    assert "重置过两次" in seen[0].text and "订单号：1001" in seen[0].text and "在保修期内" in seen[0].text
    assert len(seen) < 16


def test_summary_failure_uses_original_messages():
    outs, model, _ = run(RuntimeError("超时"), [AIMessage("好的")])
    assert outs[0]["messages"][-1].content == "好的" and "summary" not in outs[0]
    assert len(model.seen[0]) == 1 + 17
