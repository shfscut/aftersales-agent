"""L0 场景 2（多轮 + 工具）和场景 5（工具超时）的验收测试：模型和 MCP 工具都是假的，只测 agent 的编排逻辑。"""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.aftersales import AgentContext, build_aftersales_agent
from tests.fakes import FakeRetriever, call, fake_mcp_tools, manual_doc, scripted


def run(model, messages, *, slow=frozenset(), state=None, thread_id="th_1"):
    tickets = InMemoryTicketService()
    calls: list[str] = []
    agent = build_aftersales_agent(model, fake_mcp_tools(slow=slow, calls=calls), tool_timeout_s=0.05)
    ctx = AgentContext(thread_id=thread_id, tickets=tickets, retriever=FakeRetriever(docs=[manual_doc()]))
    out = asyncio.run(agent.ainvoke({"messages": messages, **(state or {})}, context=ctx))
    return out, tickets, calls


def test_s2_full_flow_fills_slots_and_cites_manual():
    model = scripted(
        AIMessage("", tool_calls=[call("query_order", {"order_id": "1001"})]),
        AIMessage("", tool_calls=[call("check_warranty", {"order_id": "1001", "issue": "左耳没声音"})]),
        AIMessage("", tool_calls=[call("search_manual", {"query": "Nimbo Air X1 一侧没有声音"})]),
        AIMessage("你的 X1 在保修期内。先试试恢复出厂设置：同时长按两只耳机触控区 10 秒。"),
    )
    out, tickets, calls = run(model, [HumanMessage("左耳没声音"), AIMessage("请提供订单号"), HumanMessage("1001")])

    assert calls == ["query_order", "check_warranty"]
    assert out["order_id"] == "1001"
    assert out["product"] == "Nimbo Air X1"
    assert out["issue"] == "左耳没声音"
    assert out["warranty"]["in_warranty"] is True and out["warranty"]["exchange_eligible"] is False
    assert out["citations"][0]["section"] == "10. 恢复出厂设置"
    assert out["messages"][-1].content.startswith("你的 X1 在保修期内")
    assert tickets.tickets == {}


def test_s2_asks_for_order_id_without_calling_tools():
    model = scripted(AIMessage("麻烦提供一下订单号，我帮你查保修。"))
    out, _, calls = run(model, [HumanMessage("左耳没声音")])
    assert calls == []
    assert not out.get("order_id")
    assert "订单号" in out["messages"][-1].content


def test_s2_unknown_order_does_not_fill_slots():
    model = scripted(AIMessage("", tool_calls=[call("query_order", {"order_id": "9999"})]), AIMessage("没查到这个订单号"))
    out, _, _ = run(model, [HumanMessage("订单 9999 左耳没声音")])
    assert not out.get("order_id")


def test_s5_tool_timeout_hands_off_with_ticket_and_skips_model():
    model = scripted(
        AIMessage("", tool_calls=[call("query_order", {"order_id": "1001"})]),
        AIMessage("这条不应该被用到"),
    )
    out, tickets, calls = run(model, [HumanMessage("订单 1001 左耳没声音")], slow={"query_order"}, thread_id="th_5")

    assert calls == ["query_order", "query_order"]  # 重试 1 次
    assert out["outcome"] == "handed_off"
    ticket = tickets.tickets[("th_5", "tool_failure")]
    assert out["ticket_id"] == ticket["ticket_id"] and ticket["ticket_id"] in out["messages"][-1].content
    assert "query_order" in ticket["summary"]
    assert "订单号 1001" in ticket["summary"]  # 槽位还是空的，订单号取自失败的调用参数
    assert isinstance(out["messages"][-2], ToolMessage) and out["messages"][-2].status == "error"
    assert len(model.seen) == 1  # 失败后不再调用模型


def test_exchange_request_creates_ticket_with_injected_thread_id():
    model = scripted(
        AIMessage("", tool_calls=[call("create_ticket", {"reason": "exchange_request", "summary": "1002 有杂音，换货"})]),
        AIMessage("已提交换货申请，主管会在 1 至 2 个工作日内审核。"),
    )
    out, tickets, _ = run(model, [HumanMessage("我要换货")], thread_id="th_7")
    assert ("th_7", "exchange_request") in tickets.tickets
    assert out["ticket_id"] == tickets.tickets[("th_7", "exchange_request")]["ticket_id"]


def test_parallel_tool_calls_do_not_conflict():
    """两个工具在同一步都写 order_id：没有 reducer 时会抛 InvalidUpdateError。"""
    both = [call("query_order", {"order_id": "1001"}), call("check_warranty", {"order_id": "1001", "issue": "左耳没声音"})]
    out, _, _ = run(scripted(AIMessage("", tool_calls=both), AIMessage("在保修期内")), [HumanMessage("订单 1001 左耳没声音")])
    assert out["order_id"] == "1001" and out["warranty"]["in_warranty"] is True

    searches = [call("search_manual", {"query": "a"}, id="s1"), call("search_manual", {"query": "b"}, id="s2")]
    out, _, _ = run(scripted(AIMessage("", tool_calls=searches), AIMessage("ok")), [HumanMessage("怎么重置")])
    assert len(out["citations"]) == 2


def test_parallel_tool_failures_hand_off_once():
    both = [call("query_order", {"order_id": "1001"}), call("check_warranty", {"order_id": "1001", "issue": "左耳没声音"})]
    out, tickets, _ = run(scripted(AIMessage("", tool_calls=both)), [HumanMessage("订单 1001 左耳没声音")],
                          slow={"query_order", "check_warranty"})
    assert out["outcome"] == "handed_off" and len(tickets.tickets) == 1


class BrokenTickets:
    async def create(self, thread_id, reason, summary):
        return None


def test_s5_ticket_system_also_down_still_replies_without_ticket():
    from aftersales.graphs.aftersales import HANDOFF_TEXT_NO_TICKET

    model = scripted(AIMessage("", tool_calls=[call("query_order", {"order_id": "1001"})]))
    agent = build_aftersales_agent(model, fake_mcp_tools(slow={"query_order"}), tool_timeout_s=0.05)
    ctx = AgentContext(thread_id="th_x", tickets=BrokenTickets(), retriever=FakeRetriever())
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage("订单 1001 没声音")]}, context=ctx))
    assert out["messages"][-1].content == HANDOFF_TEXT_NO_TICKET and out["outcome"] == "handed_off"


def test_mcp_ticket_service_swallows_tool_errors():
    from langchain_core.tools import tool

    from aftersales.biz.tickets import McpTicketService

    @tool
    async def create_ticket(thread_id: str, reason: str, summary: str) -> str:
        """建工单"""
        raise ConnectionError("mcp down")

    assert asyncio.run(McpTicketService(create_ticket).create("th", "no_answer", "q")) is None
