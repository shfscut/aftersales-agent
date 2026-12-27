"""L0 场景 3：退货在 create_rma 之前停下，主管批准才执行，拒绝不执行。模型和工具都是假的。"""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import AppContext, build_main_graph
from tests.fakes import FakeRetriever, call, fake_mcp_tools, scripted

CFG = {"configurable": {"thread_id": "th_3"}}


def rma(order_id="1002", id="rma_1"):
    return call("create_rma", {"order_id": order_id, "reason": "不想要了"}, id=id)


class Session:
    """每次 send / resume 都新建图，只共用 checkpointer：等于在另一个进程里恢复。"""

    def __init__(self, slow=frozenset()):
        self.saver, self.calls, self.slow = InMemorySaver(), [], slow
        self.tickets = InMemoryTicketService()

    def _invoke(self, graph_input, *replies):
        self.model = scripted(*replies)
        agent = build_aftersales_agent(self.model, fake_mcp_tools(slow=self.slow, calls=self.calls), tool_timeout_s=0.05)
        graph = build_main_graph(agent, checkpointer=self.saver)
        ctx = AppContext(thread_id="th_3", router_llm=None, qa_llm=None, retriever=FakeRetriever(), tickets=self.tickets)

        async def go():
            out = await graph.ainvoke(graph_input, CFG, context=ctx)
            return out, (await graph.aget_state(CFG)).interrupts

        return asyncio.run(go())

    def send(self, text, *replies):
        return self._invoke({"messages": [HumanMessage(text)]}, *replies)

    def resume(self, interrupt, decision, *replies):
        return self._invoke(Command(resume={interrupt.id: {"decisions": [decision]}}), *replies)


def test_s3_stops_before_create_rma_and_describes_the_request():
    s = Session()
    _, interrupts = s.send("订单 1002 不想要了，退货", AIMessage("", tool_calls=[rma()]))
    assert "create_rma" not in s.calls
    [request] = interrupts[0].value["action_requests"]
    assert request["args"] == {"order_id": "1002", "reason": "不想要了"}
    assert "Nimbo Pro" in request["description"] and "可七天无理由退货" in request["description"]


def test_s3_approve_creates_rma_once_and_keeps_slots():
    s = Session()
    _, [it] = s.send("订单 1002 退货", AIMessage("", tool_calls=[rma()]))
    out, left = s.resume(it, {"type": "approve"}, AIMessage("退货单 rma_x 已建好。"))
    assert s.calls.count("create_rma") == 1 and left == ()
    assert out["order_id"] == "1002" and out["messages"][-1].content == "退货单 rma_x 已建好。"
    s.resume(it, {"type": "approve"})  # 队列重复投递
    assert s.calls.count("create_rma") == 1


def test_s3_reject_never_creates_rma_and_tells_the_model_why():
    s = Session()
    _, [it] = s.send("订单 1002 退货", AIMessage("", tool_calls=[rma()]))
    out, _ = s.resume(it, {"type": "reject", "message": "主管拒绝：包装不全"}, AIMessage("主管没有批准。"))
    assert "create_rma" not in s.calls
    assert any(isinstance(m, ToolMessage) and "包装不全" in m.content for m in s.model.seen[0])
    assert out["messages"][-1].content == "主管没有批准。"


@pytest.mark.parametrize("order_id, text", [("1001", "已过退换货期限"), ("9999", "没有这个订单号")])
def test_ineligible_return_is_blocked_by_code_without_approval(order_id, text):
    s = Session()
    out, interrupts = s.send(f"订单 {order_id} 退货", AIMessage("", tool_calls=[rma(order_id)]), AIMessage("不能退。"))
    assert interrupts == () and "create_rma" not in s.calls
    assert any(isinstance(m, ToolMessage) and text in m.content for m in out["messages"])


def test_only_one_return_per_request():
    s = Session()
    _, [it] = s.send("订单 1002 退货", AIMessage("", tool_calls=[rma(id="a"), rma(id="b")]))
    assert len(it.value["action_requests"]) == 1
    s.resume(it, {"type": "approve"}, AIMessage("好了"))
    assert s.calls.count("create_rma") == 1


def test_eligibility_check_failure_hands_off_instead_of_asking_for_approval():
    s = Session(slow={"check_warranty"})
    out, interrupts = s.send("订单 1002 退货", AIMessage("", tool_calls=[rma()]))
    assert interrupts == () and "create_rma" not in s.calls
    assert out["outcome"] == "handed_off"
    assert "订单号 1002" in s.tickets.tickets[("th_3", "tool_failure")]["summary"]


def test_create_rma_failure_after_approval_hands_off():
    s = Session(slow={"create_rma"})
    _, [it] = s.send("订单 1002 退货", AIMessage("", tool_calls=[rma()]))
    out, _ = s.resume(it, {"type": "approve"})
    assert out["outcome"] == "handed_off" and "create_rma" in json.dumps(
        [t["summary"] for t in s.tickets.tickets.values()], ensure_ascii=False)
