"""顶层图：路由分发、跨轮保留槽位（checkpointer），对应 L0 场景 2 的两轮对话。"""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import OUT_OF_SCOPE_TEXT, AppContext, RouteDecision, build_main_graph
from aftersales.graphs.product_qa import Answer
from tests.fakes import FakeRetriever, call, fake_mcp_tools, manual_doc, scripted


class FakeStructuredLLM:
    """按顺序返回结构化结果；路由和产品问答都只用到 with_structured_output。None 模拟模型没调用工具。"""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def with_structured_output(self, schema, **_):
        def run(prompt):
            self.prompts.append(prompt)
            return self.outputs.pop(0)

        async def arun(prompt):
            return run(prompt)

        return RunnableLambda(run, afunc=arun)


def make(agent_model, router_outputs, qa_outputs=()):
    agent = build_aftersales_agent(agent_model, fake_mcp_tools(), tool_timeout_s=0.05)
    graph = build_main_graph(agent, checkpointer=InMemorySaver())
    router = FakeStructuredLLM(*router_outputs)
    ctx = AppContext(thread_id="th_1", router_llm=router, qa_llm=FakeStructuredLLM(*qa_outputs),
                     retriever=FakeRetriever(docs=[manual_doc()]), tickets=InMemoryTicketService())
    cfg = {"configurable": {"thread_id": "th_1"}}

    def turn(text):
        return asyncio.run(graph.ainvoke({"messages": [HumanMessage(text)]}, cfg, context=ctx))

    return turn, router


def test_s2_two_turns_keep_slots_across_checkpoints():
    agent_model = scripted(
        AIMessage("麻烦提供订单号。"),
        AIMessage("", tool_calls=[call("query_order", {"order_id": "1001"})]),
        AIMessage("", tool_calls=[call("check_warranty", {"order_id": "1001", "issue": "左耳没声音"})]),
        AIMessage("", tool_calls=[call("search_manual", {"query": "Nimbo Air X1 一侧没有声音"})]),
        AIMessage("在保修期内，先恢复出厂设置。"),
    )
    turn, router = make(agent_model, [RouteDecision(route="aftersales")])

    first = turn("左耳没声音")
    assert first["route"] == "aftersales" and "order_id" not in first
    assert first["messages"][-1].content == "麻烦提供订单号。"

    second = turn("1001")
    assert second["order_id"] == "1001" and second["product"] == "Nimbo Air X1"
    assert second["issue"] == "左耳没声音" and second["warranty"]["in_warranty"] is True
    assert second["citations"][0]["page"] == 6
    assert second["messages"][-1].content == "在保修期内，先恢复出厂设置。"
    # 第二轮只发了订单号，被规则直接路由，没有调用路由模型
    assert len(router.prompts) == 1


def test_product_question_goes_to_rag_subgraph():
    turn, _ = make(scripted(), [RouteDecision(route="product_qa")],
                   [Answer(answerable=True, answer="长按 10 秒恢复出厂设置。", cited=[1])])
    out = turn("X1 怎么恢复出厂设置")
    assert out["route"] == "product_qa"
    assert out["messages"][-1].content == "长按 10 秒恢复出厂设置。"
    assert out["citations"][0]["chunk_id"] == "c_reset"


def test_out_of_scope_uses_fixed_reply():
    turn, _ = make(scripted(), [RouteDecision(route="out_of_scope")])
    out = turn("帮我写首诗")
    assert out["messages"][-1].content == OUT_OF_SCOPE_TEXT


def test_router_without_structured_output_falls_back_to_product_qa():
    turn, _ = make(scripted(), [None, None], [Answer(answerable=True, answer="ok", cited=[1])])
    assert turn("X1 多重")["route"] == "product_qa"


def test_citations_reset_each_turn():
    agent_model = scripted(AIMessage("请提供订单号"))
    turn, _ = make(agent_model, [RouteDecision(route="product_qa"), RouteDecision(route="aftersales")],
                   [Answer(answerable=True, answer="ok", cited=[1])])
    assert turn("X1 怎么恢复出厂")["citations"]
    assert turn("我的左耳没声音")["citations"] == []


def test_rule_route_order_id_and_human_skip_llm():
    from aftersales.graphs.main import rule_route

    for text in ["订单 1099 的耳机充不进电", "订单号：1001", "1001", "订单号是 2088", "转人工", "帮我找个人工客服"]:
        assert rule_route(text) == "aftersales", text
    for text in ["X2 能在 2 米水深游泳吗", "充电 10 分钟能听多久", "Pro 能连 PS5 吗", "退货审核要多久"]:
        assert rule_route(text) is None, text


def test_rule_routed_message_does_not_call_router_llm():
    agent_model = scripted(AIMessage("好的，已为你转人工。"))
    turn, router = make(agent_model, [])
    assert turn("转人工")["route"] == "aftersales"
    assert router.prompts == []


def test_router_prompt_carries_previous_route_and_order():
    agent_model = scripted(
        AIMessage("", tool_calls=[call("query_order", {"order_id": "1001"})]),
        AIMessage("查到了"),
        AIMessage("建议恢复出厂设置"),
    )
    turn, router = make(agent_model, [RouteDecision(route="aftersales")])
    turn("订单 1001 左耳没声音")
    turn("那要怎么修")
    assert "上一轮交给了：aftersales" in router.prompts[0][0].content
    assert "订单 1001" in router.prompts[0][0].content
