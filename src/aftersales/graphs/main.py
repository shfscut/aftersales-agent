"""顶层图：router（规则 → 便宜模型）→ product_qa 子图 / aftersales agent / out_of_scope 固定话术。

    START → summarize → router ─┬─ product_qa ──→ END     产品功能、参数、用法、政策条款（不涉及具体订单）
                                ├─ aftersales ──→ END     自己设备的故障、保修、退换货、订单、转人工
                                └─ out_of_scope → END

summarize 平时什么都不做，对话太长时更新摘要；后面的节点只看「摘要 + 没摘要过的原文」。

槽位（订单号、产品、故障、保修结论）存在顶层 state 里，随 checkpointer 跨轮保留；
每轮进入 aftersales 时把槽位带进 agent，出来时把 agent 更新过的槽位写回。
"""

import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from aftersales.biz.tickets import TicketService
from aftersales.graphs.aftersales import AgentContext
from aftersales.graphs.product_qa import QAContext, build_product_qa_graph
from aftersales.memory import load_profile
from aftersales.summary import recent, update_summary

Route = Literal["product_qa", "aftersales", "out_of_scope"]
# [State, Context, Input, Output]：只限定 context；输入带自定义槽位，用 Any 避免误报
AftersalesAgent = CompiledStateGraph[Any, AgentContext, Any, Any]
SLOTS = ("order_id", "product", "issue", "warranty")
MAX_ROUTER_ATTEMPTS = 2
ROUTER_HISTORY = 6  # 路由只看最近几条消息，够判断上下文又省 token

OUT_OF_SCOPE_TEXT = "我是 Nimbo 耳机的售后客服，只能回答 Nimbo 耳机的使用、故障、保修和退换货问题。"

ROUTER_PROMPT = """你是 Nimbo 耳机客服的分流器，根据对话判断用户最后一条消息该交给谁：
- product_qa：说明书和售后政策能直接回答的一般性咨询，不涉及用户自己手上的那副耳机或订单。包括产品参数、功能、
  使用和设置方法、指示灯含义、某个型号出现某种现象的处理方法，以及退货 / 换货 / 保修 / 退款 / 发票等政策条款怎么规定。
  例：「Pro 降噪有几档」「保修需要提供什么凭证」「质量问题换货要多久处理」「X2 连不上蓝牙怎么办」
- aftersales：用户自己的耳机出了问题（「我的耳机……」「我买的……坏了」），需要查订单、判断保修、排障到底；
  或要求办理退货、换货、维修、找人工；或提供了订单号；或在回答客服的追问（例如只发了一个订单号）；
  或在问这次对话里说过的事、处理到哪一步了（「我前面说过……」「刚才的工单号」）。
  例：「订单 2088 的耳机坏了」「我的耳机老是断连」「我要退货」「帮我找个人工客服」
- out_of_scope：和 Nimbo 耳机及其售后无关，包括其他品牌的产品、闲聊、写作、生活服务。
拿不准时：用户在问规定或用法选 product_qa；用户在说自己的耳机坏了、要你替他处理选 aftersales。
{context}"""


# 确定性规则先于模型：带订单号、要找人工的消息一定是售后，不值得冒路由误判的风险，也省一次模型调用
ORDER_ID_RE = re.compile(r"订单(?:号|编号)?\s*(?:是|为)?\s*[:：]?\s*\d{3,}|^\s*\d{4,}\s*$")
HUMAN_RE = re.compile(r"人工")


def rule_route(text: str) -> Route | None:
    if ORDER_ID_RE.search(text) or HUMAN_RE.search(text):
        return "aftersales"
    return None


class RouteDecision(BaseModel):
    route: Route = Field(description="交给哪个分支")


class AppState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    route: Route
    order_id: str
    product: str
    issue: str
    warranty: dict
    citations: list[dict]
    ticket_id: str | None
    outcome: str
    summary: str  # 较早对话的摘要
    summarized_upto: str  # 最后一条已摘要消息的 id


@dataclass
class AppContext:
    thread_id: str
    router_llm: Any
    qa_llm: Any
    retriever: BaseRetriever
    tickets: TicketService
    no_answer_threshold: float = 0.05
    user_id: str | None = None  # 没有就不读长期记忆


def _router_context(state: AppState) -> str:
    lines = []
    if state.get("route"):
        lines.append(f"上一轮交给了：{state['route']}")
    if state.get("order_id"):
        lines.append(f"当前会话正在处理订单 {state['order_id']}（{state.get('product', '')}）的售后问题")
    if state.get("summary"):
        lines.append(f"较早的对话摘要（只用来判断分流）：{state['summary']}")
    return ("\n" + "\n".join(lines)) if lines else ""


async def summarize(state: AppState, runtime: Runtime[AppContext]) -> dict:
    return await update_summary(runtime.context.qa_llm, state["messages"], state.get("summary", ""),
                                state.get("summarized_upto"))


def _earlier(state: AppState) -> str:
    """摘要加上槽位。没有摘要时原文都在，不需要。"""
    if not state.get("summary"):
        return ""
    slots = [f"{name}：{state[k]}" for k, name in (("order_id", "订单号"), ("product", "产品"), ("issue", "故障"))
             if state.get(k)]
    if conclusion := state.get("warranty", {}).get("summary"):
        slots.append(f"保修结论：{conclusion}")
    return "\n".join([*(["当前处理的" + "；".join(slots)] if slots else []), state["summary"]])


async def router(state: AppState, runtime: Runtime[AppContext]) -> dict:
    last = next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    if route := rule_route(last):
        return {"route": route}
    llm = runtime.context.router_llm.with_structured_output(RouteDecision, method="function_calling")
    history = [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage)) and m.content][-ROUTER_HISTORY:]
    prompt = [SystemMessage(ROUTER_PROMPT.format(context=_router_context(state))), *history]
    for _ in range(MAX_ROUTER_ATTEMPTS):
        decision = await llm.ainvoke(prompt)
        if decision is not None:
            return {"route": decision.route}
    # 拿不到结构化结果：会话里已有订单就继续售后，否则按产品问答（有阈值闸门兜底，不会乱答）
    return {"route": "aftersales" if state.get("order_id") else "product_qa"}


def pick_route(state: AppState) -> Route:
    return state["route"]


def _new_messages(before: list, after: list) -> list:
    return after[len(before):]


async def _memory(runtime: Runtime[AppContext]) -> str:
    """每轮现读，不存进 state：用户删除记忆后，旧会话里也不会再出现。"""
    if runtime.store is None or runtime.context.user_id is None:
        return ""
    return (await load_profile(runtime.store, runtime.context.user_id)).as_prompt()


async def product_qa(state: AppState, runtime: Runtime[AppContext]) -> dict:
    ctx = runtime.context
    qa_ctx = QAContext(retriever=ctx.retriever, llm=ctx.qa_llm, tickets=ctx.tickets, thread_id=ctx.thread_id,
                       no_answer_threshold=ctx.no_answer_threshold, memory=await _memory(runtime),
                       earlier=_earlier(state))
    messages = recent(state["messages"], state.get("summarized_upto"))
    out = await _qa_graph.ainvoke({"messages": messages}, context=qa_ctx)
    update = {"messages": _new_messages(messages, out["messages"]), "citations": out.get("citations", []),
              "outcome": out.get("outcome", "answered")}
    if out.get("ticket_id"):
        update["ticket_id"] = out["ticket_id"]
    return update


def make_aftersales_node(agent: AftersalesAgent):
    async def aftersales(state: AppState, runtime: Runtime[AppContext]) -> dict:
        ctx = runtime.context
        agent_ctx = AgentContext(thread_id=ctx.thread_id, tickets=ctx.tickets, retriever=ctx.retriever,
                                 no_answer_threshold=ctx.no_answer_threshold, memory=await _memory(runtime),
                                 earlier=_earlier(state))
        messages = recent(state["messages"], state.get("summarized_upto"))
        slots = {k: state[k] for k in SLOTS if k in state}
        out = await agent.ainvoke({"messages": messages, **slots, "citations": []}, context=agent_ctx)
        update = {k: out[k] for k in SLOTS if out.get(k)}  # agent 里没填的槽位是空值，不写回
        update["messages"] = _new_messages(messages, out["messages"])
        update["citations"] = out.get("citations", [])
        update["outcome"] = out.get("outcome", "answered")
        if out.get("ticket_id"):
            update["ticket_id"] = out["ticket_id"]
        return update

    return aftersales


async def out_of_scope(state: AppState) -> dict:
    return {"messages": [AIMessage(OUT_OF_SCOPE_TEXT)], "citations": [], "outcome": "out_of_scope"}


_qa_graph = build_product_qa_graph()


def build_main_graph(agent: AftersalesAgent, checkpointer=None, store=None):
    g = StateGraph(AppState, context_schema=AppContext)
    g.add_node(summarize)
    g.add_node(router)
    g.add_node(product_qa)
    g.add_node("aftersales", make_aftersales_node(agent))
    g.add_node(out_of_scope)
    g.add_edge(START, "summarize")
    g.add_edge("summarize", "router")
    g.add_conditional_edges("router", pick_route)
    for n in ("product_qa", "aftersales", "out_of_scope"):
        g.add_edge(n, END)
    return g.compile(checkpointer=checkpointer, store=store)
