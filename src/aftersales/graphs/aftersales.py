"""售后 agent：create_agent（强模型）+ MCP 业务工具 + 进程内 search_manual / create_ticket。

    middleware（第一个在最外层）：
      ToolFailureHandoff  awrap_tool_call：每个工具 5s 超时、重试 1 次；仍失败 → 标记 tool_failure
                          abefore_model：发现 tool_failure → 代码建工单 + 固定话术，直接结束，不交给模型
      SlotFiller          awrap_tool_call：从工具参数和结果把订单号、产品、故障、保修结论写进 state
      ModelFallback       强模型失败降级到便宜模型
      ModelCallLimit      防止模型反复调工具死循环

create_rma 在 M2 不挂给 agent（需要 M3 的人工审批）；用户要退换货时 agent 建 return_request 工单。
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, NotRequired

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    hook_config,
)
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool
from langgraph.runtime import Runtime
from langgraph.types import Command

from aftersales.biz.tickets import TicketService, tool_result_json

log = logging.getLogger(__name__)

AGENT_MCP_TOOLS = ("query_order", "check_warranty")  # M3 再加 create_rma

HANDOFF_TEXT = "抱歉，售后系统暂时没有响应，我没法帮你查到准确的信息。已经帮你转人工客服，工单号 {ticket_id}，客服会尽快联系你。"
HANDOFF_TEXT_NO_TICKET = "抱歉，售后系统暂时没有响应，转人工也暂时失败了，请稍后再试或拨打客服热线。"

SYSTEM_PROMPT = """你是 Nimbo 耳机的售后客服，负责故障排查、保修判断、退换货咨询。用简洁的中文回复。

规则：
1. 查订单、判断保修都需要订单号。用户没给订单号时先追问，不要猜，也不要先调用工具。
2. 拿到订单号后，先调用 query_order 确认订单和产品，再调用 check_warranty（issue 填用户描述的故障）。
3. 保修、退换货资格只能以 check_warranty 的结果为准，不要自己算日期。结果里的 exclusions 是不保修的情况，
   用户描述涉及摔坏、进水、拆机时要提醒。
4. 排障步骤必须来自 search_manual 的结果，不要凭经验编；搜索时带上产品名。说明书里没有就直说并建议转人工。
5. 用户要求退货或换货：先说明资格（check_warranty 的结论）和流程，符合条件时调用 create_ticket（reason=return_request）
   提交申请，告诉用户售后主管会在 1 至 2 个工作日内审核。不符合条件时说明原因，不要提交。
6. 用户明确要求转人工时，调用 create_ticket（reason=user_request）。
7. 不要承诺退款金额、到账时间以外的任何政策没写的内容。"""


class AftersalesState(AgentState):
    order_id: NotRequired[str]
    product: NotRequired[str]
    issue: NotRequired[str]
    warranty: NotRequired[dict]
    citations: NotRequired[list[dict]]
    tool_failure: NotRequired[str | None]
    ticket_id: NotRequired[str | None]
    outcome: NotRequired[str]


@dataclass
class AgentContext:
    thread_id: str
    tickets: TicketService
    retriever: BaseRetriever
    no_answer_threshold: float = 0.05


# ---------- 进程内工具 ----------
# runtime 不能写成 ToolRuntime[AgentContext, ...]：@tool 会让 pydantic 给它建 schema，遇到 TicketService（Protocol）会报错


@tool(response_format="content_and_artifact")
async def search_manual(query: str, runtime: ToolRuntime[Any, Any]) -> tuple[str, list[dict]]:
    """检索产品说明书和售后政策，返回相关段落。query 要包含产品名，例如「Nimbo Air X1 一侧没有声音」。"""
    ctx: AgentContext = runtime.context
    docs = await ctx.retriever.ainvoke(query)
    docs = [d for d in docs if d.metadata.get("rerank_score", 1.0) >= ctx.no_answer_threshold]
    if not docs:
        return "说明书里没有找到相关内容。", []
    parts, citations = [], []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        parts.append(f"[{i}] 《{m.get('title')}》{m.get('section')}（第 {m.get('page')} 页）\n{d.page_content}")
        citations.append({"chunk_id": d.id, "title": m.get("title"), "section": m.get("section"), "page": m.get("page")})
    return "\n\n".join(parts), citations


@tool
async def create_ticket(reason: str, summary: str, runtime: ToolRuntime[Any, Any]) -> str:
    """建转人工 / 售后申请工单。reason：return_request（退换货申请）或 user_request（用户要求转人工）；
    summary：一句话说明订单号、产品和问题。"""
    ctx: AgentContext = runtime.context
    ticket_id = await ctx.tickets.create(ctx.thread_id, reason, summary)  # thread_id 由代码注入，不让模型填
    return json.dumps({"ticket_id": ticket_id} if ticket_id else {"error": "工单系统暂时不可用"}, ensure_ascii=False)


# ---------- middleware ----------


class ToolFailureHandoff(AgentMiddleware[AftersalesState, AgentContext]):
    """L4：工具超时 / 异常重试 1 次，仍失败由代码兜底建工单，不让模型自由发挥（D22）。"""

    state_schema = AftersalesState

    def __init__(self, timeout_s: float = 5.0, attempts: int = 2):
        super().__init__()
        self.timeout_s = timeout_s
        self.attempts = attempts

    async def awrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        last: Exception | None = None
        for _ in range(self.attempts):
            try:
                return await asyncio.wait_for(handler(request), timeout=self.timeout_s)
            except Exception as e:  # noqa: BLE001  超时、连接失败、MCP 报错都算
                last = e
                log.warning("工具 %s 调用失败：%r", name, e)
        return Command(update={
            "messages": [ToolMessage(f"{name} 调用失败：{type(last).__name__}", tool_call_id=request.tool_call["id"],
                                     name=name, status="error")],
            "tool_failure": name,
        })

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: AftersalesState, runtime: Runtime[AgentContext]) -> dict[str, Any] | None:
        failed = state.get("tool_failure")
        if not failed:
            return None
        ctx = runtime.context
        summary = f"售后工具 {failed} 调用失败；订单号 {state.get('order_id') or '未知'}；问题：{state.get('issue') or '未记录'}"
        ticket_id = await ctx.tickets.create(ctx.thread_id, "tool_failure", summary)
        text = HANDOFF_TEXT.format(ticket_id=ticket_id) if ticket_id else HANDOFF_TEXT_NO_TICKET
        return {"messages": [AIMessage(text)], "ticket_id": ticket_id, "outcome": "handed_off",
                "tool_failure": None, "jump_to": "end"}


class SlotFiller(AgentMiddleware[AftersalesState, AgentContext]):
    """场景 2 的槽位由代码从工具调用里抽取，不靠模型自报，保证 state 和工具结果一致。"""

    state_schema = AftersalesState

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        if not isinstance(result, ToolMessage) or result.status == "error":
            return result
        name, args = request.tool_call["name"], request.tool_call["args"]
        slots: dict[str, Any] = {}
        if name in ("query_order", "check_warranty"):
            data = tool_result_json(result.content)
            if data.get("found"):
                slots["order_id"] = data["order_id"]
                slots["product"] = data["product"]
            if name == "check_warranty":
                if args.get("issue"):
                    slots["issue"] = args["issue"]
                if data.get("found"):
                    slots["warranty"] = {k: data[k] for k in ("in_warranty", "return_eligible", "exchange_eligible",
                                                               "summary") if k in data}
        elif name == "search_manual" and result.artifact:
            slots["citations"] = [*(request.state.get("citations") or []), *result.artifact]
        elif name == "create_ticket":
            slots["ticket_id"] = tool_result_json(result.content).get("ticket_id")
        if not slots:
            return result
        return Command(update={"messages": [result], **slots})


def build_aftersales_agent(model, mcp_tools: list[BaseTool], fallback_model=None, *, tool_timeout_s: float = 5.0,
                           checkpointer=None):
    tools = [t for t in mcp_tools if t.name in AGENT_MCP_TOOLS]
    missing = set(AGENT_MCP_TOOLS) - {t.name for t in tools}
    if missing:
        raise ValueError(f"MCP server 缺少工具：{missing}")
    middleware: list[AgentMiddleware] = [ToolFailureHandoff(timeout_s=tool_timeout_s), SlotFiller()]
    if fallback_model is not None:
        middleware.append(ModelFallbackMiddleware(fallback_model))
    middleware.append(ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"))
    return create_agent(
        model,
        tools=[*tools, search_manual, create_ticket],
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        state_schema=AftersalesState,
        context_schema=AgentContext,
        checkpointer=checkpointer,
        name="aftersales",
    )
