"""测试共用的假模型、假工具。"""

import asyncio
import json
from datetime import date, timedelta

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool

from aftersales.biz.policy import warranty_status


class ScriptedChatModel(GenericFakeChatModel):
    """按顺序返回预先写好的 AIMessage（可以带 tool_calls）；记录每次收到的消息。"""

    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def scripted(*messages: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(messages), seen=[])


def call(name: str, args: dict, id: str | None = None) -> dict:
    return {"name": name, "args": args, "id": id or f"call_{name}", "type": "tool_call"}


TODAY = date(2026, 12, 25)
ORDERS = {"1001": ("Nimbo Air X1", TODAY - timedelta(days=20)), "1002": ("Nimbo Pro", TODAY - timedelta(days=5)),
          "1004": ("Nimbo Pro", TODAY - timedelta(days=400))}


def fake_mcp_tools(slow: set[str] = frozenset(), calls: list | None = None):
    """和 MCP server 同名同参的假工具，返回 JSON 文本（MCP 适配器返回的也是文本）。slow 里的工具会卡住。"""
    calls = calls if calls is not None else []

    async def maybe_hang(name):
        calls.append(name)
        if name in slow:
            await asyncio.sleep(10)

    @tool
    async def query_order(order_id: str) -> str:
        """查订单"""
        await maybe_hang("query_order")
        if order_id not in ORDERS:
            return json.dumps({"found": False, "order_id": order_id})
        product, delivered = ORDERS[order_id]
        return json.dumps({"found": True, "order_id": order_id, "product": product, "status": "delivered",
                           "delivered_at": delivered.isoformat(), "open_rma": None})

    @tool
    async def check_warranty(order_id: str, issue: str) -> str:
        """查保修"""
        await maybe_hang("check_warranty")
        if order_id not in ORDERS:
            return json.dumps({"found": False, "order_id": order_id})
        product, delivered = ORDERS[order_id]
        return json.dumps({"found": True, "order_id": order_id, "product": product, "issue": issue,
                           **warranty_status(delivered, TODAY)}, ensure_ascii=False)

    @tool
    async def create_rma(order_id: str, reason: str) -> str:
        """建退货单"""
        await maybe_hang("create_rma")
        return json.dumps({"created": True, "rma_id": "rma_x"})

    @tool
    async def create_ticket(thread_id: str, reason: str, summary: str) -> str:
        """建工单"""
        return json.dumps({"ticket_id": "tk_mcp"})

    return [query_order, check_warranty, create_rma, create_ticket]


class FakeRetriever(BaseRetriever):
    docs: list[Document] = []
    seen: list[str] = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.seen.append(query)
        return self.docs


def manual_doc(text="恢复出厂设置：同时长按两只耳机触控区 10 秒", score=0.9):
    return Document(id="c_reset", page_content=text, metadata={
        "title": "Nimbo Air X1 使用说明书", "section": "10. 恢复出厂设置", "page": 6, "rerank_score": score})
