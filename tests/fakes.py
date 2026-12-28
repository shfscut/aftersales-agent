"""测试共用的假模型、假工具。"""

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from datetime import date, timedelta

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableLambda
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool

from aftersales.biz.approvals import OrderBusy
from aftersales.biz.policy import warranty_status
from aftersales.service import ThreadBusy


class ScriptedChatModel(GenericFakeChatModel):
    """按顺序返回预先写好的 AIMessage（可以带 tool_calls）；记录每次收到的消息。"""

    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """父类的流式不支持 tool_calls：这里逐字发文本，最后一块带工具调用。"""
        msg = self._generate(messages).generations[0].message
        id = f"run-{len(self.seen)}-{uuid.uuid4().hex[:6]}"
        chunks = [AIMessageChunk(c, id=id) for c in msg.content]
        chunks.append(AIMessageChunk("", id=id, chunk_position="last", tool_call_chunks=[
            {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
            for i, c in enumerate(msg.tool_calls)]))
        for chunk in chunks:
            g = ChatGenerationChunk(message=chunk)
            if run_manager:
                run_manager.on_llm_new_token(chunk.content, chunk=g)
            yield g


def scripted(*messages: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(messages), seen=[])


class FakeStructuredLLM:
    """按顺序返回结构化结果；None 模拟模型没调用工具。invoke 用于改写问题，返回 rewritten。"""

    def __init__(self, outputs, rewritten="改写后的问题"):
        self.outputs = outputs if isinstance(outputs, list) else list(outputs)
        self.rewritten, self.prompts, self.rewrite_prompts = rewritten, [], []
        self.summary, self.summary_prompts = "摘要", []

    def invoke(self, prompt):
        self.rewrite_prompts.append(prompt)
        return AIMessage(self.rewritten)

    async def ainvoke(self, prompt):  # 摘要
        self.summary_prompts.append(prompt)
        if isinstance(self.summary, Exception):
            raise self.summary
        return AIMessage(self.summary)

    def with_structured_output(self, schema, **_):
        def run(prompt):
            self.prompts.append(prompt)
            return self.outputs.pop(0)

        async def arun(prompt):
            return run(prompt)

        return RunnableLambda(run, afunc=arun)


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


class InMemoryApprovalStore:
    """和 ApprovalStore 同样的规则，不连数据库。"""

    def __init__(self):
        self.rows: dict[str, dict] = {}

    async def create(self, *, thread_id, interrupt_id, order_id, reason, description):
        for r in self.rows.values():
            if (r["thread_id"], r["interrupt_id"]) == (thread_id, interrupt_id):
                return r
        if any(r["order_id"] == order_id and r["status"] == "pending" for r in self.rows.values()):
            raise OrderBusy(order_id)
        aid = f"ap_{len(self.rows) + 1}"
        self.rows[aid] = {"approval_id": aid, "thread_id": thread_id, "interrupt_id": interrupt_id, "order_id": order_id,
                          "reason": reason, "description": description, "status": "pending", "note": "", "resumed_at": None}
        return self.rows[aid]

    async def get(self, approval_id):
        return self.rows.get(approval_id)

    async def list_by_status(self, status=None):
        return [r for r in self.rows.values() if status in (None, r["status"])]

    async def decide(self, approval_id, *, approve, note=""):
        r = self.rows.get(approval_id)
        if r is None or r["status"] != "pending":
            return None
        r |= {"status": "approved" if approve else "rejected", "note": note}
        return r

    async def expire(self, approval_id):
        self.rows[approval_id]["status"] = "expired"

    async def mark_resumed(self, approval_id):
        self.rows[approval_id]["resumed_at"] = "now"


class InMemoryThreads:
    def __init__(self):
        self.ids, self.users, self.locked, self.info = {}, set(), set(), {}

    async def create_user(self):
        self.users.add(uid := f"u_{len(self.users) + 1}")
        return uid

    async def user_exists(self, user_id):
        return user_id in self.users

    async def owner(self, thread_id):
        return self.ids.get(thread_id)

    async def create(self, user_id):
        self.ids[tid := f"th_{len(self.ids) + 1}"] = user_id
        self.info[tid] = {"thread_id": tid, "title": None, "status": "active", "updated_at": 0}
        return tid

    async def list(self, user_id):
        mine = [t for tid, t in self.info.items() if self.ids[tid] == user_id and t["title"]]
        return sorted(mine, key=lambda t: -t["updated_at"])

    async def touch(self, thread_id, *, title=None, status=None):
        t = self.info[thread_id]
        t |= {"title": t["title"] or title, "status": status or t["status"],
              "updated_at": max(x["updated_at"] for x in self.info.values()) + 1}

    async def delete(self, thread_id):
        del self.ids[thread_id], self.info[thread_id]

    @asynccontextmanager
    async def lock(self, thread_id, wait_s=0):
        if thread_id in self.locked:
            raise ThreadBusy(thread_id)
        self.locked.add(thread_id)
        try:
            yield
        finally:
            self.locked.discard(thread_id)
