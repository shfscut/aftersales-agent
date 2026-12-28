"""会话的一轮怎么跑：API 和 worker 共用。

一轮 = 把输入交给图 → 流出事件 → 图停在审批前时写审批记录。
同一会话同一时间只能有一轮在跑，用 Postgres 会话级锁保证，api 和 worker 两个进程都遵守。
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command
from psycopg.rows import dict_row

from aftersales.biz.approvals import OrderBusy
from aftersales.metering import TurnMeter

log = logging.getLogger(__name__)

ORDER_BUSY_TEXT = "没有提交：这个订单已经有等待审批的退货申请，或进行中的退货单，不能重复提交。"
EXPIRED_TEXT = "抱歉，你的退货申请超过 24 小时没有审批，这次没有办成。已经帮你转人工客服，工单号 {ticket_id}，客服会尽快联系你。"
RESUME_FAILED_TEXT = "抱歉，退货申请的审批结果处理时出了问题。已经帮你转人工客服，工单号 {ticket_id}，客服会核对后联系你。"
# create_rma 要等审批，模型提出调用时并没有开始执行，不发 tool_start
APPROVAL_TOOLS = {"create_rma"}
HANDED_OFF = {"handed_off", "no_answer"}  # 工具故障、说明书答不上来，都已建工单


class ThreadBusy(Exception):
    """这个会话有一轮正在跑。"""


class PgThreads:
    """用户、会话登记和会话锁。消息和槽位都在 checkpointer 里，这里只有归属和列表要显示的内容。"""

    def __init__(self, dsn: str):
        self.dsn = dsn

    async def _conn(self) -> psycopg.AsyncConnection:
        return await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)

    async def create_user(self) -> str:
        user_id = f"u_{uuid.uuid4().hex}"  # 同样没有登录：谁拿着用户号，谁就能读这份记忆
        async with await self._conn() as conn:
            await conn.execute("INSERT INTO biz.users (user_id) VALUES (%s)", (user_id,))
        return user_id

    async def user_exists(self, user_id: str) -> bool:
        async with await self._conn() as conn:
            cur = await conn.execute("SELECT 1 FROM biz.users WHERE user_id = %s", (user_id,))
            return await cur.fetchone() is not None

    async def owner(self, thread_id: str) -> str | None:
        async with await self._conn() as conn:
            cur = await conn.execute("SELECT user_id FROM biz.threads WHERE thread_id = %s", (thread_id,))
            row = await cur.fetchone()
            return row[0] if row else None

    async def create(self, user_id: str) -> str:
        thread_id = f"th_{uuid.uuid4().hex}"  # 没有登录，会话号本身不能被猜到
        async with await self._conn() as conn:
            await conn.execute("INSERT INTO biz.threads (thread_id, user_id) VALUES (%s, %s)", (thread_id, user_id))
        return thread_id

    async def list(self, user_id: str) -> list[dict]:
        """说过话的会话，最近的在前。"""
        async with await self._conn() as conn:
            cursor = conn.cursor(row_factory=dict_row)
            cur = await cursor.execute(
                """SELECT thread_id, title, status, updated_at FROM biz.threads
                   WHERE user_id = %s AND title IS NOT NULL ORDER BY updated_at DESC LIMIT 100""", (user_id,))
            return await cur.fetchall()

    async def touch(self, thread_id: str, *, title: str | None = None, status: str | None = None) -> None:
        """更新列表信息。标题只写一次。"""
        async with await self._conn() as conn:
            await conn.execute(
                """UPDATE biz.threads SET title = COALESCE(title, %s), status = COALESCE(%s, status), updated_at = now()
                   WHERE thread_id = %s""", (title, status, thread_id))

    async def delete(self, thread_id: str) -> None:
        async with await self._conn() as conn:
            await conn.execute("DELETE FROM biz.threads WHERE thread_id = %s", (thread_id,))

    @asynccontextmanager
    async def lock(self, thread_id: str, wait_s: float = 0) -> AsyncIterator[None]:
        """等 wait_s 秒仍拿不到锁就抛 ThreadBusy。锁跟着连接走，进程崩溃时自动释放。"""
        deadline = time.monotonic() + wait_s
        async with await self._conn() as conn:
            while True:
                cur = await conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (thread_id,))
                if (await cur.fetchone())[0]:  # pyright: ignore[reportOptionalSubscript]
                    break
                if time.monotonic() >= deadline:
                    raise ThreadBusy(thread_id)
                await asyncio.sleep(0.2)
            yield


@dataclass
class Conversations:
    app: Any  # aftersales.app.App
    approvals: Any  # ApprovalStore
    threads: Any  # PgThreads

    async def _state(self, thread_id: str):
        return await self.app.graph.aget_state(self.app.config(thread_id))

    async def _record(self, thread_id: str, interrupt) -> dict:
        [action] = interrupt.value["action_requests"]  # ReturnGate 保证一次只有一个申请
        return await self.approvals.create(
            thread_id=thread_id, interrupt_id=interrupt.id, order_id=action["args"]["order_id"],
            reason=action["args"].get("reason", ""), description=action["description"])

    async def run_turn(self, thread_id: str, graph_input) -> AsyncIterator[dict]:
        """跑一轮，产出 {"event", "data"}。调用方必须先拿到会话锁。"""
        meter = TurnMeter()
        while True:
            async for event in self._stream(thread_id, graph_input, meter):
                yield event
            state = await self._state(thread_id)
            if not state.interrupts:
                break
            interrupt = state.interrupts[0]
            try:
                approval = await self._record(thread_id, interrupt)
            except OrderBusy:
                # 另一个会话先提交了：按拒绝恢复，让模型告诉用户
                graph_input = _resume(interrupt.id, {"type": "reject", "message": ORDER_BUSY_TEXT})
                continue
            yield {"event": "interrupt", "data": {"approval_id": approval["approval_id"]}}
            break
        values = state.values
        if not state.interrupts:
            # 一轮里搜了几次说明书，同一段可能出现几次
            for c in {c["chunk_id"]: c for c in values.get("citations") or []}.values():
                yield {"event": "citation", "data": c}
        await self._changed(thread_id, _status(state))
        yield {"event": "meta", "data": meter.result(values.get("route"))}
        yield {"event": "done", "data": {"status": _status(state), "route": values.get("route"),
                                         "ticket_id": values.get("ticket_id")}}

    async def _changed(self, thread_id: str, status: str) -> None:
        log.info("event=thread_status thread=%s status=%s", thread_id, status)
        await self.threads.touch(thread_id, status=status)

    async def delete(self, thread_id: str) -> None:
        """删除会话和它的对话记录。工单、审批是业务记录，长期记忆属于用户，都保留。调用方必须先拿到会话锁。"""
        await self.app.graph.checkpointer.adelete_thread(thread_id)  # 先删内容：中途失败时会话还在列表里，可以再删
        await self.threads.delete(thread_id)
        log.info("event=thread_deleted thread=%s", thread_id)

    async def _stream(self, thread_id: str, graph_input, meter: TurnMeter) -> AsyncIterator[dict]:
        streamed: set[str | None] = set()  # 已经逐字发过的消息
        context = self.app.context(thread_id, await self.threads.owner(thread_id))
        async for ns, mode, chunk in self.app.graph.astream(
                graph_input, {**self.app.config(thread_id), "callbacks": [meter.usage]}, context=context,
                stream_mode=["messages", "updates"], subgraphs=True):
            if mode == "messages":
                msg, meta = chunk
                # 只有售后 agent 的模型是逐字回复；路由和产品问答是结构化输出，不能直接给用户看
                if isinstance(msg, AIMessageChunk) and meta.get("langgraph_node") == "model" and msg.text:
                    streamed.add(msg.id)
                    yield {"event": "token", "data": {"text": msg.text}}
                continue
            for node, update in chunk.items():
                messages = _messages(update)
                if ns and node == "model":
                    for m in messages:
                        meter.saw_agent_message(m)
                        for c in getattr(m, "tool_calls", []):
                            if c["name"] not in APPROVAL_TOOLS:
                                yield {"event": "tool_start", "data": {"id": c["id"], "name": c["name"]}}
                elif ns and node == "tools":
                    for m in messages:
                        if isinstance(m, ToolMessage):
                            yield {"event": "tool_end", "data": {"id": m.tool_call_id, "name": m.name, "status": m.status}}
                elif not ns and messages and isinstance(messages[-1], AIMessage) and messages[-1].id not in streamed:
                    # 固定话术、产品问答：整段作为一个 token 发出
                    yield {"event": "token", "data": {"text": messages[-1].text}}

    async def pending(self, thread_id: str) -> dict | None:
        """会话在等审批时返回审批记录，否则 None。调用方必须先拿到会话锁。

        图停下后、写审批记录前进程崩溃，记录就缺了：在这里补写。
        """
        state = await self._state(thread_id)
        if not state.interrupts:
            return None
        try:
            return await self._record(thread_id, state.interrupts[0])
        except OrderBusy:
            await self._reject_busy(thread_id, state.interrupts[0].id)
            return None

    async def _reject_busy(self, thread_id: str, interrupt_id: str) -> None:
        async for _ in self.run_turn(thread_id, _resume(interrupt_id, {"type": "reject", "message": ORDER_BUSY_TEXT})):
            pass

    async def resume_approval(self, approval_id: str, *, lock_wait_s: float = 0) -> bool:
        """按审批结果恢复会话。已经恢复过（重复投递）时什么都不做，返回 False。

        中途失败会抛异常，会话仍停在同一个中断上：再调一次会从失败处继续，已执行的工具不会重跑。
        """
        approval = await self._decided(approval_id)
        async with self.threads.lock(approval["thread_id"], wait_s=lock_wait_s):
            if not await self._is_waiting(approval):
                await self.approvals.mark_resumed(approval_id)
                return False
            if approval["status"] == "expired":
                await self._close(approval, "approval_expired", "审批超过 24 小时没有处理", EXPIRED_TEXT)
                return True
            decision = {"type": "approve"} if approval["status"] == "approved" else {
                "type": "reject", "message": f"主管拒绝：{approval['note'] or '未说明原因'}"}
            async for _ in self.run_turn(approval["thread_id"], _resume(approval["interrupt_id"], decision)):
                pass
            await self.approvals.mark_resumed(approval_id)
        return True

    async def give_up(self, approval_id: str, *, lock_wait_s: float = 0) -> None:
        """恢复一直失败：代码建工单并收尾，不能让会话永远停在等审批。"""
        approval = await self._decided(approval_id)
        async with self.threads.lock(approval["thread_id"], wait_s=lock_wait_s):
            if await self._is_waiting(approval):
                result = "已批准，可能已建退货单，请核对" if approval["status"] == "approved" else "未批准"
                await self._close(approval, "resume_failed", f"审批结果（{result}）处理失败", RESUME_FAILED_TEXT)

    async def _decided(self, approval_id: str) -> dict:
        approval = await self.approvals.get(approval_id)
        if approval is None or approval["status"] == "pending":
            raise ValueError(f"审批 {approval_id} 还没有决定")
        return approval

    async def _is_waiting(self, approval: dict) -> bool:
        state = await self._state(approval["thread_id"])
        return approval["interrupt_id"] in [i.id for i in state.interrupts]

    async def _close(self, approval: dict, reason: str, why: str, text: str) -> None:
        """不经过模型：建工单、写固定话术，把停住的 aftersales 节点标记为已完成。"""
        thread_id = approval["thread_id"]
        summary = f"{why}；订单号 {approval['order_id']}；退货原因：{approval['reason']}"
        ticket_id = await self.app.tickets.create(thread_id, reason, summary)
        if ticket_id is None:
            raise RuntimeError("建工单失败")  # 不收尾，等下一次重试或 sweep
        await self.app.graph.aupdate_state(
            self.app.config(thread_id),
            {"messages": [AIMessage(text.format(ticket_id=ticket_id))], "ticket_id": ticket_id, "outcome": "handed_off",
             "order_id": approval["order_id"], "citations": []},
            as_node="aftersales")
        await self._changed(thread_id, "handed_off")
        await self.approvals.mark_resumed(approval["approval_id"])

    async def remember(self, thread_id: str, message_id: str) -> None:
        """从一条用户消息里抽取长期记忆。队列里只放 id，不放用户说的话。"""
        user_id = await self.threads.owner(thread_id)
        if user_id is None:
            return
        messages = (await self._state(thread_id)).values.get("messages", [])
        i = next((i for i, m in enumerate(messages) if m.id == message_id), None)
        if i is None:
            return
        previous = next((m.text for m in reversed(messages[:i]) if isinstance(m, AIMessage) and m.text), "")
        async with self.threads.lock(f"memory:{user_id}", wait_s=30):  # 先读后写，同一用户要排队
            await self.app.memories.learn(user_id, messages[i].text, previous)

    async def history(self, thread_id: str) -> dict:
        state = await self._state(thread_id)
        messages = [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "text": m.text}
                    for m in state.values.get("messages", []) if isinstance(m, (HumanMessage, AIMessage)) and m.text]
        return {"thread_id": thread_id, "status": _status(state), "messages": messages}


def _resume(interrupt_id: str, decision: dict) -> Command:
    return Command(resume={interrupt_id: {"decisions": [decision]}})


def _status(state) -> str:
    if state.interrupts:
        return "waiting_approval"
    return "handed_off" if state.values.get("outcome") in HANDED_OFF else "active"


def _messages(update) -> list:
    updates = update if isinstance(update, list) else [update]
    return [m for u in updates if isinstance(u, dict) for m in u.get("messages") or []]
