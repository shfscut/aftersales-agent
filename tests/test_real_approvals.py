"""审批表和 Postgres checkpointer：需要 docker compose 的 Postgres 和 make seed-biz，不调用真实模型。

    uv run pytest -m real tests/test_real_approvals.py
"""

import asyncio
import uuid
from datetime import timedelta
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from aftersales.biz.approvals import ApprovalStore, OrderBusy
from aftersales.biz.db import connect
from aftersales.biz.tickets import InMemoryTicketService
from aftersales.checkpoint import open_storage
from aftersales.config import get_settings
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import AppContext, build_main_graph
from aftersales.mcp_biz.server import BizService
from tests.fakes import FakeRetriever, call, fake_mcp_tools, scripted

pytestmark = pytest.mark.real
store = ApprovalStore(get_settings().psycopg_dsn)


@pytest.fixture
def order():
    """每个测试用自己的订单，结束时只删自己的数据。"""
    oid = f"t{uuid.uuid4().hex[:8]}"
    with connect() as conn:
        conn.execute("INSERT INTO biz.orders VALUES (%s, 'u_test', 'Nimbo Pro', 'delivered', current_date, current_date)", (oid,))
        yield oid
        for table in ("approvals", "rma", "orders"):
            conn.execute(f"DELETE FROM biz.{table} WHERE order_id = %s", (oid,))


def create(order_id, thread="th_a", interrupt="i1", **kw):
    return store.create(thread_id=thread, interrupt_id=interrupt, order_id=order_id, reason="不想要了", description="d", **kw)


def test_create_is_idempotent_per_interrupt(order):
    async def go():
        a, b = await create(order), await create(order)
        assert a["approval_id"] == b["approval_id"] and a["status"] == "pending"
        await store.decide(a["approval_id"], approve=False)
        assert (await create(order))["status"] == "rejected"  # 决定之后补写，也不会变回 pending
    asyncio.run(go())


def test_one_pending_per_order_even_when_concurrent(order):
    async def go():
        out = await asyncio.gather(*(create(order, thread=f"th_{i}") for i in range(5)), return_exceptions=True)
        assert sum(isinstance(o, dict) for o in out) == 1 and sum(isinstance(o, OrderBusy) for o in out) == 4
    asyncio.run(go())


def test_open_rma_blocks_new_approval(order):
    with connect() as conn:
        conn.execute("INSERT INTO biz.rma (rma_id, order_id, reason) VALUES (%s, %s, 'x')", (f"rma_{order}", order))
    with pytest.raises(OrderBusy):
        asyncio.run(create(order))


def test_query_order_shows_pending_return(order):
    async def go():
        service = BizService(get_settings().psycopg_dsn)
        assert (await service.query_order(order))["pending_return"] is None
        a = await create(order)
        assert (await service.query_order(order))["pending_return"]["reason"] == "不想要了"
        await store.decide(a["approval_id"], approve=False)
        assert (await service.query_order(order))["pending_return"] is None
    asyncio.run(go())


def test_approved_but_not_yet_resumed_still_blocks_order(order):
    async def go():
        a = await create(order)
        await store.decide(a["approval_id"], approve=True)
        with pytest.raises(OrderBusy):
            await create(order, thread="th_b")
        await store.mark_resumed(a["approval_id"])
        assert (await create(order, thread="th_b"))["status"] == "pending"
    asyncio.run(go())


def test_only_first_decision_wins(order):
    async def go():
        a = await create(order)
        out = await asyncio.gather(store.decide(a["approval_id"], approve=True), store.decide(a["approval_id"], approve=False))
        assert sum(o is not None for o in out) == 1
        await store.mark_resumed(a["approval_id"])
        await create(order, thread="th_b")  # 已处理的不再占用订单
    asyncio.run(go())


def test_expired_approval_cannot_be_approved_and_expires_once(order):
    async def go():
        a = await create(order, expires_after=timedelta(seconds=-1))
        assert await store.decide(a["approval_id"], approve=True) is None
        out = await asyncio.gather(store.expire_due(), store.expire_due())
        assert [r["approval_id"] for rows in out for r in rows].count(a["approval_id"]) == 1
        assert (await store.get(a["approval_id"]))["status"] == "expired"
    asyncio.run(go())


def test_sweep_requeues_expired_and_stuck_but_not_finished(order):
    """用真实 Redis 的独立库（15），验证入队去重。"""
    from arq import create_pool
    from arq.connections import RedisSettings

    from aftersales import worker

    async def go():
        redis = await create_pool(RedisSettings(database=15))
        a = await create(order, expires_after=timedelta(seconds=-1))
        key = f"resume:{a['approval_id']}"

        async def queued():
            return [j.job_id for j in await redis.queued_jobs()].count(key)

        ctx = {"redis": redis, "conversations": SimpleNamespace(approvals=store)}
        try:
            await worker.sweep(ctx)
            assert (await store.get(a["approval_id"]))["status"] == "expired" and await queued() == 1
            with connect() as conn:  # 决定了很久还没恢复
                conn.execute("UPDATE biz.approvals SET decided_at = now() - interval '1 hour' WHERE order_id = %s", (order,))
            await worker.sweep(ctx)
            assert await queued() == 1  # 已在队列里，不重复
            await redis.delete("arq:queue", f"arq:job:{key}")  # 队列丢了
            await worker.sweep(ctx)
            assert await queued() == 1
            await store.mark_resumed(a["approval_id"])
            await redis.delete("arq:queue", f"arq:job:{key}")
            await worker.sweep(ctx)
            assert await queued() == 0
        finally:
            await redis.delete("arq:queue", f"arq:job:{key}")
            await redis.aclose()
    asyncio.run(go())


def test_interrupt_survives_in_postgres():
    """停下和恢复各用自己的连接池、图和事件循环，只靠 Postgres 传递状态。"""
    tid = f"test-{uuid.uuid4().hex[:8]}"
    cfg, calls = {"configurable": {"thread_id": tid}}, []

    async def run(graph_input, reply):
        async with open_storage() as storage:
            agent = build_aftersales_agent(scripted(reply), fake_mcp_tools(calls=calls))
            graph = build_main_graph(agent, checkpointer=storage.checkpointer)
            ctx = AppContext(thread_id=tid, router_llm=None, qa_llm=None, retriever=FakeRetriever(),
                             tickets=InMemoryTicketService())
            out = await graph.ainvoke(graph_input, cfg, context=ctx)
            return out, (await graph.aget_state(cfg)).interrupts

    async def cleanup():
        async with open_storage() as storage:
            await storage.checkpointer.adelete_thread(tid)

    try:
        rma = AIMessage("", tool_calls=[call("create_rma", {"order_id": "1002", "reason": "不想要了"})])
        _, [it] = asyncio.run(run({"messages": [HumanMessage("订单 1002 退货")]}, rma))
        assert "create_rma" not in calls
        out, left = asyncio.run(run(Command(resume={it.id: {"decisions": [{"type": "approve"}]}}), AIMessage("好了")))
        assert calls.count("create_rma") == 1 and left == () and out["order_id"] == "1002"
    finally:
        asyncio.run(cleanup())
