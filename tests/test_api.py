"""HTTP API 和审批流程（L0 场景 3）：模型和工具是假的。

同一套用例跑两遍：memory 平时跑；pg 用真实 Postgres 的审批表和会话锁（uv run pytest -m real tests/test_api.py）。
"""

import asyncio
import json
import uuid
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from arq import Retry
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from aftersales.api import create_api
from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import AppContext, build_main_graph
from aftersales.service import Conversations, PgThreads, _status
from aftersales.worker import resume_approval
from tests import fakes
from tests.fakes import FakeRetriever, InMemoryApprovalStore, InMemoryThreads, call, fake_mcp_tools, scripted

AUTH = {"Authorization": "Bearer secret"}


class World:
    def __init__(self, order_id, approvals, threads):
        self.order_id, self.approvals, self.threads = order_id, approvals, threads
        self.tickets = InMemoryTicketService()
        self.saver, self.calls, self.queue, self.slow = InMemorySaver(), [], [], set()
        self.reply()

    def reply(self, *messages, timeout=0.05):
        """设定模型接下来依次返回什么；同时重建图，等于换了一个进程。"""
        agent = build_aftersales_agent(scripted(*messages), fake_mcp_tools(slow=self.slow, calls=self.calls),
                                       tool_timeout_s=timeout)
        app = SimpleNamespace(
            tickets=self.tickets,
            graph=build_main_graph(agent, checkpointer=self.saver),
            config=lambda tid: {"configurable": {"thread_id": tid}},
            context=lambda tid: AppContext(thread_id=tid, router_llm=None, qa_llm=None, retriever=FakeRetriever(),
                                           tickets=self.tickets))
        self.conv = Conversations(app=app, approvals=self.approvals, threads=self.threads)

        async def enqueue(approval_id):
            self.queue.append(approval_id)

        self.http = httpx.AsyncClient(base_url="http://t", transport=httpx.ASGITransport(
            create_api(self.conv, supervisor_token="secret", enqueue=enqueue)))

    def rma(self):
        return AIMessage("", tool_calls=[call("create_rma", {"order_id": self.order_id, "reason": "不想要了"})])

    async def thread(self):
        return (await self.http.post("/threads")).json()["thread_id"]

    async def send(self, tid, text=None):
        r = await self.http.post(f"/threads/{tid}/messages", json={"text": text or f"订单 {self.order_id} 退货"})
        return r, parse_sse(r.text) if r.status_code == 200 else r.json()

    async def ask_return(self):
        """走到等审批，返回 (thread_id, approval_id)。"""
        tid = await self.thread()
        self.reply(self.rma())
        _, events = await self.send(tid)
        return tid, dict(events)["interrupt"]["approval_id"]

    async def decide(self, aid, decision, note="", headers=AUTH):
        return await self.http.post(f"/approvals/{aid}/decision", json={"decision": decision, "note": note}, headers=headers)


def parse_sse(text):
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line and not line.startswith(":"))
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


@pytest.fixture(params=["memory", pytest.param("pg", marks=pytest.mark.real)])
def w(request, monkeypatch):
    oid = str(uuid.uuid4().int)[:12]
    monkeypatch.setitem(fakes.ORDERS, oid, ("Nimbo Pro", fakes.TODAY - timedelta(days=5)))
    if request.param == "memory":
        yield World(oid, InMemoryApprovalStore(), InMemoryThreads())
        return
    from aftersales.biz.approvals import ApprovalStore
    from aftersales.biz.db import connect
    from aftersales.config import get_settings

    dsn = get_settings().psycopg_dsn
    threads = PgThreads(dsn)
    created, create = [], threads.create

    async def tracked():
        created.append(await create())
        return created[-1]

    threads.create = tracked
    with connect() as conn:
        conn.execute("INSERT INTO biz.orders VALUES (%s, 'u_test', 'Nimbo Pro', 'delivered', current_date, current_date)", (oid,))
        store = ApprovalStore(dsn)

        async def expire(approval_id):
            conn.execute("UPDATE biz.approvals SET status = 'expired', decided_at = now() WHERE approval_id = %s", (approval_id,))

        store.expire = expire
        yield World(oid, store, threads)
        conn.execute("DELETE FROM biz.approvals WHERE order_id = %s", (oid,))
        conn.execute("DELETE FROM biz.orders WHERE order_id = %s", (oid,))
        conn.execute("DELETE FROM biz.threads WHERE thread_id = ANY(%s)", (created,))


def test_normal_turn_streams_events_in_order(w):
    async def go():
        tid = await w.thread()
        w.reply(AIMessage("", tool_calls=[call("query_order", {"order_id": w.order_id})]), AIMessage("查到了 你的订单"))
        _, events = await w.send(tid)
        names = [e for e, _ in events]
        assert names[:2] == ["tool_start", "tool_end"] and names[-1] == "done" and set(names[2:-1]) == {"token"}
        assert "".join(d["text"] for e, d in events if e == "token") == "查到了 你的订单"
        history = (await w.http.get(f"/threads/{tid}/messages")).json()
        assert history["status"] == "active" and [m["role"] for m in history["messages"]] == ["user", "assistant"]
    asyncio.run(go())


def test_fixed_reply_is_sent_as_token(w):
    async def go():
        w.slow = {"query_order"}
        w.reply(AIMessage("", tool_calls=[call("query_order", {"order_id": w.order_id})]))
        _, events = await w.send(await w.thread())
        assert ["转人工" in d["text"] for e, d in events if e == "token"] == [True]
        assert events[-1][1]["status"] == "handed_off"
    asyncio.run(go())


def test_s3_return_waits_then_approve_resumes(w):
    async def go():
        tid, aid = await w.ask_return()
        assert (await w.http.get(f"/threads/{tid}/messages")).json()["status"] == "waiting_approval"
        r, body = await w.send(tid, "在吗")
        assert r.status_code == 409 and body["detail"]["approval_id"] == aid
        listed = (await w.http.get("/approvals?status=pending", headers=AUTH)).json()
        assert "Nimbo Pro" in next(a for a in listed if a["approval_id"] == aid)["description"]

        w.reply(AIMessage("退货单已建好"))
        assert (await w.decide(aid, "approve")).json()["status"] == "approved"
        assert w.queue == [aid] and "create_rma" not in w.calls
        assert await w.conv.resume_approval(aid) is True
        assert await w.conv.resume_approval(aid) is False  # 队列重复投递
        assert w.calls.count("create_rma") == 1 and (await w.approvals.get(aid))["resumed_at"]
        history = (await w.http.get(f"/threads/{tid}/messages")).json()
        assert history["status"] == "active" and history["messages"][-1]["text"] == "退货单已建好"
    asyncio.run(go())


def test_s3_reject_passes_note_and_second_decision_conflicts(w):
    async def go():
        _, aid = await w.ask_return()
        w.reply(AIMessage("主管没有批准"))
        assert (await w.decide(aid, "reject", "包装不全")).status_code == 200
        assert (await w.decide(aid, "approve")).status_code == 409
        await w.conv.resume_approval(aid)
        assert "create_rma" not in w.calls and w.queue == [aid]
        assert (await w.decide("ap_none", "approve")).status_code == 404
    asyncio.run(go())


def test_approval_endpoints_require_supervisor_token(w):
    async def go():
        _, aid = await w.ask_return()
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert (await w.decide(aid, "approve", headers=headers)).status_code == 401
            assert (await w.http.get("/approvals", headers=headers)).status_code == 401
        no_token = httpx.AsyncClient(base_url="http://t", transport=httpx.ASGITransport(create_api(w.conv)))
        assert (await no_token.get("/approvals", headers={"Authorization": "Bearer "})).status_code == 401
        assert (await w.approvals.get(aid))["status"] == "pending"
    asyncio.run(go())


def test_second_thread_for_same_order_is_told_instead_of_waiting(w):
    async def go():
        await w.ask_return()
        other = await w.thread()
        w.reply(w.rma(), AIMessage("这个订单已经在审批了"))
        _, events = await w.send(other)
        names = [e for e, _ in events]
        assert "interrupt" not in names and events[-1][1]["status"] == "active"
        assert "".join(d["text"] for e, d in events if e == "token") == "这个订单已经在审批了"
    asyncio.run(go())


def test_missing_approval_record_is_restored_on_next_message(w):
    """图停下后、写审批记录前崩溃：下一条消息补写记录，并照常拦住。"""
    async def go():
        tid = await w.thread()
        w.reply(w.rma())
        create, w.approvals.create = w.approvals.create, None  # 模拟写库失败
        _, events = await w.send(tid)
        assert events[-1][0] == "error"
        w.approvals.create = create
        r, body = await w.send(tid, "在吗")
        assert r.status_code == 409 and (await w.approvals.get(body["detail"]["approval_id"]))["status"] == "pending"
    asyncio.run(go())


def test_one_turn_at_a_time_and_lock_is_released(w):
    async def go():
        tid = await w.thread()
        w.slow = {"query_order"}
        w.reply(AIMessage("", tool_calls=[call("query_order", {"order_id": w.order_id})]), timeout=0.3)
        first = asyncio.create_task(w.send(tid))
        await asyncio.sleep(0.2)  # 第一条还卡在工具里
        assert (await w.send(tid))[0].status_code == 409
        assert (await first)[0].status_code == 200
        w.reply(AIMessage("好的"))
        assert (await w.send(tid))[0].status_code == 200
    asyncio.run(go())


def test_expired_approval_hands_off_without_model(w):
    async def go():
        tid, aid = await w.ask_return()
        await w.approvals.expire(aid)
        w.reply()  # 模型一次都不能被调用
        assert await w.conv.resume_approval(aid) is True
        history = (await w.http.get(f"/threads/{tid}/messages")).json()
        ticket = w.tickets.tickets[(tid, "approval_expired")]
        assert history["status"] == "handed_off" and ticket["ticket_id"] in history["messages"][-1]["text"]
        assert w.order_id in ticket["summary"] and "create_rma" not in w.calls
        w.reply(AIMessage("好的"))
        assert (await w.send(tid))[0].status_code == 200  # 会话没有卡死
    asyncio.run(go())


def test_worker_retries_from_failure_point_then_succeeds(w):
    async def go():
        tid, aid = await w.ask_return()
        await w.decide(aid, "approve")
        w.reply()  # 退货单建好之后，模型报错
        with pytest.raises(Retry) as e:
            await resume_approval({"conversations": w.conv, "job_try": 1}, aid)
        assert e.value.defer_score == 5000 and (await w.approvals.get(aid))["resumed_at"] is None
        w.reply(AIMessage("退货单已建好"))
        assert await resume_approval({"conversations": w.conv, "job_try": 2}, aid) == "resumed"
        assert w.calls.count("create_rma") == 1
    asyncio.run(go())


def test_worker_gives_up_with_ticket_after_retries(w):
    async def go():
        tid, aid = await w.ask_return()
        await w.decide(aid, "approve")
        w.reply()
        assert await resume_approval({"conversations": w.conv, "job_try": 4}, aid) == "gave_up"
        history = (await w.http.get(f"/threads/{tid}/messages")).json()
        assert history["status"] == "handed_off" and "请核对" in w.tickets.tickets[(tid, "resume_failed")]["summary"]
        assert await resume_approval({"conversations": w.conv, "job_try": 1}, aid) == "already_resumed"
    asyncio.run(go())


def test_decision_survives_queue_outage(w):
    async def go():
        _, aid = await w.ask_return()

        async def broken(_):
            raise ConnectionError("redis down")

        http = httpx.AsyncClient(base_url="http://t", transport=httpx.ASGITransport(
            create_api(w.conv, supervisor_token="secret", enqueue=broken)))
        r = await http.post(f"/approvals/{aid}/decision", json={"decision": "approve"}, headers=AUTH)
        assert r.status_code == 200 and (await w.approvals.get(aid))["status"] == "approved"
    asyncio.run(go())


@pytest.mark.parametrize("outcome, status", [("handed_off", "handed_off"), ("no_answer", "handed_off"), ("answered", "active")])
def test_status_follows_ticket(outcome, status):
    assert _status(SimpleNamespace(interrupts=(), values={"outcome": outcome})) == status


def test_unknown_thread_is_404(w):
    async def go():
        assert (await w.send("th_nope"))[0].status_code == 404
        assert (await w.http.get("/threads/th_nope/messages")).status_code == 404
    asyncio.run(go())
