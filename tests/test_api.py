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
from langgraph.store.memory import InMemoryStore

from aftersales.api import create_api
from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import AppContext, build_main_graph
from aftersales.memory import Extraction, Memories
from aftersales.service import Conversations, PgThreads, _status
from aftersales.worker import resume_approval
from tests import fakes
from tests.fakes import (
    FakeRetriever,
    FakeStructuredLLM,
    InMemoryApprovalStore,
    InMemoryThreads,
    call,
    fake_mcp_tools,
    scripted,
)

AUTH = {"Authorization": "Bearer secret"}


class World:
    def __init__(self, order_id, approvals, threads):
        self.order_id, self.approvals, self.threads = order_id, approvals, threads
        self.tickets = InMemoryTicketService()
        self.store, self.extractions, self.memory_queue = InMemoryStore(), [], []
        self.saver, self.calls, self.queue, self.slow = InMemorySaver(), [], [], set()
        self.docs = []
        self.headers, self.limited = {}, set()  # 会话 → 建它的用户的请求头；被限流的对象
        self.reply()

    def reply(self, *messages, timeout=0.05):
        """设定模型接下来依次返回什么；同时重建图，等于换了一个进程。"""
        self.model = scripted(*messages)
        agent = build_aftersales_agent(self.model, fake_mcp_tools(slow=self.slow, calls=self.calls),
                                       tool_timeout_s=timeout)
        app = SimpleNamespace(
            tickets=self.tickets,
            graph=build_main_graph(agent, checkpointer=self.saver, store=self.store),
            memories=Memories(self.store, FakeStructuredLLM(self.extractions)),
            config=lambda tid: {"configurable": {"thread_id": tid}},
            context=lambda tid, uid=None: AppContext(thread_id=tid, user_id=uid, router_llm=None, qa_llm=None, retriever=FakeRetriever(docs=self.docs),
                                           tickets=self.tickets))
        self.conv = Conversations(app=app, approvals=self.approvals, threads=self.threads)

        async def enqueue(approval_id):
            self.queue.append(approval_id)

        async def enqueue_memory(thread_id, message_id):
            self.memory_queue.append((thread_id, message_id))

        async def allow(who):
            return who not in self.limited

        self.http = httpx.AsyncClient(base_url="http://t", transport=httpx.ASGITransport(
            create_api(self.conv, supervisor_token="secret", enqueue=enqueue, enqueue_memory=enqueue_memory, allow=allow)))

    def rma(self):
        return AIMessage("", tool_calls=[call("create_rma", {"order_id": self.order_id, "reason": "不想要了"})])

    async def user(self):
        return {"X-User-Id": (await self.http.post("/users")).json()["user_id"]}

    async def thread(self, user=None):
        user = user or await self.user()
        tid = (await self.http.post("/threads", headers=user)).json()["thread_id"]
        self.headers[tid] = user
        return tid

    async def history(self, tid):
        return (await self.http.get(f"/threads/{tid}/messages", headers=self.headers[tid])).json()

    async def send(self, tid, text=None):
        r = await self.http.post(f"/threads/{tid}/messages", json={"text": text or f"订单 {self.order_id} 退货"},
                                 headers=self.headers.get(tid))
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
    users, create_user = [], threads.create_user

    async def tracked():
        users.append(await create_user())
        return users[-1]

    threads.create_user = tracked
    with connect() as conn:
        conn.execute("INSERT INTO biz.orders VALUES (%s, 'u_test', 'Nimbo Pro', 'delivered', current_date, current_date)", (oid,))
        store = ApprovalStore(dsn)

        async def expire(approval_id):
            conn.execute("UPDATE biz.approvals SET status = 'expired', decided_at = now() WHERE approval_id = %s", (approval_id,))

        store.expire = expire
        yield World(oid, store, threads)
        conn.execute("DELETE FROM biz.approvals WHERE order_id = %s", (oid,))
        conn.execute("DELETE FROM biz.orders WHERE order_id = %s", (oid,))
        conn.execute("DELETE FROM biz.threads WHERE user_id = ANY(%s)", (users,))
        conn.execute("DELETE FROM biz.users WHERE user_id = ANY(%s)", (users,))


def test_normal_turn_streams_events_in_order(w):
    async def go():
        tid = await w.thread()
        w.reply(AIMessage("", tool_calls=[call("query_order", {"order_id": w.order_id})]), AIMessage("查到了 你的订单"))
        _, events = await w.send(tid)
        names = [e for e, _ in events]
        assert names[:2] == ["tool_start", "tool_end"] and names[-2:] == ["meta", "done"] and set(names[2:-2]) == {"token"}
        assert "".join(d["text"] for e, d in events if e == "token") == "查到了 你的订单"
        history = await w.history(tid)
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
        assert (await w.history(tid))["status"] == "waiting_approval"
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
        history = await w.history(tid)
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
        history = await w.history(tid)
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
        history = await w.history(tid)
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


def test_s4_memory_reaches_new_thread_and_can_be_deleted(w):
    async def go():
        user = await w.user()
        w.reply(AIMessage("好的"))
        await w.send(await w.thread(user), f"订单 {w.order_id}，我用安卓")
        [(tid, mid)] = w.memory_queue
        w.extractions.append(Extraction(quote="我用安卓", phone_os="android"))
        await w.conv.remember(tid, mid)
        assert (await w.http.get("/memory", headers=user)).json()["phone_os"] == "android"

        async def system_prompt(headers):
            w.reply(AIMessage("好的"))
            await w.send(await w.thread(headers))
            return w.model.seen[0][0].text

        assert "手机系统：安卓" in await system_prompt(user)
        assert "已知用户的情况" not in await system_prompt(await w.user())  # 别的用户看不到
        assert (await w.http.delete("/memory", headers=user)).status_code == 204
        assert "已知用户的情况" not in await system_prompt(user)
    asyncio.run(go())


def test_memory_is_not_written_into_conversation(w):
    async def go():
        user = await w.user()
        await w.conv.app.memories.store.aput((user["X-User-Id"], "profile"), "profile", {"phone_os": "ios"})
        w.reply(AIMessage("好的"))
        tid = await w.thread(user)
        await w.send(tid)
        assert "iPhone" not in str((await w.conv._state(tid)).values)
    asyncio.run(go())


def test_user_id_is_required_and_must_exist(w):
    async def go():
        for headers in ({}, {"X-User-Id": "u_guess"}):
            assert (await w.http.post("/threads", headers=headers)).status_code == 401
            assert (await w.http.get("/memory", headers=headers)).status_code == 401
    asyncio.run(go())


def test_other_users_thread_looks_like_missing(w):
    async def go():
        tid, _ = await w.ask_return()
        stranger = await w.user()
        for headers, code in ((stranger, 404), ({}, 401)):
            url = f"/threads/{tid}/messages"
            assert (await w.http.get(url, headers=headers)).status_code == code
            assert (await w.http.post(url, json={"text": "在吗"}, headers=headers)).status_code == code
            assert (await w.http.delete(f"/threads/{tid}", headers=headers)).status_code == code
        assert (await w.http.get("/threads/th_nope/messages", headers=stranger)).status_code == 404
        assert (await w.http.get("/threads", headers=stranger)).json() == []
    asyncio.run(go())


def test_thread_list_shows_title_status_and_latest_first(w):
    async def go():
        user = await w.user()
        first, second, _unused = [await w.thread(user) for _ in range(3)]
        w.reply(AIMessage("好的"), AIMessage("好的"), w.rma())
        await w.send(first, f"订单 {w.order_id}\n左耳没声音")
        await w.send(second, f"订单 {w.order_id} 好的")
        await w.send(first)
        listed = (await w.http.get("/threads", headers=user)).json()
        assert [(t["thread_id"], t["title"], t["status"]) for t in listed] == [
            (first, f"订单 {w.order_id} 左耳没声音", "waiting_approval"), (second, f"订单 {w.order_id} 好的", "active")]
    asyncio.run(go())


def test_delete_thread_removes_conversation_but_not_while_waiting(w):
    async def go():
        tid, aid = await w.ask_return()
        user = w.headers[tid]
        r = await w.http.delete(f"/threads/{tid}", headers=user)
        assert r.status_code == 409 and r.json()["detail"]["approval_id"] == aid
        w.reply(AIMessage("主管没有批准"))
        await w.decide(aid, "reject")
        assert (await w.http.delete(f"/threads/{tid}", headers=user)).status_code == 409  # 已决定、还没恢复
        await w.conv.resume_approval(aid)
        assert (await w.http.delete(f"/threads/{tid}", headers=user)).status_code == 204
        assert (await w.conv._state(tid)).values == {}
        assert (await w.http.get(f"/threads/{tid}/messages", headers=user)).status_code == 404
        assert (await w.approvals.get(aid))["status"] == "rejected"  # 业务记录保留
    asyncio.run(go())


def test_rate_limit_is_per_user(w):
    async def go():
        tid, other = await w.thread(), await w.thread()
        w.limited.add("user:" + w.headers[tid]["X-User-Id"])
        w.reply(AIMessage("好的"))
        r, _ = await w.send(tid)
        assert r.status_code == 429 and r.headers["retry-after"] == "60"
        assert (await w.send(other))[0].status_code == 200
        w.limited.add("ip:127.0.0.1")
        assert (await w.http.post("/users")).status_code == 429
    asyncio.run(go())


def test_page_only_allows_its_own_script(w):
    async def go():
        r = await w.http.get("/")
        csp = r.headers["content-security-policy"]
        assert r.status_code == 200 and "script-src 'sha256-" in csp and "default-src 'none'" in csp
        assert "innerHTML" not in r.text and "onclick=\"" not in r.text  # 内容一律按纯文本写入
    asyncio.run(go())


def test_repeated_citations_are_sent_once(w):
    async def go():
        search = call("search_manual", {"query": "Nimbo Air X1 一侧没有声音"})
        w.docs = [fakes.manual_doc()]
        w.reply(AIMessage("", tool_calls=[search]), AIMessage("", tool_calls=[{**search, "id": "again"}]), AIMessage("好的"))
        _, events = await w.send(await w.thread())
        assert [d["chunk_id"] for e, d in events if e == "citation"] == ["c_reset"]
    asyncio.run(go())
