"""HTTP API（FastAPI）。

    uv run python -m aftersales.api     # 或 make api，页面在 http://127.0.0.1:8000，接口文档在 /docs

发消息返回 SSE：token、tool_start、tool_end、citation、interrupt、meta、error、done。
用户号由 POST /users 生成，之后放在请求头 X-User-Id（D47）。别人的会话一律当作不存在（404）。
审批接口要带主管令牌：Authorization: Bearer <SUPERVISOR_TOKEN>（D32）。
"""

import base64
import hashlib
import json
import logging
import re
import secrets
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from arq import create_pool
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from aftersales.app import build_app
from aftersales.biz.approvals import ApprovalStore
from aftersales.checkpoint import open_storage
from aftersales.config import get_settings
from aftersales.ratelimit import allow
from aftersales.service import Conversations, PgThreads, ThreadBusy
from aftersales.worker import enqueue_remember, enqueue_resume, redis_settings

log = logging.getLogger(__name__)
# pyright: reportInvalidTypeForm=false
TITLE_CHARS = 30
PAGE = (Path(__file__).parent / "static/index.html").read_text(encoding="utf-8")


def _page_headers(page: str) -> dict:
    """只允许页面自带的那段脚本运行（按内容哈希），只允许请求本站。"""
    [script] = re.findall(r"<script>(.*?)</script>", page, re.S)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": f"default-src 'none'; script-src 'sha256-{digest}'; style-src 'unsafe-inline'; "
                                       "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"}


PAGE_HEADERS = _page_headers(PAGE)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class DecisionIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=500, description="拒绝时会转达给用户")


ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]


def approval_out(a: dict) -> dict:
    return {k: v for k, v in a.items() if k != "interrupt_id"}


def create_api(conversations: Conversations | None = None, *, supervisor_token: str = "",
               enqueue: Callable[[str], Awaitable[None]] | None = None,
               enqueue_memory: Callable[[str, str], Awaitable[None]] | None = None,
               allow: Callable[[str], Awaitable[bool]] | None = None, lifespan=None) -> FastAPI:
    api = FastAPI(title="Nimbo 售后客服", lifespan=lifespan)
    api.state.conversations = conversations
    api.state.enqueue = enqueue
    api.state.enqueue_memory = enqueue_memory
    api.state.allow = allow

    def get_conversations(request: Request) -> Conversations:
        return request.app.state.conversations

    Conv = Annotated[Conversations, Depends(get_conversations)]

    async def current_user(conv: Conv, x_user_id: Annotated[str, Header()] = "") -> str:
        if not x_user_id or not await conv.threads.user_exists(x_user_id):
            raise HTTPException(401, "请先用 POST /users 取得用户号，放在请求头 X-User-Id")
        return x_user_id

    User = Annotated[str, Depends(current_user)]

    async def limit(request: Request, who: str) -> None:
        if not await request.app.state.allow(who):
            raise HTTPException(429, "发得太快了，请过一分钟再试", headers={"Retry-After": "60"})

    async def known_thread(thread_id: str, user_id: User, conv: Conv) -> str:
        if await conv.threads.owner(thread_id) != user_id:
            raise HTTPException(404, "没有这个会话")
        return thread_id

    async def locked_thread(thread_id: Annotated[str, Depends(known_thread)], conv: Conv) -> AsyncIterator[str]:
        # 带 yield 的依赖在响应（包括整个 SSE 流）结束后才退出，锁正好覆盖一整轮
        try:
            async with conv.threads.lock(thread_id):
                yield thread_id
        except ThreadBusy:
            raise HTTPException(409, "上一条消息还在处理，请稍后再发") from None

    def supervisor(cred: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]) -> None:
        # 没配置令牌时一律拒绝，不能变成谁都能审批
        if not supervisor_token or cred is None or not secrets.compare_digest(
                cred.credentials.encode(), supervisor_token.encode()):
            raise HTTPException(401, "需要主管令牌", headers={"WWW-Authenticate": "Bearer"})

    def check_not_waiting(approval: dict | None, message: str) -> None:
        if approval:
            raise HTTPException(409, {"message": message, "approval_id": approval["approval_id"]})

    @api.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        return HTMLResponse(PAGE, headers=PAGE_HEADERS)

    @api.post("/users", status_code=201)
    async def create_user(conv: Conv, request: Request) -> dict:
        # 不限的话，换用户号就能绕过每个用户的限流
        await limit(request, f"ip:{request.client.host if request.client else 'unknown'}")
        return {"user_id": await conv.threads.create_user()}

    @api.get("/memory")
    async def get_memory(user_id: User, conv: Conv) -> dict:
        return (await conv.app.memories.get(user_id)).model_dump()

    @api.delete("/memory", status_code=204)
    async def delete_memory(user_id: User, conv: Conv) -> None:
        await conv.app.memories.forget(user_id)

    @api.post("/threads", status_code=201)
    async def create_thread(user_id: User, conv: Conv) -> dict:
        return {"thread_id": await conv.threads.create(user_id)}

    @api.get("/threads")
    async def list_threads(user_id: User, conv: Conv) -> list[dict]:
        return await conv.threads.list(user_id)

    @api.delete("/threads/{thread_id}", status_code=204)
    async def delete_thread(thread_id: Annotated[str, Depends(locked_thread)], conv: Conv) -> None:
        check_not_waiting(await conv.pending(thread_id), "退货申请正在等主管审批，会话暂时不能删除")
        await conv.delete(thread_id)

    @api.get("/threads/{thread_id}/messages")
    async def get_messages(thread_id: Annotated[str, Depends(known_thread)], conv: Conv) -> dict:
        return await conv.history(thread_id)

    @api.post("/threads/{thread_id}/messages")
    async def post_message(body: MessageIn, thread_id: Annotated[str, Depends(locked_thread)], conv: Conv,
                           user_id: User, request: Request):
        await limit(request, f"user:{user_id}")
        # 图挂起时发新消息会让审批悄悄丢失（D14），必须在进图之前拦住
        check_not_waiting(await conv.pending(thread_id), "退货申请正在等主管审批，暂时不能发新消息")
        await conv.threads.touch(thread_id, title=" ".join(body.text.split())[:TITLE_CHARS])

        message = HumanMessage(body.text, id=str(uuid.uuid4()))

        async def events():
            try:
                async for e in conv.run_turn(thread_id, {"messages": [message]}):
                    yield {"event": e["event"], "data": json.dumps(e["data"], ensure_ascii=False)}
            except Exception:
                log.exception("处理消息失败 thread=%s", thread_id)
                yield {"event": "error", "data": json.dumps({"message": "系统出错了，请稍后再试"}, ensure_ascii=False)}
                return
            try:
                await request.app.state.enqueue_memory(thread_id, message.id)
            except Exception:
                log.exception("记忆抽取入队失败，放弃 thread=%s", thread_id)

        return EventSourceResponse(events())

    @api.get("/approvals", dependencies=[Depends(supervisor)])
    async def list_approvals(conv: Conv, status: ApprovalStatus | None = None) -> list[dict]:
        return [approval_out(a) for a in await conv.approvals.list_by_status(status)]

    @api.post("/approvals/{approval_id}/decision", dependencies=[Depends(supervisor)])
    async def decide(approval_id: str, body: DecisionIn, conv: Conv, request: Request) -> dict:
        approval = await conv.approvals.decide(approval_id, approve=body.decision == "approve", note=body.note)
        if approval is None:
            if await conv.approvals.get(approval_id) is None:
                raise HTTPException(404, "没有这条审批")
            raise HTTPException(409, "这条审批已经处理过，或已过期")
        log.info("event=approval_decided approval=%s status=%s", approval_id, approval["status"])
        try:
            await request.app.state.enqueue(approval_id)
        except Exception:  # 决定已经写库，入队失败不影响结果：worker 的 sweep 会补上
            log.exception("入队失败，等 sweep 补上 approval=%s", approval_id)
        return approval_out(approval)

    return api


@asynccontextmanager
async def lifespan(api: FastAPI):
    s = get_settings()
    async with open_storage() as storage:
        conv = Conversations(app=await build_app(storage.checkpointer, storage.store), approvals=ApprovalStore(s.psycopg_dsn),
                             threads=PgThreads(s.psycopg_dsn))
        api.state.conversations = conv
        redis = await create_pool(redis_settings())
        api.state.enqueue = lambda approval_id: enqueue_resume(redis, approval_id)
        api.state.enqueue_memory = lambda thread_id, message_id: enqueue_remember(redis, thread_id, message_id)
        api.state.allow = lambda who: allow(redis, who)
        yield
        await redis.aclose()


def main() -> None:
    s = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(create_api(supervisor_token=s.supervisor_token, lifespan=lifespan), host=s.api_host, port=s.api_port)


if __name__ == "__main__":
    main()
