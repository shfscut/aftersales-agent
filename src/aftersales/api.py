"""HTTP API（FastAPI）。M3 只有审批用得到的接口（D33）。

    uv run python -m aftersales.api     # 或 make api，默认 http://127.0.0.1:8000/docs

发消息返回 SSE：token、tool_start、tool_end、citation、interrupt、error、done。
审批接口要带主管令牌：Authorization: Bearer <SUPERVISOR_TOKEN>（D32）。
"""

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from aftersales.app import build_app
from aftersales.biz.approvals import ApprovalStore
from aftersales.checkpoint import open_checkpointer
from aftersales.config import get_settings
from aftersales.service import Conversations, PgThreads, ThreadBusy

log = logging.getLogger(__name__)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class DecisionIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=500, description="拒绝时会转达给用户")


ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]


def approval_out(a: dict) -> dict:
    return {k: v for k, v in a.items() if k != "interrupt_id"}


class InProcessResume:
    """决定之后在 API 进程里后台恢复会话。第 4 步换成 Redis 队列 + worker。"""

    def __init__(self, conversations: Conversations):
        self.conversations = conversations
        self.tasks: set[asyncio.Task] = set()

    async def __call__(self, approval_id: str) -> None:
        task = asyncio.create_task(self._run(approval_id))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _run(self, approval_id: str) -> None:
        try:
            await self.conversations.resume_approval(approval_id)
        except Exception:
            log.exception("恢复会话失败 approval=%s", approval_id)


def create_api(conversations: Conversations | None = None, *, supervisor_token: str = "",
               enqueue_resume: Callable[[str], Awaitable[None]] | None = None, lifespan=None) -> FastAPI:
    api = FastAPI(title="Nimbo 售后客服", lifespan=lifespan)
    api.state.conversations = conversations
    api.state.enqueue_resume = enqueue_resume

    def get_conversations(request: Request) -> Conversations:
        return request.app.state.conversations

    Conv = Annotated[Conversations, Depends(get_conversations)]

    async def known_thread(thread_id: str, conv: Conv) -> str:
        if not await conv.threads.exists(thread_id):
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

    @api.post("/threads", status_code=201)
    async def create_thread(conv: Conv) -> dict:
        return {"thread_id": await conv.threads.create()}

    @api.get("/threads/{thread_id}/messages")
    async def get_messages(thread_id: Annotated[str, Depends(known_thread)], conv: Conv) -> dict:
        return await conv.history(thread_id)

    @api.post("/threads/{thread_id}/messages")
    async def post_message(body: MessageIn, thread_id: Annotated[str, Depends(locked_thread)], conv: Conv):
        # 图挂起时发新消息会让审批悄悄丢失（D14），必须在进图之前拦住
        if approval := await conv.pending(thread_id):
            raise HTTPException(409, {"message": "退货申请正在等主管审批，暂时不能发新消息",
                                      "approval_id": approval["approval_id"]})

        async def events():
            try:
                async for e in conv.run_turn(thread_id, {"messages": [HumanMessage(body.text)]}):
                    yield {"event": e["event"], "data": json.dumps(e["data"], ensure_ascii=False)}
            except Exception:
                log.exception("处理消息失败 thread=%s", thread_id)
                yield {"event": "error", "data": json.dumps({"message": "系统出错了，请稍后再试"}, ensure_ascii=False)}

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
        await request.app.state.enqueue_resume(approval_id)
        return approval_out(approval)

    return api


@asynccontextmanager
async def lifespan(api: FastAPI):
    s = get_settings()
    async with open_checkpointer() as saver:
        conv = Conversations(app=await build_app(checkpointer=saver), approvals=ApprovalStore(s.psycopg_dsn),
                             threads=PgThreads(s.psycopg_dsn))
        api.state.conversations = conv
        api.state.enqueue_resume = resume = InProcessResume(conv)
        yield
        await asyncio.gather(*resume.tasks)


def main() -> None:
    s = get_settings()
    uvicorn.run(create_api(supervisor_token=s.supervisor_token, lifespan=lifespan), host=s.api_host, port=s.api_port)


if __name__ == "__main__":
    main()
