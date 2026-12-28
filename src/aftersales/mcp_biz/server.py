"""业务工具 MCP server（FastMCP，streamable HTTP）。

    uv run python -m aftersales.mcp_biz.server   # 默认 http://127.0.0.1:8765/mcp

工具只做确定性的业务读写，不调用模型；审批 interrupt 在 agent 一侧（M3）。
"""

import asyncio
import uuid
from datetime import date

import psycopg
from mcp.server.fastmcp import FastMCP
from psycopg.rows import DictRow, dict_row

from aftersales.biz.db import TIMEOUT_ORDER_ID
from aftersales.biz.policy import warranty_status
from aftersales.config import get_settings

INJECTED_DELAY_S = 30  # 故障注入订单的延迟，远大于客户端 5s 超时


class BizService:
    """工具的实现，和 MCP 协议无关，测试可以直接调用。"""

    def __init__(self, dsn: str, today=date.today):
        self.dsn = dsn
        self.today = today

    async def _conn(self) -> psycopg.AsyncConnection[DictRow]:
        return await psycopg.AsyncConnection[DictRow].connect(self.dsn, row_factory=dict_row, autocommit=True)

    async def _order(self, conn, order_id: str) -> dict | None:
        cur = await conn.execute("SELECT * FROM biz.orders WHERE order_id = %s", (order_id,))
        return await cur.fetchone()

    async def query_order(self, order_id: str) -> dict:
        if order_id == TIMEOUT_ORDER_ID:
            await asyncio.sleep(INJECTED_DELAY_S)
        async with await self._conn() as conn:
            order = await self._order(conn, order_id)
            if order is None:
                return {"found": False, "order_id": order_id, "message": "没有这个订单号，请让用户核对"}
            cur = await conn.execute(
                "SELECT rma_id, reason, created_at FROM biz.rma WHERE order_id = %s AND status = 'open'", (order_id,)
            )
            rma = await cur.fetchone()
            cur = await conn.execute(
                "SELECT reason, created_at FROM biz.approvals WHERE order_id = %s AND status = 'pending'", (order_id,)
            )
            pending = await cur.fetchone()
        return {
            "found": True,
            "order_id": order["order_id"],
            "product": order["product"],
            "status": order["status"],
            "paid_at": order["paid_at"].isoformat(),
            "delivered_at": order["delivered_at"].isoformat() if order["delivered_at"] else None,
            "open_rma": {"rma_id": rma["rma_id"], "reason": rma["reason"]} if rma else None,
            "pending_return": {"reason": pending["reason"], "submitted_at": pending["created_at"].isoformat()}
            if pending else None,
        }

    async def check_warranty(self, order_id: str, issue: str) -> dict:
        async with await self._conn() as conn:
            order = await self._order(conn, order_id)
        if order is None:
            return {"found": False, "order_id": order_id, "message": "没有这个订单号，请让用户核对"}
        return {
            "found": True,
            "order_id": order_id,
            "product": order["product"],
            "issue": issue,
            **warranty_status(order["delivered_at"], self.today()),
        }

    async def create_rma(self, order_id: str, reason: str) -> dict:
        async with await self._conn() as conn:
            if await self._order(conn, order_id) is None:
                return {"created": False, "message": "没有这个订单号"}
            rma_id = f"rma_{uuid.uuid4().hex[:8]}"
            cur = await conn.execute(
                """INSERT INTO biz.rma (rma_id, order_id, reason) VALUES (%s, %s, %s)
                   ON CONFLICT (order_id) WHERE status = 'open' DO NOTHING RETURNING rma_id""",
                (rma_id, order_id, reason),
            )
            if await cur.fetchone():
                return {"created": True, "rma_id": rma_id, "order_id": order_id}
            # 幂等：已有进行中的退货单就返回它，不重复创建
            cur = await conn.execute(
                "SELECT rma_id FROM biz.rma WHERE order_id = %s AND status = 'open'", (order_id,)
            )
            return {"created": False, "rma_id": (await cur.fetchone())["rma_id"], "order_id": order_id,  # pyright: ignore[reportOptionalSubscript]
                    "message": "该订单已有进行中的退货单"}

    async def create_ticket(self, thread_id: str, reason: str, summary: str) -> dict:
        async with await self._conn() as conn:
            cur = await conn.execute(
                """INSERT INTO biz.tickets (ticket_id, thread_id, reason, summary) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (thread_id, reason) DO UPDATE SET summary = biz.tickets.summary
                   RETURNING ticket_id""",
                (f"tk_{uuid.uuid4().hex[:6]}", thread_id, reason, summary),
            )
            return {"ticket_id": (await cur.fetchone())["ticket_id"]}  # pyright: ignore[reportOptionalSubscript]


def build_server(service: BizService, host: str = "127.0.0.1", port: int = 8765) -> FastMCP:
    mcp = FastMCP("nimbo-biz", host=host, port=port, stateless_http=True, json_response=True)

    @mcp.tool()
    async def query_order(order_id: str) -> dict:
        """按订单号查询订单：产品、状态、付款和签收日期，以及该订单是否已有进行中的退货单（open_rma）或等待主管审批的退货申请（pending_return）。"""
        return await service.query_order(order_id)

    @mcp.tool()
    async def check_warranty(order_id: str, issue: str) -> dict:
        """按签收日期计算订单的退货 / 换货 / 保修资格。issue 填用户描述的故障，例如「左耳没声音」。"""
        return await service.check_warranty(order_id, issue)

    @mcp.tool()
    async def create_rma(order_id: str, reason: str) -> dict:
        """为订单创建退货单（需要主管审批后才会被调用）。同一订单已有进行中的退货单时返回已有的。"""
        return await service.create_rma(order_id, reason)

    @mcp.tool()
    async def create_ticket(thread_id: str, reason: str, summary: str) -> dict:
        """建转人工工单。同一会话、同一原因只建一张。reason 用英文短词，例如 no_answer、user_request。"""
        return await service.create_ticket(thread_id, reason, summary)

    return mcp


def main() -> None:
    s = get_settings()
    service = BizService(s.psycopg_dsn)
    build_server(service, host=s.mcp_host, port=s.mcp_port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
