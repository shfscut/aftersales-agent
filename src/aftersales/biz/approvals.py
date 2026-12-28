"""审批记录：主管要列出待审批列表，只存在 checkpoint 里查不了（D5）。

由 API 进程直接读写，不经过 MCP：审批不是给模型用的工具。
状态 pending → approved / rejected / expired，只能从 pending 改一次，谁先到谁生效。
"""

import uuid
from datetime import timedelta

import psycopg
from psycopg.rows import DictRow, dict_row

EXPIRES_AFTER = timedelta(hours=24)  # D13


class OrderBusy(Exception):
    """这个订单已经有待审批的申请，或进行中的退货单。"""


class ApprovalStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    async def _conn(self) -> psycopg.AsyncConnection[DictRow]:
        return await psycopg.AsyncConnection[DictRow].connect(self.dsn, row_factory=dict_row, autocommit=True)

    async def create(self, *, thread_id: str, interrupt_id: str, order_id: str, reason: str, description: str,
                     expires_after: timedelta = EXPIRES_AFTER) -> dict:
        """按 thread_id + interrupt_id 幂等：API 写到一半崩溃后可以放心补写。订单被占用时抛 OrderBusy。"""
        async with await self._conn() as conn:
            # 不写冲突目标：两个唯一约束（同一次中断、同一订单的 pending）都不报错，再查是哪一种
            cur = await conn.execute(
                """INSERT INTO biz.approvals (approval_id, thread_id, interrupt_id, order_id, reason, description, expires_at)
                   SELECT %(id)s, %(thread)s, %(interrupt)s, %(order)s, %(reason)s, %(description)s, now() + %(ttl)s
                   WHERE NOT EXISTS (SELECT 1 FROM biz.rma WHERE order_id = %(order)s AND status = 'open')
                     AND NOT EXISTS (SELECT 1 FROM biz.approvals  -- 已批准、退货单还没建好
                                     WHERE order_id = %(order)s AND status = 'approved' AND resumed_at IS NULL)
                   ON CONFLICT DO NOTHING RETURNING *""",
                {"id": f"ap_{uuid.uuid4().hex[:8]}", "thread": thread_id, "interrupt": interrupt_id, "order": order_id,
                 "reason": reason, "description": description, "ttl": expires_after},
            )
            if row := await cur.fetchone():
                return row
            cur = await conn.execute("SELECT * FROM biz.approvals WHERE thread_id = %s AND interrupt_id = %s",
                                     (thread_id, interrupt_id))
            if row := await cur.fetchone():
                return row
        raise OrderBusy(order_id)

    async def get(self, approval_id: str) -> dict | None:
        async with await self._conn() as conn:
            cur = await conn.execute("SELECT * FROM biz.approvals WHERE approval_id = %s", (approval_id,))
            return await cur.fetchone()

    async def list_by_status(self, status: str | None = None) -> list[dict]:
        async with await self._conn() as conn:
            cur = await conn.execute(
                "SELECT * FROM biz.approvals WHERE %(s)s::text IS NULL OR status = %(s)s ORDER BY created_at", {"s": status})
            return await cur.fetchall()

    async def decide(self, approval_id: str, *, approve: bool, note: str = "") -> dict | None:
        """主管决定。已经不是 pending（别人先处理了，或已过期）时返回 None。"""
        async with await self._conn() as conn:
            cur = await conn.execute(
                """UPDATE biz.approvals SET status = %s, note = %s, decided_at = now()
                   WHERE approval_id = %s AND status = 'pending' AND expires_at > now() RETURNING *""",
                ("approved" if approve else "rejected", note, approval_id))
            return await cur.fetchone()

    async def expire_due(self) -> list[dict]:
        """把到期的 pending 改成 expired，返回这次改掉的；并发执行时每条只会被返回一次。"""
        async with await self._conn() as conn:
            cur = await conn.execute(
                """UPDATE biz.approvals SET status = 'expired', decided_at = now()
                   WHERE status = 'pending' AND expires_at <= now() RETURNING *""")
            return await cur.fetchall()

    async def mark_resumed(self, approval_id: str) -> None:
        async with await self._conn() as conn:
            await conn.execute("UPDATE biz.approvals SET resumed_at = now() WHERE approval_id = %s", (approval_id,))

    async def list_unresumed(self, older_than: timedelta) -> list[dict]:
        """已经有决定、但会话还没恢复的：入队丢了，或 worker 中途崩溃。"""
        async with await self._conn() as conn:
            cur = await conn.execute(
                """SELECT * FROM biz.approvals
                   WHERE status <> 'pending' AND resumed_at IS NULL AND decided_at < now() - %s""", (older_than,))
            return await cur.fetchall()
