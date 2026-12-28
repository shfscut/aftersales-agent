"""模拟业务库：Postgres `biz` schema（订单、退货单、工单、审批）。

订单、退货单、工单只有 MCP server 进程访问；审批由 API / worker 读写（biz/approvals.py）。

唯一约束（L1）：
- 工单：thread_id + reason
- 退货单：每个订单同时最多一个 open 退货单（部分唯一索引）
- 审批：thread_id + interrupt_id；每个订单同时最多一个 pending（部分唯一索引，D9）
"""

from datetime import date, timedelta

import psycopg
from psycopg.rows import DictRow, dict_row

from aftersales.config import get_settings

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS biz;

CREATE TABLE IF NOT EXISTS biz.orders (
    order_id      text PRIMARY KEY,
    user_id       text NOT NULL,
    product       text NOT NULL,
    status        text NOT NULL,          -- paid / shipped / delivered
    paid_at       date NOT NULL,
    delivered_at  date
);

CREATE TABLE IF NOT EXISTS biz.rma (
    rma_id      text PRIMARY KEY,
    order_id    text NOT NULL REFERENCES biz.orders,
    reason      text NOT NULL,
    status      text NOT NULL DEFAULT 'open',   -- open / closed
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS rma_one_open_per_order ON biz.rma (order_id) WHERE status = 'open';

CREATE TABLE IF NOT EXISTS biz.tickets (
    ticket_id   text PRIMARY KEY,
    thread_id   text NOT NULL,
    reason      text NOT NULL,
    summary     text NOT NULL,
    status      text NOT NULL DEFAULT 'open',   -- open / resolved
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (thread_id, reason)
);

CREATE TABLE IF NOT EXISTS biz.users (
    user_id     text PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS biz.threads (
    thread_id   text PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE biz.threads ADD COLUMN IF NOT EXISTS user_id text REFERENCES biz.users;   -- M4 之前的会话为空，没有记忆
-- 下面三列只给会话列表用；会话的真实状态以 checkpointer 为准
ALTER TABLE biz.threads ADD COLUMN IF NOT EXISTS title text;                  -- 第一条用户消息；为空表示还没说过话
ALTER TABLE biz.threads ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'active';
ALTER TABLE biz.threads ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();
CREATE INDEX IF NOT EXISTS threads_by_user ON biz.threads (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS biz.approvals (
    approval_id   text PRIMARY KEY,
    thread_id     text NOT NULL,
    interrupt_id  text NOT NULL,
    order_id      text NOT NULL REFERENCES biz.orders,
    reason        text NOT NULL,                     -- 用户的退货原因
    description   text NOT NULL,                     -- 给主管看的一句话说明
    status        text NOT NULL DEFAULT 'pending',   -- pending / approved / rejected / expired
    note          text NOT NULL DEFAULT '',          -- 主管填的说明
    created_at    timestamptz NOT NULL DEFAULT now(),
    expires_at    timestamptz NOT NULL,
    decided_at    timestamptz,
    UNIQUE (thread_id, interrupt_id)
);
ALTER TABLE biz.approvals ADD COLUMN IF NOT EXISTS resumed_at timestamptz;   -- 会话已按决定恢复（或已转人工）
CREATE UNIQUE INDEX IF NOT EXISTS approvals_one_pending_per_order ON biz.approvals (order_id) WHERE status = 'pending';
"""

# 签收天数相对「导入当天」计算，评测前重新导入，保证 1001 永远是签收 20 天
SEED_ORDERS = [
    # order_id, user_id, product, status, 付款距今天数, 签收距今天数（None = 未签收）
    ("1001", "u_demo", "Nimbo Air X1", "delivered", 23, 20),
    ("1002", "u_demo", "Nimbo Pro", "delivered", 8, 5),
    ("1003", "u_demo", "Nimbo Swim X2", "delivered", 15, 12),
    ("1004", "u_demo", "Nimbo Pro", "delivered", 403, 400),
    ("1005", "u_demo", "Nimbo Air X1", "shipped", 2, None),
    # 1099：故障注入，MCP server 查询这个订单时会超时，用来测「工具超时转人工」
    ("1099", "u_demo", "Nimbo Pro", "delivered", 33, 30),
]
TIMEOUT_ORDER_ID = "1099"


def connect() -> psycopg.Connection[DictRow]:
    return psycopg.Connection[DictRow].connect(get_settings().psycopg_dsn, row_factory=dict_row, autocommit=True)


def init_and_seed(today: date | None = None) -> None:
    today = today or date.today()
    with connect() as conn:
        conn.execute(SCHEMA)
        for oid, uid, product, status, paid, delivered in SEED_ORDERS:
            conn.execute(
                """INSERT INTO biz.orders VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (order_id) DO UPDATE SET product = EXCLUDED.product, status = EXCLUDED.status,
                       paid_at = EXCLUDED.paid_at, delivered_at = EXCLUDED.delivered_at""",
                (oid, uid, product, status, today - timedelta(days=paid),
                 None if delivered is None else today - timedelta(days=delivered)),
            )


def reset_writes() -> None:
    """评测前清掉退货单、工单和审批，让每次评测从同一状态开始。"""
    with connect() as conn:
        conn.execute("TRUNCATE biz.rma, biz.tickets, biz.approvals")


if __name__ == "__main__":
    init_and_seed()
    print(f"biz schema 就绪，导入 {len(SEED_ORDERS)} 个订单")
