"""LangGraph 的两种存储，都放在 Postgres，api 和 worker 共用：

- checkpointer：按 thread_id 存会话。图停下等审批后，另一个进程（worker）才能恢复它
- store：按 user_id 存长期记忆，跨会话

    uv run python -m aftersales.checkpoint     # 建表，make seed-biz 会执行

建表单独执行，不放在启动里：api 和 worker 同时启动会同时跑迁移。
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from aftersales.config import get_settings


@dataclass
class Storage:
    checkpointer: AsyncPostgresSaver
    store: AsyncPostgresStore


@asynccontextmanager
async def open_storage(max_size: int = 10) -> AsyncIterator[Storage]:
    async with AsyncConnectionPool(get_settings().psycopg_dsn, min_size=1, max_size=max_size, open=False,
                                   kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}) as pool:
        yield Storage(AsyncPostgresSaver(pool), AsyncPostgresStore(pool))  # pyright: ignore[reportArgumentType]


async def setup() -> None:
    async with open_storage(max_size=2) as storage:
        await storage.checkpointer.setup()
        await storage.store.setup()


if __name__ == "__main__":
    asyncio.run(setup())
    print("会话表、记忆表就绪")
