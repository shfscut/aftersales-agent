"""会话存储：LangGraph checkpointer 放在 Postgres，图停下等审批后，另一个进程（worker）才能恢复它。

    uv run python -m aftersales.checkpoint     # 建表，make seed-biz 会执行

建表单独执行，不放在启动里：api 和 worker 同时启动会同时跑迁移。
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from aftersales.config import get_settings


@asynccontextmanager
async def open_checkpointer(max_size: int = 10) -> AsyncIterator[AsyncPostgresSaver]:
    async with AsyncConnectionPool(get_settings().psycopg_dsn, min_size=1, max_size=max_size, open=False,
                                   kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}) as pool:
        yield AsyncPostgresSaver(pool)


async def setup() -> None:
    async with open_checkpointer(max_size=1) as saver:
        await saver.setup()


if __name__ == "__main__":
    asyncio.run(setup())
    print("checkpoint 表就绪")
