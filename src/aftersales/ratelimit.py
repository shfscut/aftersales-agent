"""限流：每个用户每分钟 20 条消息（L4），Redis 按分钟计数。"""

import logging
import time

from redis.asyncio import Redis

log = logging.getLogger(__name__)

PER_MINUTE = 20


async def allow(redis: Redis, who: str, limit: int = PER_MINUTE) -> bool:
    key = f"rate:{who}:{int(time.time() // 60)}"
    try:
        async with redis.pipeline(transaction=True) as p:
            count, _ = await p.incr(key).expire(key, 120).execute()  # pyright: ignore[reportAttributeAccessIssue]
    except Exception:  # Redis 不可用时放行：限流是保护，不能让整个客服停掉
        log.exception("限流计数失败，放行")
        return True
    return count <= limit
