"""后台 worker（arq + Redis）：主管决定后恢复会话，处理 24 小时过期，抽取长期记忆。

    uv run python -m aftersales.worker     # 或 make worker；需要 Postgres、Redis、MCP server

队列只负责「尽快」，不负责「不丢」：任务丢了（API 写库后崩溃、Redis 清空），
sweep 每分钟会把「已决定、还没恢复」的审批重新入队。恢复本身是幂等的，重复入队没有影响。
"""

import logging
from datetime import timedelta

from arq import Retry, cron, func, run_worker
from arq.connections import ArqRedis, RedisSettings

from aftersales.app import build_app
from aftersales.biz.approvals import ApprovalStore
from aftersales.checkpoint import open_storage
from aftersales.config import get_settings
from aftersales.service import Conversations, PgThreads

log = logging.getLogger(__name__)

RETRIES = 3  # L4：重试 3 次，仍失败就建工单
RETRY_BASE_S = 5  # 5、10、20 秒
LOCK_WAIT_S = 10
REMEMBER_TRIES = 2
SWEEP_AFTER = timedelta(minutes=2)  # 比一轮重试的间隔长，正常情况下不会捞到正在处理的


async def enqueue_resume(redis: ArqRedis, approval_id: str) -> None:
    # 同一审批用同一个 job id：已经在队列里或正在跑时，不会再排一个
    await redis.enqueue_job("resume_approval", approval_id, _job_id=f"resume:{approval_id}")


async def enqueue_remember(redis: ArqRedis, thread_id: str, message_id: str) -> None:
    await redis.enqueue_job("remember", thread_id, message_id, _job_id=f"remember:{message_id}")


async def remember(ctx: dict, thread_id: str, message_id: str) -> None:
    """记忆是锦上添花：重试后仍失败就放弃，保留旧记忆，不建工单、不补偿。"""
    try:
        await ctx["conversations"].remember(thread_id, message_id)
    except Exception as e:
        if ctx["job_try"] >= REMEMBER_TRIES:
            log.warning("记忆抽取放弃 thread=%s：%r", thread_id, e)
            return
        raise Retry(defer=RETRY_BASE_S * ctx["job_try"]) from e


async def resume_approval(ctx: dict, approval_id: str) -> str:
    conv: Conversations = ctx["conversations"]
    try:
        done = await conv.resume_approval(approval_id, lock_wait_s=LOCK_WAIT_S)
        return "resumed" if done else "already_resumed"
    except Exception as e:
        attempt = ctx["job_try"]
        if attempt <= RETRIES:
            log.warning("恢复会话失败，第 %d 次，稍后重试 approval=%s：%r", attempt, approval_id, e)
            raise Retry(defer=RETRY_BASE_S * 2 ** (attempt - 1)) from e
        log.exception("恢复会话重试用尽，转人工 approval=%s", approval_id)
        await conv.give_up(approval_id, lock_wait_s=LOCK_WAIT_S)
        return "gave_up"


async def sweep(ctx: dict) -> int:
    """每分钟：把到期的审批置为 expired，并把该恢复还没恢复的重新入队。"""
    approvals: ApprovalStore = ctx["conversations"].approvals
    expired = await approvals.expire_due()
    stuck = await approvals.list_unresumed(older_than=SWEEP_AFTER)
    ids = {a["approval_id"] for a in [*expired, *stuck]}
    for approval_id in ids:
        await enqueue_resume(ctx["redis"], approval_id)
    if ids:
        log.info("sweep：过期 %d，补入队 %d", len(expired), len(stuck))
    return len(ids)


async def startup(ctx: dict) -> None:
    s = get_settings()
    ctx["storage_cm"] = cm = open_storage()
    storage = await cm.__aenter__()
    ctx["conversations"] = Conversations(app=await build_app(storage.checkpointer, storage.store),
                                         approvals=ApprovalStore(s.psycopg_dsn), threads=PgThreads(s.psycopg_dsn))


async def shutdown(ctx: dict) -> None:
    if cm := ctx.get("storage_cm"):
        await cm.__aexit__(None, None, None)


def redis_settings() -> RedisSettings:
    return RedisSettings.from_dsn(get_settings().redis_url)


class WorkerSettings:
    # keep_result=0：结果留着的话，同一个 job id 在保留期内不能再次入队，sweep 会失效
    functions = [func(resume_approval, keep_result=0, max_tries=RETRIES + 1, timeout=180),
                 func(remember, keep_result=0, max_tries=REMEMBER_TRIES, timeout=120)]
    cron_jobs = [cron(sweep, second=0, run_at_startup=True)]
    on_startup = startup
    on_shutdown = shutdown


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run_worker(WorkerSettings, redis_settings=redis_settings())  # pyright: ignore[reportArgumentType]


if __name__ == "__main__":
    main()
