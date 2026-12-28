"""费用、降级判断、限流计数。"""

import asyncio
import uuid

import pytest
from langchain_core.messages import AIMessage

from aftersales import metering
from aftersales.config import Settings, get_settings
from aftersales.metering import TurnMeter, cost
from aftersales.ratelimit import allow

PRICED = Settings(_env_file=None, cheap_model="flash", strong_model="flash-pro", cheap_price_in=1, cheap_price_out=2,
                  strong_price_in=10, strong_price_out=20)
USE = {"input_tokens": 1_000_000, "output_tokens": 500_000}


def test_cost_matches_model_names_with_suffix():
    assert cost({"flash-2026-01-01": USE}, PRICED) == 2
    assert cost({"flash-pro-2026-01-01": USE, "flash": USE}, PRICED) == 22


@pytest.mark.parametrize("usage, settings", [
    ({"flash": USE}, PRICED.model_copy(update={"cheap_price_out": None})),  # 没填单价
    ({"other": USE}, PRICED),  # 不认识的模型
    ({}, PRICED),
])
def test_unknown_price_gives_no_cost(usage, settings):
    assert cost(usage, settings) is None


def test_degraded_only_when_agent_answered_with_cheap_model(monkeypatch):
    monkeypatch.setattr(metering, "get_settings", lambda: PRICED)
    for name, degraded in (("flash-pro", False), ("flash", True)):
        m = TurnMeter()
        m.saw_agent_message(AIMessage("好", response_metadata={"model_name": name}))
        assert m.result("aftersales")["degraded"] is degraded
    assert TurnMeter().result("product_qa")["degraded"] is False


def test_rate_limit_lets_through_when_redis_is_down():
    from redis.asyncio import Redis

    assert asyncio.run(allow(Redis(host="127.0.0.1", port=1), "u")) is True


@pytest.mark.real
def test_rate_limit_counts_in_redis():
    from redis.asyncio import Redis

    async def go():
        async with Redis.from_url(get_settings().redis_url) as r:
            who = f"test:{uuid.uuid4().hex}"
            return [await allow(r, who, limit=2) for _ in range(3)]

    assert asyncio.run(go()).count(True) in (2, 3)  # 恰好跨分钟时会重新计数
