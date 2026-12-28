"""一轮对话花了多少：token、耗时、按单价估算的费用（SSE 的 meta 事件）。

单价写在 .env（每百万 token），没填就不给费用，不猜。费用是估算：不算缓存折扣。
"""

import time
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage

from aftersales.config import Settings, get_settings


def _is(name: str, configured: str) -> bool:
    """接口返回的模型名可能带日期后缀，例如 xxx-2026-01-01。"""
    return name == configured or name.startswith(configured + "-")


def cost(usage: dict[str, Any], s: Settings) -> float | None:
    total = 0.0
    for name, u in usage.items():
        # 名字更长的先比，避免一个模型名是另一个的前缀时认错
        for model, price_in, price_out in sorted(  # noqa: B007  找到后 break，循环外要用
                [(s.cheap_model, s.cheap_price_in, s.cheap_price_out),
                 (s.strong_model, s.strong_price_in, s.strong_price_out)], key=lambda x: -len(x[0])):
            if _is(name, model):
                break
        else:
            return None
        if price_in is None or price_out is None:
            return None
        total += (u["input_tokens"] * price_in + u["output_tokens"] * price_out) / 1_000_000
    return round(total, 6) if usage else None


class TurnMeter:
    def __init__(self) -> None:
        self.usage = UsageMetadataCallbackHandler()  # 放进图的 callbacks，子图里的模型调用也会算上
        self.started = time.monotonic()
        self.agent_models: list[str] = []

    def saw_agent_message(self, message) -> None:
        """售后 agent 的模型回复：用来判断强模型是不是降级了。"""
        if isinstance(message, AIMessage) and (name := message.response_metadata.get("model_name")):
            self.agent_models.append(name)

    def result(self, route: str | None) -> dict:
        s, usage = get_settings(), dict(self.usage.usage_metadata)
        return {
            "route": route,
            "models": [{"name": n, "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"]}
                       for n, u in usage.items()],
            "tokens": sum(u["input_tokens"] + u["output_tokens"] for u in usage.values()),
            "cost": cost(usage, s), "currency": s.price_currency,
            "ms": round((time.monotonic() - self.started) * 1000),
            "degraded": any(not _is(n, s.strong_model) and _is(n, s.cheap_model) for n in self.agent_models),
        }
