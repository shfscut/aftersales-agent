"""模型工厂：按用途（便宜 / 强 / 裁判）取模型，统一走 OpenAI 兼容接口。"""

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from aftersales.config import get_settings

Role = Literal["cheap", "strong", "judge"]


def get_chat_model(role: Role, **kwargs) -> BaseChatModel:
    s = get_settings()
    name = {"cheap": s.cheap_model, "strong": s.strong_model, "judge": s.judge_model}[role]
    return init_chat_model(
        name,
        model_provider="openai",
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        timeout=60,
        max_retries=2,
        stream_usage=True,
        **kwargs,
    )
