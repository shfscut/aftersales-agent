"""所有配置从环境变量或 .env 读取；代码里不写任何地址和 key。"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 对话模型：任何 OpenAI 兼容接口
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    cheap_model: str = "deepseek-v4-flash"
    strong_model: str = "claude-sonnet-5-6"
    judge_model: str = "gpt-5.4"

    # embedding / rerank：硅基流动
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    siliconflow_api_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    database_url: str = "postgresql+psycopg://aftersales:aftersales@localhost:5432/aftersales"
    chunk_table: str = "manual_chunks"

    # 检索参数（用评测集调）
    vector_k: int = 10
    bm25_k: int = 10
    rrf_k: int = 60
    rerank_top_n: int = 4
    no_answer_threshold: float = 0.3


@lru_cache
def get_settings() -> Settings:
    return Settings()
