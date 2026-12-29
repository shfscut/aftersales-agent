"""所有配置从环境变量或 .env 读取；代码里不写任何地址和 key。"""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 对话模型：任何 OpenAI 兼容接口
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    cheap_model: str = "deepseek-v4.1-flash"
    strong_model: str = "claude-sonnet-5-6"
    judge_model: str = "gpt-5.4"

    # embedding / rerank：硅基流动
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    siliconflow_api_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    database_url: str = "postgresql+psycopg://aftersales:aftersales@localhost:5432/aftersales"
    redis_url: str = "redis://localhost:6379/0"
    chunk_table: str = "manual_chunks"

    # 业务工具 MCP server
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    mcp_timeout_s: float = 5.0  # L4：超时 5s，重试 1 次

    # HTTP API
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    supervisor_token: str = ""  # 审批接口用；不填则审批接口一律拒绝

    # 模型单价，每百万 token；不填就不显示费用
    cheap_price_in: float | None = None
    cheap_price_out: float | None = None
    strong_price_in: float | None = None
    strong_price_out: float | None = None
    price_currency: str = "¥"

    # 检索参数（用评测集调）
    vector_k: int = 10
    bm25_k: int = 10
    rrf_k: int = 60
    rerank_top_n: int = 4
    # 2026-12-24 按评测集 rerank 最高分分布定：可回答题最低 0.077，0.05 以下 10 道无答案题占 6 道
    no_answer_threshold: float = 0.05


    @property
    def psycopg_dsn(self) -> str:
        """psycopg 直连用；database_url 带 SQLAlchemy 的驱动后缀。"""
        return self.database_url.replace("+psycopg", "")


@lru_cache
def get_settings() -> Settings:
    # Settings 只把 .env 读进自己的字段；SSL_CERT_FILE、LANGSMITH_* 是别的库直接读环境变量的，要另外导出。
    # 已有的环境变量优先。
    load_dotenv(".env")
    return Settings()
