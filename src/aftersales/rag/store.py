"""向量库（PGVectorStore）与 embedding。"""

from functools import lru_cache

import psycopg
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

from aftersales.config import get_settings
from aftersales.rag.cache import CachedEmbeddings


def get_embeddings() -> Embeddings:
    s = get_settings()
    inner = OpenAIEmbeddings(
        model=s.embed_model,
        base_url=s.siliconflow_base_url,
        api_key=s.siliconflow_api_key,  # pyright: ignore[reportArgumentType]
        check_embedding_ctx_length=False,  # 非 OpenAI 模型，跳过 tiktoken 切分
        chunk_size=32,
    )
    return CachedEmbeddings(inner, s.embed_model)


@lru_cache
def get_engine() -> PGEngine:
    return PGEngine.from_connection_string(get_settings().database_url)


def get_vectorstore(table: str | None = None, embeddings: Embeddings | None = None) -> PGVectorStore:
    s = get_settings()
    return PGVectorStore.create_sync(
        engine=get_engine(),
        embedding_service=embeddings or get_embeddings(),
        table_name=table or s.chunk_table,
    )


def rebuild_table(table: str) -> None:
    get_engine().init_vectorstore_table(
        table_name=table, vector_size=get_settings().embed_dim, overwrite_existing=True
    )


def load_all_chunks(table: str | None = None) -> list[Document]:
    """BM25 需要全量语料：语料很小（几十个 chunk），直接从表里读到内存。"""
    s = get_settings()
    dsn = s.database_url.replace("+psycopg", "")
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(  # pyright: ignore[reportCallIssue]
            f'SELECT langchain_id, content, langchain_metadata FROM "{table or s.chunk_table}"'  # pyright: ignore[reportArgumentType]  表名来自配置，不是用户输入
        ).fetchall()
    return [Document(id=str(r[0]), page_content=r[1], metadata=r[2]) for r in rows]
