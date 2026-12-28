"""embedding / rerank 的本地磁盘缓存 + 429 退避重试。

硅基流动免费版有 RPM 限制；评测会把同一个问题在多种检索方式下反复查询，
结果是确定的，缓存后重复评测不再消耗额度。缓存目录：data/.cache/（不进仓库）。
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import httpx
import openai
from langchain_core.embeddings import Embeddings

CACHE_DIR = Path(__file__).resolve().parents[3] / "data/.cache"
T = TypeVar("T")


def with_backoff(fn: Callable[[], T], tries: int = 8, base: float = 2.0) -> T:  # noqa: UP047
    for i in range(tries):
        try:
            return fn()
        except (openai.RateLimitError, httpx.HTTPStatusError) as e:
            status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
            if status != 429 or i == tries - 1:
                raise
            time.sleep(min(base * 2**i, 60))
    raise AssertionError("unreachable")


class DiskCache:
    def __init__(self, namespace: str):
        self.dir = CACHE_DIR / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def get(self, key: str):
        p = self._path(key)
        return json.loads(p.read_text()) if p.exists() else None

    def set(self, key: str, value) -> None:
        self._path(key).write_text(json.dumps(value))


class CachedEmbeddings(Embeddings):
    """按「模型名 + 文本」缓存向量。作用同 langchain-classic 的 CacheBackedEmbeddings。"""

    def __init__(self, inner: Embeddings, model: str):
        self.inner, self.model, self.cache = inner, model, DiskCache("embeddings")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [f"{self.model}\n{t}" for t in texts]
        out: list[Any] = [self.cache.get(k) for k in keys]
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            vecs = with_backoff(lambda: self.inner.embed_documents([texts[i] for i in todo]))
            for i, v in zip(todo, vecs, strict=True):
                self.cache.set(keys[i], v)
                out[i] = v
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
