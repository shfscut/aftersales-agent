"""检索链路：BM25（jieba 分词）+ 向量 → RRF 融合 → rerank。

每一步都是一个 LangChain Retriever 或普通函数，评测时可以单独换掉某一步做对比。
"""

import logging
from collections.abc import Callable, Sequence

import httpx
import jieba
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from aftersales.config import get_settings
from aftersales.rag.cache import DiskCache, with_backoff

jieba.setLogLevel(logging.WARNING)

_STOP = set("的 了 吗 呢 吧 啊 是 在 和 与 及 或 我 你 他 它 这 那 有 么 什么 怎么 如何 可以 能 会 要 \n | - — ， 。 ？ ！ 、 ： ； （ ） 【 】 「 」 > /".split(" "))


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut_for_search(text.lower()) if t.strip() and t not in _STOP]


class BM25Retriever(BaseRetriever):
    """自己用 rank_bm25 写的 BM25：中文必须先分词，英文默认按空格切对中文无效。"""

    docs: list[Document]
    k: int = 10
    _bm25: BM25Okapi | None = None

    def model_post_init(self, _ctx) -> None:
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        scores = self._bm25.get_scores(tokenize(query))  # pyright: ignore[reportOptionalMemberAccess]
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[: self.k]
        return [self._with(self.docs[i], bm25_score=float(scores[i])) for i in ranked if scores[i] > 0]

    @staticmethod
    def _with(doc: Document, **meta) -> Document:
        return Document(id=doc.id, page_content=doc.page_content, metadata={**doc.metadata, **meta})


class VectorRetriever(BaseRetriever):
    """包一层，把相似度分数写进 metadata（vectorstore.as_retriever() 不带分数）。"""

    vectorstore: object
    k: int = 10

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        pairs = self.vectorstore.similarity_search_with_relevance_scores(query, k=self.k)  # pyright: ignore[reportAttributeAccessIssue]
        return [
            Document(id=d.id, page_content=d.page_content, metadata={**d.metadata, "vector_score": float(s)})
            for d, s in pairs
        ]


class HybridRetriever(BaseRetriever):
    """多路召回 + RRF（Reciprocal Rank Fusion）：score = Σ 1 / (rrf_k + rank)。

    RRF 只看名次不看分数，所以 BM25 分数和余弦相似度量纲不同也能直接融合。
    """

    retrievers: Sequence[BaseRetriever]
    rrf_k: int = 60
    top_n: int = 10

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        fused: dict[str | None, float] = {}
        by_id: dict[str | None, Document] = {}
        for r in self.retrievers:
            for rank, d in enumerate(r.invoke(query, config={"callbacks": run_manager.get_child()}), start=1):
                fused[d.id] = fused.get(d.id, 0.0) + 1.0 / (self.rrf_k + rank)
                by_id[d.id] = Document(id=d.id, page_content=d.page_content, metadata={**by_id.get(d.id, d).metadata, **d.metadata})
        ranked = sorted(fused, key=lambda i: fused[i], reverse=True)[: self.top_n]
        return [Document(id=i, page_content=by_id[i].page_content, metadata={**by_id[i].metadata, "rrf_score": fused[i]}) for i in ranked]


RerankFn = Callable[[str, list[Document], int], list[Document]]


def siliconflow_rerank(query: str, docs: list[Document], top_n: int) -> list[Document]:
    """调用硅基流动 /rerank（Cohere 风格接口），把 relevance_score 写进 metadata["rerank_score"]。"""
    if not docs:
        return []
    s = get_settings()
    cache = DiskCache("rerank")
    key = "\n".join([s.rerank_model, str(top_n), query, *[d.page_content for d in docs]])
    results = cache.get(key)
    if results is None:

        def call():
            resp = httpx.post(
                f"{s.siliconflow_base_url}/rerank",
                headers={"Authorization": f"Bearer {s.siliconflow_api_key}"},
                json={
                    "model": s.rerank_model,
                    "query": query,
                    "documents": [d.page_content for d in docs],
                    "top_n": top_n,
                    "return_documents": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["results"]

        results = with_backoff(call)
        cache.set(key, results)
    out = []
    for r in results:
        d = docs[r["index"]]
        out.append(Document(id=d.id, page_content=d.page_content, metadata={**d.metadata, "rerank_score": r["relevance_score"]}))
    return out


class RerankRetriever(BaseRetriever):
    """先召回再 rerank。作用和 langchain-classic 的 ContextualCompressionRetriever 一样，这里写成显式的两步。"""

    base: BaseRetriever
    rerank: RerankFn = siliconflow_rerank
    top_n: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        candidates = self.base.invoke(query, config={"callbacks": run_manager.get_child()})
        return self.rerank(query, candidates, self.top_n)


def build_retriever(mode: str = "hybrid_rerank", table: str | None = None) -> BaseRetriever:
    """mode: vector / bm25 / hybrid / hybrid_rerank。评测时逐个对比。"""
    from aftersales.rag.store import get_vectorstore, load_all_chunks

    s = get_settings()
    vector = VectorRetriever(vectorstore=get_vectorstore(table), k=s.vector_k)
    if mode == "vector":
        return vector
    bm25 = BM25Retriever(docs=load_all_chunks(table), k=s.bm25_k)
    if mode == "bm25":
        return bm25
    hybrid = HybridRetriever(retrievers=[bm25, vector], rrf_k=s.rrf_k, top_n=max(s.vector_k, s.bm25_k))
    if mode == "hybrid":
        return hybrid
    if mode == "hybrid_rerank":
        return RerankRetriever(base=hybrid, top_n=s.rerank_top_n)
    raise ValueError(mode)
