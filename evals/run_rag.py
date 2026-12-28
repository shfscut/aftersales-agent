"""RAG 离线评测。

    uv run python evals/run_rag.py                      # 只评检索：4 种检索方式 × 有无章节前缀
    uv run python evals/run_rag.py --answer             # 再加端到端：跑产品问答子图 + 裁判模型打分

检索指标（只算可回答题）：
    hit@k   ：每组 evidence 都在前 k 个 chunk 里找到（跨章节题要求所有组都命中）
    MRR     ：第一个命中 chunk 名次的倒数，取平均
端到端指标：
    正确率（裁判判 correct）、部分正确、误拒率（可回答却拒答）、无答案题拒答率、引用命中率、资料齐全率（查到的资料覆盖每一组 evidence）、token 用量
另外记下每题 rerank 最高分，用来定无答案阈值。
"""

import argparse
import asyncio
import contextvars
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersales.biz.tickets import InMemoryTicketService  # noqa: E402
from aftersales.config import get_settings  # noqa: E402
from aftersales.graphs.product_qa import QAContext, build_product_qa_graph  # noqa: E402
from aftersales.llm import get_chat_model  # noqa: E402
from aftersales.rag.retrievers import build_retriever  # noqa: E402

GOLDEN = ROOT / "evals/golden/rag.jsonl"
RESULTS = ROOT / "evals/results"


def load_cases(limit: int | None = None) -> list[dict]:
    cases = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases[:limit] if limit else cases


def matches(doc, group: dict) -> bool:
    return doc.metadata["doc_id"] == group["doc"] and all(k in doc.page_content for k in group["kw"])


def retrieval_metrics(docs, evidence, k: int) -> tuple[bool, float]:
    top = docs[:k]
    hit = all(any(matches(d, g) for d in top) for g in evidence)
    rr = 0.0
    for rank, d in enumerate(docs, start=1):
        if any(matches(d, g) for g in evidence):
            rr = 1.0 / rank
            break
    return hit, rr


def eval_retrieval(cases, modes, tables) -> list[dict]:
    rows = []
    answerable = [c for c in cases if c["evidence"]]
    for table in tables:
        for mode in modes:
            retriever = build_retriever(mode, table)
            hits = {1: 0, 4: 0, 10: 0}
            rrs, misses, latency = [], [], []
            for c in answerable:
                t = time.perf_counter()
                docs = retriever.invoke(c["question"])
                latency.append(time.perf_counter() - t)
                for k in hits:
                    hits[k] += retrieval_metrics(docs, c["evidence"], k)[0]
                rrs.append(retrieval_metrics(docs, c["evidence"], 10)[1])
                if not retrieval_metrics(docs, c["evidence"], 4)[0]:
                    misses.append(c["id"])
            n = len(answerable)
            row = {
                "table": table, "mode": mode, "n": n,
                "hit@1": hits[1] / n, "hit@4": hits[4] / n, "hit@10": hits[10] / n,
                "mrr": statistics.mean(rrs), "p50_ms": statistics.median(latency) * 1000, "miss@4": misses,
            }
            rows.append(row)
            print(f"{table:20s} {mode:14s} hit@1={row['hit@1']:.2f} hit@4={row['hit@4']:.2f} hit@10={row['hit@10']:.2f} mrr={row['mrr']:.3f}")
    return rows


class Verdict(BaseModel):
    verdict: str = Field(description="correct / partial / wrong")
    reason: str


JUDGE_PROMPT = """你是评测员。判断「待评回答」相对「参考答案」是否正确。
- correct：包含参考答案的关键事实，没有与之矛盾的内容
- partial：只答对一部分，或缺少关键条件
- wrong：事实错误、答非所问，或拒绝回答
问题：{q}
参考答案：{ref}
待评回答：{ans}"""


def eval_answers(cases, table: str, workers: int = 4) -> dict:
    s = get_settings()
    retriever = build_retriever("hybrid_rerank", table)
    cheap = get_chat_model("cheap")
    judge = get_chat_model("judge").with_structured_output(Verdict, method="function_calling")
    judge = judge.with_retry(retry_if_exception_type=(ValidationError,))  # 裁判偶尔漏填字段，别让整轮作废
    graph = build_product_qa_graph()
    def one(c) -> dict:
        tickets = InMemoryTicketService()
        ctx = QAContext(retriever=retriever, llm=cheap, tickets=tickets, thread_id=c["id"], no_answer_threshold=s.no_answer_threshold)
        t = time.perf_counter()
        out = asyncio.run(graph.ainvoke({"messages": [HumanMessage(c["question"])]}, context=ctx))
        elapsed = time.perf_counter() - t
        docs = out.get("docs", [])
        row = {
            "id": c["id"], "type": c["type"], "question": c["question"], "outcome": out["outcome"],
            "answer": out["messages"][-1].content, "seconds": round(elapsed, 2),
            "top_score": max((d.metadata.get("rerank_score", 0) for d in docs), default=0.0),
        }
        if c["evidence"]:
            cited_ids = {x["chunk_id"] for x in out.get("citations", [])}
            cited = [d for d in docs if d.id in cited_ids]
            row["citation_hit"] = any(matches(d, g) for d in cited for g in c["evidence"])
            if out.get("products") and out["outcome"] == "answered":  # 比较题：每一款都要有引用
                row["citation_complete"] = all(any(matches(d, g) for d in cited) for g in c["evidence"])
            row["evidence_complete"] = all(any(matches(d, g) for d in docs) for g in c["evidence"])
            if out["outcome"] == "answered":
                v = judge.invoke(JUDGE_PROMPT.format(q=c["question"], ref=c["reference"], ans=row["answer"]))
                row["verdict"], row["judge_reason"] = v.verdict, v.reason
            else:
                row["verdict"] = "refused"
        print(f"{c['id']} {row['outcome']:9s} {row.get('verdict', '-'):8s} top={row['top_score']:.2f} {c['question']}")
        return row

    with get_usage_metadata_callback() as usage, ThreadPoolExecutor(workers) as pool:
        # token 统计放在 contextvar 里，要把当前 context 带进线程
        futures = [pool.submit(contextvars.copy_context().run, one, c) for c in cases]
        details = [f.result() for f in futures]

    ans = [d for d in details if d["type"] != "no_answer"]
    noans = [d for d in details if d["type"] == "no_answer"]
    compared = [d["citation_complete"] for d in ans if "citation_complete" in d]
    summary = {
        "table": table,
        "threshold": s.no_answer_threshold,
        "accuracy": sum(d["verdict"] == "correct" for d in ans) / len(ans),
        "partial": sum(d["verdict"] == "partial" for d in ans) / len(ans),
        "false_refusal": sum(d["verdict"] == "refused" for d in ans) / len(ans),
        "citation_hit": sum(d["citation_hit"] for d in ans) / len(ans),
        "compare_citation_complete": f"{sum(compared)}/{len(compared)}",
        "evidence_complete": sum(d["evidence_complete"] for d in ans) / len(ans),
        "failed": [d["id"] for d in details if d.get("verdict", "correct") != "correct" or (d["type"] == "no_answer" and d["outcome"] != "no_answer")],
        "no_answer_refusal": sum(d["outcome"] == "no_answer" for d in noans) / max(len(noans), 1),
        "p50_seconds": statistics.median(d["seconds"] for d in details),
        "usage": {m: dict(u) for m, u in usage.usage_metadata.items()},
        "top_score_answerable": sorted(round(d["top_score"], 3) for d in ans),
        "top_score_no_answer": sorted(round(d["top_score"], 3) for d in noans),
    }
    return {"summary": summary, "details": details}


def to_markdown(retrieval, answers) -> str:
    out = ["## 检索", "", "| 表 | 方式 | hit@1 | hit@4 | hit@10 | MRR | p50 ms | hit@4 未命中 |", "|---|---|---|---|---|---|---|---|"]
    for r in retrieval:
        out.append(f"| {r['table']} | {r['mode']} | {r['hit@1']:.2f} | {r['hit@4']:.2f} | {r['hit@10']:.2f} | {r['mrr']:.3f} | {r['p50_ms']:.0f} | {', '.join(r['miss@4'])} |")
    if answers:
        s = answers["summary"]
        out += ["", "## 端到端（hybrid_rerank）", "",
                "| 正确率 | 部分正确 | 误拒率 | 引用命中 | 资料齐全 | 无答案拒答率 | 阈值 | p50 秒 |", "|---|---|---|---|---|---|---|---|",
                f"| {s['accuracy']:.2f} | {s['partial']:.2f} | {s['false_refusal']:.2f} | {s['citation_hit']:.2f} | {s['evidence_complete']:.2f} | {s['no_answer_refusal']:.2f} | {s['threshold']} | {s['p50_seconds']:.1f} |",
                "", f"答出的比较题里，每一款都有引用：{s['compare_citation_complete']}",
                "", f"没答对的题：{', '.join(s['failed']) or '无'}",
                "", f"rerank 最高分（可回答）：{s['top_score_answerable']}", "", f"rerank 最高分（无答案）：{s['top_score_no_answer']}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="vector,bm25,hybrid,hybrid_rerank")
    ap.add_argument("--tables", default="manual_chunks_raw,manual_chunks")
    ap.add_argument("--answer", action="store_true", help="加跑端到端（用 tables 里最后一张表）")
    ap.add_argument("--skip-retrieval", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4, help="端到端同时跑几题")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cases = load_cases(args.limit)
    tables = args.tables.split(",")
    retrieval = [] if args.skip_retrieval else eval_retrieval(cases, args.modes.split(","), tables)
    answers = eval_answers(cases, tables[-1], args.workers) if args.answer else None

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else "")
    (RESULTS / f"{stamp}.json").write_text(json.dumps({"retrieval": retrieval, "answers": answers}, ensure_ascii=False, indent=2))
    md = to_markdown(retrieval, answers)
    (RESULTS / f"{stamp}.md").write_text(md)
    print("\n" + md)
    print(f"saved evals/results/{stamp}.json")
