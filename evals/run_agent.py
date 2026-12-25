"""售后 agent 评测：轨迹题 + 路由准确率。需要 Postgres、make ingest、make mcp 已启动。

    uv run python evals/run_agent.py                # 轨迹 6 题 + 路由
    uv run python evals/run_agent.py --repeat 3     # 轨迹题跑 3 遍，看稳定性
    uv run python evals/run_agent.py --skip-router

轨迹题（evals/golden/aftersales.jsonl）每题检查，全部满足才算通过：
    route    ：每一轮都路由到期望分支
    tools    ：最后一轮调用了期望的工具（agentevals superset 匹配，不比参数）；query_order 在 check_warranty 之前
    forbid   ：最后一轮没有调用禁止的工具
    slots    ：state 槽位和期望一致（warranty.in_warranty 这种写法取嵌套字段）
    outcome  ：answered / handed_off；ticket_reason 指定时检查 biz.tickets 里确有这条工单
    reply_any：最终回复包含任一关键词
路由（rag.jsonl 全部算 product_qa + router.jsonl）：准确率和混淆矩阵。
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from agentevals.trajectory.match import create_trajectory_match_evaluator
from langchain_core.callbacks import AsyncCallbackHandler, get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersales.app import build_app  # noqa: E402
from aftersales.biz.db import connect, init_and_seed, reset_writes  # noqa: E402
from aftersales.graphs.main import router  # noqa: E402

GOLDEN = ROOT / "evals/golden"
RESULTS = ROOT / "evals/results"

superset = create_trajectory_match_evaluator(trajectory_match_mode="superset", tool_args_match_mode="ignore")


class SlowSteps(AsyncCallbackHandler):
    """记录超过 8 秒的模型 / 检索 / 工具调用，用来定位长尾耗时。"""

    def __init__(self):
        self.start: dict = {}
        self.slow: list[str] = []

    def _begin(self, run_id, name):
        self.start[run_id] = (name, time.monotonic())

    def _end(self, run_id, status="ok"):
        name, t = self.start.pop(run_id, ("?", time.monotonic()))
        if (d := time.monotonic() - t) > 8:
            self.slow.append(f"{name} {d:.0f}s {status}")

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        self._begin(run_id, f"llm:{(metadata or {}).get('ls_model_name')}@{(metadata or {}).get('langgraph_node')}")

    async def on_llm_end(self, response, *, run_id, **kw):
        self._end(run_id)

    async def on_llm_error(self, error, *, run_id, **kw):
        self._end(run_id, f"error {type(error).__name__}")

    async def on_retriever_start(self, serialized, query, *, run_id, **kw):
        self._begin(run_id, f"retriever:{(serialized or {}).get('name', '') or kw.get('name', '')}")

    async def on_retriever_end(self, documents, *, run_id, **kw):
        self._end(run_id)

    async def on_tool_start(self, serialized, input_str, *, run_id, **kw):
        self._begin(run_id, f"tool:{(serialized or {}).get('name')}")

    async def on_tool_end(self, output, *, run_id, **kw):
        self._end(run_id)

    async def on_tool_error(self, error, *, run_id, **kw):
        self._end(run_id, f"error {type(error).__name__}")


def load(name: str) -> list[dict]:
    return [json.loads(l) for l in (GOLDEN / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def get_path(d: dict, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def tool_names(messages) -> list[str]:
    return [c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]


def reference_trajectory(case) -> list:
    calls = [{"name": n, "args": {}, "id": f"ref_{i}", "type": "tool_call"} for i, n in enumerate(case["tools"])]
    return [HumanMessage(case["turns"][-1]), AIMessage("", tool_calls=calls)] if calls else [HumanMessage(case["turns"][-1])]


def has_ticket(thread_id: str, reason: str) -> bool:
    with connect() as conn:
        row = conn.execute("SELECT 1 FROM biz.tickets WHERE thread_id = %s AND reason = %s", (thread_id, reason)).fetchone()
    return row is not None


async def run_case(app, case, run_tag: str) -> dict:
    tid = f"eval-{case['id']}-{run_tag}"
    routes, start, n_before, slow = [], time.monotonic(), 0, SlowSteps()
    with get_usage_metadata_callback() as usage:
        for text in case["turns"]:
            cfg = {**app.config(tid), "callbacks": [slow]}
            out = await app.graph.ainvoke({"messages": [HumanMessage(text)]}, cfg, context=app.context(tid))
            routes.append(out.get("route"))
            last_turn, n_before = out["messages"][n_before:], len(out["messages"])
    names = tool_names(last_turn)
    checks = {
        "route": all(r == case["route"] for r in routes),
        "tools": superset(outputs=last_turn, reference_outputs=reference_trajectory(case))["score"] is True,
        "forbid": not set(names) & set(case["forbid"]),
        "slots": all(get_path(out, k) == v for k, v in case["slots"].items()),
        "outcome": out.get("outcome") == case["outcome"]
        and (not case.get("ticket_reason") or has_ticket(tid, case["ticket_reason"])),
        "reply": any(k in out["messages"][-1].content for k in case["reply_any"]),
    }
    if "query_order" in names and "check_warranty" in names:
        checks["tools"] = checks["tools"] and names.index("query_order") < names.index("check_warranty")
    tokens = sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values())
    return {
        "id": case["id"], "desc": case["desc"], "pass": all(checks.values()), "checks": checks, "routes": routes,
        "tools_called": names, "slots": {k: get_path(out, k) for k in case["slots"]}, "outcome": out.get("outcome"),
        "reply": out["messages"][-1].content, "seconds": round(time.monotonic() - start, 1), "tokens": tokens,
        "models": sorted(usage.usage_metadata), "slow_steps": slow.slow,
    }


async def eval_router(app) -> dict:
    cases = [{"q": c["question"], "route": "product_qa"} for c in load("rag.jsonl")] + load("router.jsonl")
    sem = asyncio.Semaphore(8)
    runtime = Runtime(context=app.context("eval-router"))

    async def one(c):
        async with sem:
            out = await router({"messages": [HumanMessage(c["q"])]}, runtime)
            return {**c, "got": out["route"]}

    rows = await asyncio.gather(*(one(c) for c in cases))
    confusion = Counter(f"{r['route']}→{r['got']}" for r in rows)
    return {"accuracy": round(sum(r["route"] == r["got"] for r in rows) / len(rows), 3), "n": len(rows),
            "confusion": dict(sorted(confusion.items())), "errors": [r for r in rows if r["route"] != r["got"]]}


def report(runs: list[list[dict]], router_res: dict | None) -> str:
    lines = []
    if runs:
        lines += ["## 轨迹题", "", "| 轮次 | 通过率 | 工具轨迹 | 槽位 | p50 秒 | 平均 token |", "|---|---|---|---|---|---|"]
    for i, rows in enumerate(runs, start=1):
        rate = lambda key: sum(r["checks"][key] for r in rows) / len(rows)  # noqa: E731
        lines.append(f"| {i} | {sum(r['pass'] for r in rows) / len(rows):.2f} | {rate('tools'):.2f} | {rate('slots'):.2f} "
                     f"| {statistics.median(r['seconds'] for r in rows):.1f} | {round(statistics.mean(r['tokens'] for r in rows))} |")
    if runs:
        lines += ["", "| 题 | 说明 | " + " | ".join(f"第 {i} 轮" for i in range(1, len(runs) + 1)) + " |",
                  "|---|---|" + "---|" * len(runs)]
    for j, case in enumerate(runs[0] if runs else []):
        cells = []
        for rows in runs:
            r = rows[j]
            cells.append("✅" if r["pass"] else "❌ " + ",".join(k for k, v in r["checks"].items() if not v))
        lines.append(f"| {case['id']} | {case['desc']} | " + " | ".join(cells) + " |")
    if router_res:
        lines += ["", "## 路由", "", f"准确率 {router_res['accuracy']}（{router_res['n']} 题）", "",
                  "| 期望→实际 | 题数 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in router_res["confusion"].items()]
        if router_res["errors"]:
            lines += ["", "路由错误："] + [f"- {e['q']}（期望 {e['route']}，实际 {e['got']}）" for e in router_res["errors"]]
    return "\n".join(lines) + "\n"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1, help="轨迹题跑几遍；0 = 只评路由")
    ap.add_argument("--skip-router", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    init_and_seed()  # 签收天数相对今天重算
    app = await build_app(checkpointer=InMemorySaver())
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    runs = []
    for i in range(args.repeat):
        reset_writes()
        rows = []
        for case in load("aftersales.jsonl"):
            r = await run_case(app, case, f"{stamp}-{i}")
            print(f"[{i + 1}] {r['id']} {'PASS' if r['pass'] else 'FAIL'} {r['tools_called']} {r['seconds']}s {r['slow_steps']}",
                  flush=True)
            rows.append(r)
        runs.append(rows)
    router_res = None if args.skip_router else await eval_router(app)
    if router_res:
        print(f"router accuracy {router_res['accuracy']}")

    RESULTS.mkdir(exist_ok=True)
    name = f"{stamp}-agent" + (f"-{args.tag}" if args.tag else "")
    (RESULTS / f"{name}.json").write_text(json.dumps({"runs": runs, "router": router_res}, ensure_ascii=False, indent=2))
    (RESULTS / f"{name}.md").write_text(report(runs, router_res))
    print(f"saved evals/results/{name}.md")


if __name__ == "__main__":
    asyncio.run(main())
