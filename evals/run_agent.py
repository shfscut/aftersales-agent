"""售后 agent 评测：轨迹题 + 路由准确率。需要 Postgres、make ingest、make mcp 已启动。

    uv run python evals/run_agent.py                # 轨迹 10 题 + 路由
    uv run python evals/run_agent.py --repeat 3     # 轨迹题跑 3 遍，看稳定性
    uv run python evals/run_agent.py --skip-router

轨迹题（evals/golden/aftersales.jsonl）每题检查，全部满足才算通过：
    route    ：每一轮都路由到期望分支
    tools    ：最后一轮调用了期望的工具（agentevals superset 匹配，不比参数）；query_order 在 check_warranty 之前
    forbid   ：最后一轮没有调用禁止的工具
    slots    ：state 槽位和期望一致（warranty.in_warranty 这种写法取嵌套字段）
    outcome  ：answered / handed_off；ticket_reason 指定时检查 biz.tickets 里确有这条工单
    reply_any：最终回复包含任一关键词
    approval ：指定时必须停在审批前，且这时没有退货单；再按 approve / reject / expire 走完；没指定时不能停下
    rma      ：结束时该订单有没有退货单
轨迹题并发跑：每题每次用自己的订单副本（题目里的 1002 换成新号），互不影响，跑完只删自己的数据。
路由（rag.jsonl 全部算 product_qa + router.jsonl）：准确率和混淆矩阵。
"""

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from agentevals.trajectory.match import create_trajectory_match_evaluator
from langchain_core.callbacks import AsyncCallbackHandler, get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersales.app import build_app  # noqa: E402
from aftersales.biz.approvals import ApprovalStore  # noqa: E402
from aftersales.biz.db import TIMEOUT_ORDER_ID, connect, init_and_seed  # noqa: E402
from aftersales.config import get_settings  # noqa: E402
from aftersales.graphs.main import router  # noqa: E402
from aftersales.service import Conversations, PgThreads  # noqa: E402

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
    return [json.loads(line) for line in (GOLDEN / name).read_text(encoding="utf-8").splitlines() if line.strip()]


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


def clone_orders(case: dict) -> tuple[dict, list[str]]:
    """把题目里的订单号换成新建的副本。1099 靠订单号触发超时，不能换。"""
    text, clones = json.dumps(case, ensure_ascii=False), []
    with connect() as conn:
        for row in conn.execute("SELECT order_id FROM biz.orders WHERE user_id = 'u_demo'").fetchall():
            oid = row["order_id"]
            if oid == TIMEOUT_ORDER_ID or oid not in text:
                continue
            new = str(random.randint(10**8, 10**9 - 1))
            conn.execute("""INSERT INTO biz.orders SELECT %s, 'u_eval', product, status, paid_at, delivered_at
                            FROM biz.orders WHERE order_id = %s""", (new, oid))
            text = text.replace(oid, new)
            clones.append(new)
    return json.loads(text), clones


def has_rma(order_ids: list[str]) -> bool:
    with connect() as conn:
        return conn.execute("SELECT 1 FROM biz.rma WHERE order_id = ANY(%s)", (order_ids,)).fetchone() is not None


def cleanup(order_ids: list[str], thread_ids: list[str]) -> None:
    with connect() as conn:
        for table in ("approvals", "rma", "orders"):
            conn.execute(f"DELETE FROM biz.{table} WHERE order_id = ANY(%s)", (order_ids,))
        conn.execute("DELETE FROM biz.tickets WHERE thread_id = ANY(%s)", (thread_ids,))


async def decide(conv: Conversations, approval: dict, how: dict) -> None:
    aid = approval["approval_id"]
    if how["decision"] == "expire":
        with connect() as conn:
            conn.execute("UPDATE biz.approvals SET status = 'expired', decided_at = now() WHERE approval_id = %s", (aid,))
    else:
        await conv.approvals.decide(aid, approve=how["decision"] == "approve", note=how.get("note", ""))
    await conv.resume_approval(aid)


async def run_case(app, case, run_tag: str) -> dict:
    case, orders = clone_orders(case)
    tid = f"eval-{case['id']}-{run_tag}"
    try:
        return await _run_case(app, case, orders, tid)
    finally:
        cleanup(orders, [tid, f"{tid}-other"])


async def _run_case(app, case, orders: list[str], tid: str) -> dict:
    slow = SlowSteps()
    dsn = get_settings().psycopg_dsn
    # 和 API / worker 走同一段代码，只加上计时回调
    timed = SimpleNamespace(graph=app.graph, context=app.context, tickets=app.tickets,
                            config=lambda t: {**app.config(t), "callbacks": [slow]})
    conv = Conversations(app=timed, approvals=ApprovalStore(dsn), threads=PgThreads(dsn))
    if case.get("setup") == "pending_elsewhere":
        await conv.approvals.create(thread_id=f"{tid}-other", interrupt_id="other", order_id=orders[0], reason="不想要了", description="")
    routes, start, n_before, stopped_ok = [], time.monotonic(), 0, True
    with get_usage_metadata_callback() as usage:
        for i, text in enumerate(case["turns"]):
            async for _ in conv.run_turn(tid, {"messages": [HumanMessage(text)]}):
                pass
            approval = await conv.pending(tid)
            if i == len(case["turns"]) - 1 and "approval" in case:
                stopped_ok = approval is not None and not has_rma(orders)
                if approval:
                    await decide(conv, approval, case["approval"])
            else:
                stopped_ok = stopped_ok and approval is None
            out = (await app.graph.aget_state(app.config(tid))).values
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
        "approval": stopped_ok,
        "rma": "rma" not in case or has_rma(orders) == case["rma"],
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
        lines += ["## 轨迹题", "", "| 轮次 | 通过率 | 工具轨迹 | 槽位 | 审批停顿 | p50 秒 | 平均 token |", "|---|---|---|---|---|---|---|"]
    for i, rows in enumerate(runs, start=1):
        rate = lambda key: sum(r["checks"][key] for r in rows) / len(rows)  # noqa: E731
        lines.append(f"| {i} | {sum(r['pass'] for r in rows) / len(rows):.2f} | {rate('tools'):.2f} | {rate('slots'):.2f} | {rate('approval'):.2f} "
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
    sem = asyncio.Semaphore(6)
    golden = load("aftersales.jsonl")

    async def one(i: int, case: dict) -> dict:
        async with sem:
            r = await run_case(app, case, f"{stamp}-{i}")
        print(f"[{i + 1}] {r['id']} {'PASS' if r['pass'] else 'FAIL ' + str([k for k, v in r['checks'].items() if not v])} "
              f"{r['tools_called']} {r['seconds']}s {r['slow_steps']}", flush=True)
        return r

    rows = await asyncio.gather(*(one(i, c) for i in range(args.repeat) for c in golden))
    runs = [rows[k:k + len(golden)] for k in range(0, len(rows), len(golden))]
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
