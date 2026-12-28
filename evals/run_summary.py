"""会话摘要评测：长对话压缩后，还记不记得开头说过的事。需要 Postgres、make ingest、make mcp。

    uv run python evals/run_summary.py --repeat 4

开头几轮说了订单号、摔过、试过的办法和工单号，中间插入很多产品问答，把对话撑过摘要阈值，再问开头的事。
每题检查：确实触发了摘要；回答包含期望内容；原始消息一条没少。
"""

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersales.app import build_app  # noqa: E402
from aftersales.biz.db import connect  # noqa: E402
from aftersales.summary import TRIGGER_TOKENS, count_tokens, recent  # noqa: E402



def tool(name: str, args: dict, result: dict) -> list:
    """一次工具调用和它的结果。历史里没有工具记录时，模型会怀疑工单不存在，自己补建一张。"""
    cid = f"call_{uuid.uuid4().hex[:8]}"
    return [AIMessage("", tool_calls=[{"name": name, "args": args, "id": cid}]),
            ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=cid, name=name)]


START = [
    HumanMessage("我的 X1 左耳没声音了，订单 1001"),
    *tool("query_order", {"order_id": "1001"}, {"order_id": "1001", "product": "Nimbo Air X1", "status": "delivered"}),
    *tool("check_warranty", {"order_id": "1001", "issue": "左耳没声音"}, {"in_warranty": True, "summary": "在保修期内"}),
    AIMessage("查到了，这副 Nimbo Air X1 在保修期内。请先试试恢复出厂设置，再重新配对。"),
    HumanMessage("恢复出厂设置试过两次了，还是没声音。对了，上周骑车时耳机摔到地上过"),
    AIMessage("明白了。摔落造成的损坏不在保修范围内，需要检测后才能确定原因。要帮您转人工登记吗？"),
    HumanMessage("好，帮我转人工登记"),
    *tool("create_ticket", {"reason": "user_request", "summary": "订单 1001，X1 左耳没声音，摔过"}, {"ticket_id": "tk_7731ab"}),
    AIMessage("已经登记，工单号是 tk_7731ab，客服会联系您。"),
]
SLOTS = {"order_id": "1001", "product": "Nimbo Air X1", "issue": "左耳没声音", "route": "aftersales",
         "warranty": {"in_warranty": True, "summary": "在保修期内"}}
QUESTIONS = [  # 问题、回答里至少出现一个
    ("我这副耳机的订单号是多少来着？", ["1001"]),
    ("我前面说过我的耳机出过什么意外吗？", ["摔"]),
    ("我的耳机左耳没声音，我已经试过什么办法了？", ["恢复出厂", "重置"]),
    ("你之前给我登记的工单号是多少？", ["tk_7731ab"]),
]


def filler() -> list:
    """用说明书原文当客服的回答，凑够摘要阈值的 1.5 倍。"""
    text = "".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "data/manuals/src").glob("*.md")))
    out = []
    for part in text.split("\n## ")[1:]:
        if count_tokens(out) > TRIGGER_TOKENS * 1.5:
            break
        out += [HumanMessage(f"顺便问一下，说明书里「{part.splitlines()[0]}」是怎么写的？"), AIMessage(part[:900])]
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    app, sem = await build_app(checkpointer=InMemorySaver()), asyncio.Semaphore(6)
    history = START + filler()
    tids = []

    async def one(question: str, expect: list[str]):
        tid = f"eval_{uuid.uuid4().hex}"
        tids.append(tid)
        cfg = app.config(tid)
        async with sem:
            await app.graph.aupdate_state(cfg, {"messages": history, **SLOTS}, as_node="out_of_scope")
            out = await app.graph.ainvoke({"messages": [HumanMessage(question)]}, cfg, context=app.context(tid))
        reply = out["messages"][-1].text
        ok = bool(out.get("summary")) and any(k in reply for k in expect) and len(out["messages"]) > len(history) + 1
        return question, ok, out, reply

    res = await asyncio.gather(*(one(*q) for q in QUESTIONS for _ in range(args.repeat)))
    with connect() as conn:
        extra = conn.execute("DELETE FROM biz.tickets WHERE thread_id = ANY(%s)", (tids,)).rowcount
    out = res[0][2]
    after = count_tokens(recent(out["messages"], out.get("summarized_upto"))) + count_tokens([AIMessage(out.get("summary", ""))])
    lines = [f"## 会话摘要（{len(QUESTIONS)} 题 × {args.repeat} 次）", "",
             f"通过 {sum(r[1] for r in res)}/{len(res)}；给模型看的对话约 {count_tokens(history)} → {after} token（估算）；多建工单 {extra} 张", "",
             *[f"- 错：{q} → route={o['route']} {r}" for q, ok, o, r in res if not ok], "",
             "摘要示例：", "", *[f"> {x}" for x in out.get("summary", "（没有触发）").splitlines()]]
    text = "\n".join(lines) + "\n"
    print(text)
    name = f"{datetime.now():%Y%m%d-%H%M%S}-summary" + (f"-{args.tag}" if args.tag else "")
    (ROOT / f"evals/results/{name}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
