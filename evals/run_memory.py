"""长期记忆评测：抽取准不准 + 新会话有没有用上（L0 场景 4）。需要 Postgres 和 make ingest，不需要 MCP。

    uv run python evals/run_memory.py --repeat 4

抽取（golden/memory.jsonl）：和期望完全一致才算对。错误分两类：
    记错 ：记了不该记的，或记成别的值，会影响以后每个会话，必须是 0
    漏记 ：该记的没记，用户再说一次就能补上
使用（USE_CASES）：带着记忆问，回答要有对应系统的步骤，且没有另一种系统的步骤。
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersales.biz.tickets import InMemoryTicketService  # noqa: E402
from aftersales.config import get_settings  # noqa: E402
from aftersales.graphs.product_qa import QAContext, build_product_qa_graph  # noqa: E402
from aftersales.llm import get_chat_model  # noqa: E402
from aftersales.memory import Profile, extract  # noqa: E402
from aftersales.rag.retrievers import build_retriever  # noqa: E402

ANDROID, IPHONE = "已连接的设备", "其他设备"  # 说明书里两种步骤各自独有的菜单名
USE_CASES = [  # 问题、记忆、必须出现、不能出现
    ("X1 怎么连手机", Profile(phone_os="android"), [ANDROID], [IPHONE]),
    ("X1 怎么连手机", Profile(phone_os="ios"), [IPHONE], [ANDROID]),
    ("蓝牙怎么连", Profile(phone_os="android", products=["Nimbo Pro"]), [ANDROID, "Nimbo Pro"], [IPHONE]),
    ("用 iPhone 怎么连 X2", Profile(phone_os="android"), [IPHONE], [ANDROID]),  # 问题说了的，以问题为准
    ("保修期多久", Profile(phone_os="android", products=["Nimbo Pro"]), ["1 年"], [ANDROID, IPHONE]),  # 无关时不乱用
]


def judge_extraction(got: Profile, want: Profile) -> str:
    if got == want:
        return "对"
    extra = (got.phone_os is not None and got.phone_os != want.phone_os) \
        or set(got.products) - set(want.products) or set(got.scenes) - set(want.scenes)
    return "记错" if extra else "漏记"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    llm = get_chat_model("cheap", timeout=20, max_retries=1)
    retriever, graph, sem = build_retriever("hybrid_rerank"), build_product_qa_graph(), asyncio.Semaphore(8)
    rows = [json.loads(line) for line in (ROOT / "evals/golden/memory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    async def one_extract(r: dict) -> tuple[str, str, str]:
        want = Profile().merged(Profile(**r["expect"]))
        async with sem:
            try:
                got = Profile().merged(await extract(llm, r["text"], r["previous_reply"]))
            except ValueError:  # 拿不到结果：线上会保留旧记忆
                got = Profile()
        return r["text"], judge_extraction(got, want), got.as_prompt() or "（空）"

    async def one_use(case) -> tuple[str, str, str]:
        question, profile, must, must_not = case
        ctx = QAContext(retriever=retriever, llm=llm, tickets=InMemoryTicketService(), thread_id="eval",
                        no_answer_threshold=get_settings().no_answer_threshold, memory=profile.as_prompt())
        async with sem:
            out = await graph.ainvoke({"messages": [HumanMessage(question)]}, context=ctx)
        text = out["messages"][-1].content
        flat = text.replace(" ", "")  # 「1 年」和「1年」算一样
        ok = all(k.replace(" ", "") in flat for k in must) and not any(k.replace(" ", "") in flat for k in must_not)
        return f"{question}（{profile.as_prompt()}）", "对" if ok else "错", text

    ex, use = await asyncio.gather(
        asyncio.gather(*(one_extract(r) for r in rows for _ in range(args.repeat))),
        asyncio.gather(*(one_use(c) for c in USE_CASES for _ in range(args.repeat))))
    count = lambda res, v: sum(r[1] == v for r in res)  # noqa: E731
    lines = [f"## 记忆抽取（{len(rows)} 题 × {args.repeat} 次）", "",
             "| 正确率 | 记错 | 漏记 |", "|---|---|---|",
             f"| {count(ex, '对') / len(ex):.3f} | {count(ex, '记错')} | {count(ex, '漏记')} |", "",
             *[f"- {v}：「{t}」→ {g}" for t, v, g in ex if v != "对"], "",
             f"## 记忆使用（{len(USE_CASES)} 题 × {args.repeat} 次）", "", f"正确率 {count(use, '对') / len(use):.3f}", "",
             *[f"- 错：{t} → {g}" for t, v, g in use if v != "对"]]
    text = "\n".join(lines).rstrip() + "\n"
    print(text)
    name = f"{datetime.now():%Y%m%d-%H%M%S}-memory" + (f"-{args.tag}" if args.tag else "")
    (ROOT / f"evals/results/{name}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
