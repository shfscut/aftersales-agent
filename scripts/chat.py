"""命令行对话入口，打印每个节点的执行轨迹，用来观察图怎么跑。

    uv run python scripts/chat.py                       # 交互式，同一个 thread 多轮
    uv run python scripts/chat.py "订单 1002 的耳机左耳没声音" "已经重置过了"   # 依次发送，跑完退出
    uv run python scripts/chat.py --quiet ...           # 只看回复，不打印轨迹

前置：make up（Postgres）、make seed-biz、make mcp（另开终端）。
"""

import argparse
import asyncio
import json
import uuid
import warnings

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from aftersales.app import build_app

# langgraph 序列化 context 时的类型提示警告，不影响运行
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")


def _short(s, n=160) -> str:
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "…"


def _show_update(ns: tuple, node: str, update) -> None:
    depth = len(ns)
    pad = "  " * depth
    where = " > ".join([n.split(":")[0] for n in ns] + [node])
    print(f"{pad}[{where}]")
    if not isinstance(update, dict):
        return
    for m in update.get("messages", []) or []:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                print(f"{pad}  AI → tool_call {tc['name']}({_short(tc['args'], 100)})")
        elif isinstance(m, AIMessage):
            print(f"{pad}  AI: {_short(m.content)}")
        elif isinstance(m, ToolMessage):
            print(f"{pad}  Tool[{m.name}] {m.status}: {_short(m.content)}")
    for k, v in update.items():
        if k != "messages" and v not in (None, [], {}):
            print(f"{pad}  {k} = {_short(v, 120)}")


async def turn(app, thread_id: str, text: str, quiet: bool) -> None:
    graph_input = {"messages": [HumanMessage(text)]}
    if quiet:
        out = await app.graph.ainvoke(graph_input, app.config(thread_id), context=app.context(thread_id))
    else:
        # subgraphs=True：节点内部调用的子图（product_qa、aftersales agent）的每一步也流出来
        async for ns, chunk in app.graph.astream(graph_input, app.config(thread_id), context=app.context(thread_id),
                                                 stream_mode="updates", subgraphs=True):
            for node, update in chunk.items():
                _show_update(ns, node, update)
        out = await app.graph.aget_state(app.config(thread_id))
        out = out.values
    print(f"\n助手：{out['messages'][-1].content}")
    print(f"（route={out.get('route')} outcome={out.get('outcome')} order_id={out.get('order_id')} "
          f"ticket_id={out.get('ticket_id')}）\n")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("messages", nargs="*", help="依次发送的用户消息；不给就进入交互模式")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    app = await build_app(checkpointer=InMemorySaver())
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"thread_id={thread_id}\n")
    if args.messages:
        for text in args.messages:
            print(f"用户：{text}")
            await turn(app, thread_id, text, args.quiet)
        return
    while True:
        try:
            text = input("用户：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("exit", "quit"):
            break
        if text:
            await turn(app, thread_id, text, args.quiet)


if __name__ == "__main__":
    asyncio.run(main())
