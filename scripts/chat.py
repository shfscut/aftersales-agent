"""命令行对话入口，打印每个节点的执行轨迹，用来观察图怎么跑。

    uv run python scripts/chat.py                       # 交互式，同一个 thread 多轮
    uv run python scripts/chat.py "订单 1002 的耳机左耳没声音" "已经重置过了"   # 依次发送，跑完退出
    uv run python scripts/chat.py --quiet ...           # 只看回复，不打印轨迹
    uv run python scripts/chat.py --thread cli-1234abcd # 接着之前的会话（会话存在 Postgres）
    退货会停下等审批，这时扮演主管输入：/approve 或 /reject 原因（直接恢复图，不写审批表）

前置：make up（Postgres）、make seed-biz、make mcp（另开终端）。
"""

import argparse
import asyncio
import json
import uuid
import warnings

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from aftersales.app import build_app
from aftersales.checkpoint import open_storage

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


def _resume_command(pending, text: str) -> Command | None:
    """把 /approve、/reject 原因 变成恢复图的 Command；其它输入返回 None。"""
    cmd, _, reason = text.strip().partition(" ")
    if cmd == "/approve":
        decision = {"type": "approve"}
    elif cmd == "/reject":
        decision = {"type": "reject", "message": f"主管拒绝：{reason or '未说明原因'}"}
    else:
        return None
    return Command(resume={pending.id: {"decisions": [decision]}})


async def turn(app, thread_id: str, text: str, quiet: bool, user: str | None = None) -> None:
    pending = (await app.graph.aget_state(app.config(thread_id))).interrupts
    graph_input = {"messages": [HumanMessage(text)]}
    if pending:
        # 挂起时发新消息会让审批悄悄丢失（D14），必须拦住
        graph_input = _resume_command(pending[0], text)
        if graph_input is None:
            print("（正在等主管审批，不能发新消息。输入 /approve 或 /reject 原因）\n")
            return
    elif text.startswith(("/approve", "/reject")):
        print("（现在没有待审批的申请）\n")
        return
    if quiet:
        await app.graph.ainvoke(graph_input, app.config(thread_id), context=app.context(thread_id, user))
    else:
        # subgraphs=True：节点内部调用的子图（product_qa、aftersales agent）的每一步也流出来
        async for ns, chunk in app.graph.astream(graph_input, app.config(thread_id), context=app.context(thread_id, user),
                                                 stream_mode="updates", subgraphs=True):
            for node, update in chunk.items():
                _show_update(ns, node, update)
    state = await app.graph.aget_state(app.config(thread_id))
    out = state.values
    if state.interrupts:
        for a in state.interrupts[0].value["action_requests"]:
            print(f"\n[等待主管审批] {a['description']}")
        print("输入 /approve 或 /reject 原因\n")
        return
    print(f"\n助手：{out['messages'][-1].content}")
    print(f"（route={out.get('route')} outcome={out.get('outcome')} order_id={out.get('order_id')} "
          f"ticket_id={out.get('ticket_id')}）\n")
    if user:  # 正式环境由 worker 做；命令行里直接抽取
        ai = [m.text for m in out["messages"][:-1] if isinstance(m, AIMessage) and m.text]
        print(f"（记忆：{(await app.memories.learn(user, text, ai[-1] if ai else '')).as_prompt() or '无'}）\n")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("messages", nargs="*", help="依次发送的用户消息；不给就进入交互模式")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--thread", help="接着已有的会话")
    ap.add_argument("--user", help="带长期记忆，任意名字；同名用户在新会话里也记得")
    args = ap.parse_args()
    async with open_storage() as storage:
        await chat(await build_app(storage.checkpointer, storage.store), args)


async def chat(app, args) -> None:
    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:8]}"
    user = f"cli:{args.user}" if args.user else None
    print(f"thread_id={thread_id}\n")
    if args.messages:
        for text in args.messages:
            print(f"用户：{text}")
            await turn(app, thread_id, text, args.quiet, user)
        return
    while True:
        try:
            text = input("用户：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("exit", "quit"):
            break
        if text:
            await turn(app, thread_id, text, args.quiet, user)


if __name__ == "__main__":
    asyncio.run(main())
