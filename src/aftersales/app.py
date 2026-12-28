"""把真实依赖组装起来：MCP 工具、模型、检索器 → 顶层图 + 每次调用的 context。

    app = await build_app()
    out = await app.graph.ainvoke({"messages": [...]}, app.config(thread_id), context=app.context(thread_id))
"""

from dataclasses import dataclass
from datetime import timedelta

from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from aftersales.biz.tickets import McpTicketService
from aftersales.config import get_settings
from aftersales.graphs.aftersales import build_aftersales_agent
from aftersales.graphs.main import AppContext, build_main_graph
from aftersales.llm import get_chat_model
from aftersales.memory import Memories
from aftersales.rag.retrievers import build_retriever


async def load_mcp_tools() -> list[BaseTool]:
    s = get_settings()
    client = MultiServerMCPClient(
        {"biz": {"transport": "streamable_http", "url": s.mcp_url,
                 "timeout": timedelta(seconds=s.mcp_timeout_s),
                 "sse_read_timeout": timedelta(seconds=s.mcp_timeout_s)}},
        handle_tool_errors=False,  # 异常交给 ToolFailureHandoff 处理，不变成普通错误文本给模型
    )
    return await client.get_tools()


@dataclass
class App:
    graph: object
    retriever: BaseRetriever
    tickets: McpTicketService
    router_llm: object
    qa_llm: object
    memories: Memories | None = None

    def context(self, thread_id: str, user_id: str | None = None) -> AppContext:
        return AppContext(thread_id=thread_id, user_id=user_id, router_llm=self.router_llm, qa_llm=self.qa_llm,
                          retriever=self.retriever, tickets=self.tickets,
                          no_answer_threshold=get_settings().no_answer_threshold)

    @staticmethod
    def config(thread_id: str) -> dict:
        # LangGraph 会把 thread_id 带到每个子 run 的 metadata，LangSmith 按它把多轮归到一个会话
        return {"configurable": {"thread_id": thread_id}, "run_name": "aftersales_turn"}


async def build_app(checkpointer=None, store=None) -> App:
    s = get_settings()
    tools = await load_mcp_tools()
    cheap = get_chat_model("cheap")
    agent = build_aftersales_agent(get_chat_model("strong"), tools, fallback_model=cheap,
                                   tool_timeout_s=s.mcp_timeout_s)
    ticket_tool = next(t for t in tools if t.name == "create_ticket")
    # 路由输出很短，正常 1–3 秒；网关偶发卡顿时 10 秒超时重试 1 次，不硬等 60 秒
    router_llm = get_chat_model("cheap", timeout=10, max_retries=1)
    qa_llm = get_chat_model("cheap", timeout=20, max_retries=1)  # 问答回答短，正常 2–5 秒
    return App(graph=build_main_graph(agent, checkpointer=checkpointer, store=store), retriever=build_retriever("hybrid_rerank"),
               tickets=McpTicketService(ticket_tool), router_llm=router_llm, qa_llm=qa_llm,
               memories=Memories(store, qa_llm) if store is not None else None)
