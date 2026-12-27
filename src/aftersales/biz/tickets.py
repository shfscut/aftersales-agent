"""转人工工单：图里的代码节点（无答案、工具失败）通过这个接口建工单。

线上走 MCP server 的 create_ticket；测试用内存实现。
"""

import json
import logging
import uuid
from typing import Protocol

from langchain_core.tools import BaseTool

log = logging.getLogger(__name__)


class TicketService(Protocol):
    async def create(self, thread_id: str, reason: str, summary: str) -> str | None:
        """同一会话、同一原因只建一张工单（幂等），返回 ticket_id；建不成返回 None。"""
        ...


class InMemoryTicketService:
    def __init__(self) -> None:
        self.tickets: dict[tuple[str, str], dict] = {}

    async def create(self, thread_id: str, reason: str, summary: str) -> str | None:
        key = (thread_id, reason)
        if key not in self.tickets:
            self.tickets[key] = {"ticket_id": f"tk_{uuid.uuid4().hex[:6]}", "summary": summary}
        return self.tickets[key]["ticket_id"]


def tool_result_json(result) -> dict:
    """MCP 工具的返回值是 JSON 文本，或内容块列表（[{type: text, text: ...}]）。"""
    if isinstance(result, tuple):  # content_and_artifact
        result = result[0]
    if isinstance(result, list):
        result = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
    try:
        return json.loads(result) if isinstance(result, str) else dict(result)
    except (ValueError, TypeError):
        return {}


class McpTicketService:
    """调 MCP 的 create_ticket。MCP 本身挂了也不能让兜底再抛异常：返回 None，由话术说明稍后联系。"""

    def __init__(self, create_ticket_tool: BaseTool):
        self.tool = create_ticket_tool

    async def create(self, thread_id: str, reason: str, summary: str) -> str | None:
        try:
            # 审批过期等收尾在图外建工单，没有图的 config 可继承；显式带上 thread_id，追踪才能归到会话
            out = await self.tool.ainvoke({"thread_id": thread_id, "reason": reason, "summary": summary},
                                          config={"metadata": {"thread_id": thread_id}})
        except Exception:
            log.exception("create_ticket 失败 thread=%s reason=%s", thread_id, reason)
            return None
        return tool_result_json(out).get("ticket_id")
