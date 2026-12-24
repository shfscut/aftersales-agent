"""转人工工单。M1 先用内存实现；M2 换成 MCP server 上的 create_ticket，接口不变。"""

import uuid
from typing import Protocol


class TicketService(Protocol):
    def create(self, thread_id: str, reason: str, summary: str) -> str:
        """同一会话、同一原因只建一张工单（幂等），返回 ticket_id。"""
        ...


class InMemoryTicketService:
    def __init__(self) -> None:
        self.tickets: dict[tuple[str, str], dict] = {}

    def create(self, thread_id: str, reason: str, summary: str) -> str:
        key = (thread_id, reason)
        if key not in self.tickets:
            self.tickets[key] = {"ticket_id": f"tk_{uuid.uuid4().hex[:6]}", "summary": summary}
        return self.tickets[key]["ticket_id"]
