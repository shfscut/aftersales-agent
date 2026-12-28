"""MCP server 真实链路：需要 docker compose 的 Postgres、make seed-biz、make mcp 已启动。

    uv run pytest -m real tests/test_real_mcp.py
"""

import asyncio
import time

import pytest

from aftersales.app import load_mcp_tools
from aftersales.biz.db import connect, reset_writes
from aftersales.biz.tickets import tool_result_json

pytestmark = pytest.mark.real


@pytest.fixture(scope="module")
def tools():
    reset_writes()
    return {t.name: t for t in asyncio.run(load_mcp_tools())}


def call(tool, **args):
    return tool_result_json(asyncio.run(tool.ainvoke(args)))


def test_lists_four_tools(tools):
    assert set(tools) == {"query_order", "check_warranty", "create_rma", "create_ticket"}


def test_query_order_1001(tools):
    out = call(tools["query_order"], order_id="1001")
    assert out["found"] and out["product"] == "Nimbo Air X1" and out["open_rma"] is None


def test_unknown_order(tools):
    assert call(tools["query_order"], order_id="0000")["found"] is False


def test_check_warranty_1001_in_warranty_past_exchange(tools):
    out = call(tools["check_warranty"], order_id="1001", issue="左耳没声音")
    assert out["days_since_delivery"] == 20 and out["in_warranty"] and not out["exchange_eligible"]


def test_create_rma_idempotent_per_order(tools):
    a = call(tools["create_rma"], order_id="1002", reason="七天无理由")
    b = call(tools["create_rma"], order_id="1002", reason="再提一次")
    assert a["created"] is True and b["created"] is False and a["rma_id"] == b["rma_id"]
    assert call(tools["query_order"], order_id="1002")["open_rma"]["rma_id"] == a["rma_id"]


def test_create_ticket_idempotent_per_thread_reason(tools):
    a = call(tools["create_ticket"], thread_id="th_mcp", reason="no_answer", summary="q1")
    b = call(tools["create_ticket"], thread_id="th_mcp", reason="no_answer", summary="q2")
    assert a["ticket_id"] == b["ticket_id"]
    with connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM biz.tickets WHERE thread_id = 'th_mcp'").fetchone()["n"] == 1


def test_injected_timeout_order_raises_within_client_timeout(tools):
    start = time.monotonic()
    with pytest.raises(Exception):  # noqa: B017  超时在哪一层抛出，异常类型不同
        asyncio.run(asyncio.wait_for(tools["query_order"].ainvoke({"order_id": "1099"}), timeout=8))
    assert time.monotonic() - start < 8
