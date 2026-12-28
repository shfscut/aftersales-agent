"""容器第一次启动前的准备：建表、导入订单、导入说明书。可以重复执行。

    python -m aftersales.setup     # docker compose 的 setup 服务会执行

说明书只在内容变了或还没导入时才重新导入：导入要调用 embedding 接口。
"""

import asyncio
import sys

import psycopg

from aftersales import checkpoint
from aftersales.biz.db import init_and_seed
from aftersales.config import Settings, get_settings
from aftersales.rag.documents import split_document
from aftersales.rag.ingest import PDF_DIR, ingest
from aftersales.rag.store import load_all_chunks


def missing_keys(s: Settings) -> list[str]:
    return [name for name, value in (("LLM_API_KEY", s.llm_api_key), ("SILICONFLOW_API_KEY", s.siliconflow_api_key)) if not value]


def manuals_up_to_date() -> bool:
    expected = {d.id for pdf in PDF_DIR.glob("*.pdf") for d in split_document(pdf, heading_prefix=True)}
    try:
        return {d.id for d in load_all_chunks()} == expected  # id 由内容算出，内容变了 id 就变
    except psycopg.errors.UndefinedTable:
        return False


def main() -> None:
    s = get_settings()
    if missing := missing_keys(s):
        sys.exit(f"缺少 {'、'.join(missing)}：先 cp .env.example .env，填好后再启动")
    if not s.supervisor_token:
        print("提醒：没有设置 SUPERVISOR_TOKEN，主管审批页面进不去")
    init_and_seed()
    asyncio.run(checkpoint.setup())
    if manuals_up_to_date():
        print("说明书没有变化，跳过导入")
    else:
        table, n = ingest()
        print(f"说明书已导入 {table}：{n} 段")


if __name__ == "__main__":
    main()
