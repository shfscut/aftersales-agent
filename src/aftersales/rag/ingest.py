"""导入说明书：python -m aftersales.rag.ingest [--raw]

--raw 生成不带「文档 > 章节」前缀的对照表（manual_chunks_raw），评测用来对比前缀的效果。
重复执行结果相同：整表重建，chunk id 由 doc_id + 序号 + 内容 hash 决定。
"""

import argparse
from pathlib import Path

from aftersales.config import get_settings
from aftersales.rag.documents import split_document
from aftersales.rag.store import get_vectorstore, rebuild_table

PDF_DIR = Path(__file__).resolve().parents[3] / "data/manuals/pdf"


def ingest(heading_prefix: bool = True) -> tuple[str, int]:
    table = get_settings().chunk_table + ("" if heading_prefix else "_raw")
    docs = [d for pdf in sorted(PDF_DIR.glob("*.pdf")) for d in split_document(pdf, heading_prefix=heading_prefix)]
    rebuild_table(table)
    get_vectorstore(table).add_documents(docs, ids=[d.id for d in docs])
    return table, len(docs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()
    table, n = ingest(heading_prefix=not args.raw)
    print(f"{table}: {n} chunks")
