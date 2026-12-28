"""PDF → 带页码和章节的 chunk。

做法：ManualPDFLoader（PyMuPDF）按页转 Markdown（表格转成 Markdown 表格）→
按标题切成章节 → 章节太长再用 RecursiveCharacterTextSplitter 切 → 每个 chunk 记下起始页码。
"""

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from aftersales.rag.loader import ManualPDFLoader

_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")
_ID_NS = uuid.UUID("6d1b2f0e-5d0a-4a7b-9b39-6f0c3f6c1a11")


@dataclass
class Line:
    text: str
    page: int


def load_pdf_lines(path: Path) -> tuple[str, list[Line]]:
    """返回（文档标题, 按行展开的正文，每行带页码）。"""
    title, lines = "", []
    for page in ManualPDFLoader(path).lazy_load():
        for t in page.page_content.splitlines():
            if not title and t.startswith("# "):
                title = t[2:].strip()
            lines.append(Line(t, page.metadata["page"]))
    return title, lines


def split_document(
    path: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    heading_prefix: bool = True,
) -> list[Document]:
    title, lines = load_pdf_lines(path)
    doc_id = path.stem
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", ""],
        keep_separator="end",
    )

    # 1. 按二、三级标题切章节
    sections: list[tuple[str, list[Line]]] = []
    h2 = h3 = ""
    current: list[Line] = []

    def flush():
        if current:
            path_name = " > ".join(x for x in (h2, h3) if x)
            sections.append((path_name, list(current)))
            current.clear()

    for ln in lines:
        m = _HEADING.match(ln.text)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1:
                continue
            flush()
            if level == 2:
                h2, h3 = text, ""
            else:
                h3 = text
            continue
        current.append(ln)
    flush()

    # 2. 章节内再切，并找回每个 chunk 的起始页
    docs: list[Document] = []
    for section, sec_lines in sections:
        text = "\n".join(line.text for line in sec_lines)
        starts, pos = [], 0
        for line in sec_lines:
            starts.append(pos)
            pos += len(line.text) + 1
        cursor = 0
        for piece in splitter.split_text(text):
            at = text.find(piece[:20], max(0, cursor - chunk_overlap - 20))
            at = cursor if at < 0 else at
            cursor = at + len(piece)
            line_idx = max(i for i, s in enumerate(starts) if s <= at)
            page = sec_lines[line_idx].page
            content = f"【{title} > {section}】\n{piece}" if heading_prefix else piece
            idx = len(docs)
            digest = hashlib.sha1(content.encode()).hexdigest()
            docs.append(
                Document(
                    id=str(uuid.uuid5(_ID_NS, f"{doc_id}:{idx}:{digest}")),
                    page_content=content,
                    metadata={
                        "doc_id": doc_id,
                        "title": title,
                        "section": section,
                        "page": page,
                        "chunk_idx": idx,
                    },
                )
            )
    return docs
