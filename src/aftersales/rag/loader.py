"""用 PyMuPDF 把说明书 PDF 解析成每页一个 Markdown Document（LangChain BaseLoader）。

PyMuPDF 只给文字块、字号、坐标和表格检测，结构要自己还原：
  1. page.find_tables() 找表格 → 转成 Markdown 表格；表格区域内的文字不再当正文处理
  2. 其余文字按行坐标拼成视觉行，同一行里被拆开的中英文片段合并回去
  3. 按字号判断标题级别；页眉、页脚按位置去掉
  4. 自动换行的正文拼回一段（按坐标判断，不按块）：中文之间不加空格，中英文 / 数字之间补一个空格
"""

import re
from collections.abc import Iterator
from pathlib import Path

import pymupdf
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

# pyright: reportOptionalMemberAccess=false, reportCallIssue=false, reportArgumentType=false, reportAttributeAccessIssue=false, reportOptionalOperand=false
H1, H2, H3 = 15.0, 11.5, 9.5  # 字号阈值
HEADER_Y, FOOTER_MARGIN = 50, 30
WRAP_MARGIN = 60  # 上一行右端离页面右边缘不到这么多，算自动换行
_ITEM = re.compile(r"^(•|\d+\.)\s")


def _kind(ch: str) -> str:
    if not ch:
        return ""
    if ch.isascii() and ch.isalnum():
        return "latin"
    if "\u4e00" <= ch <= "\u9fff":
        return "cjk"
    return "punct"


def join_text(left: str, right: str) -> str:
    """拼接换行处的两段文字：中英文或英文之间补空格，中文之间、标点两侧不补。"""
    left, right = left.rstrip(), right.lstrip()
    a, b = _kind(left[-1:]), _kind(right[:1])
    sep = " " if {a, b} in ({"latin"}, {"latin", "cjk"}) else ""
    return left + sep + right


def _inside(bbox, rect) -> bool:
    x0, y0, x1, y1 = bbox
    cy = (y0 + y1) / 2
    return rect.x0 - 1 <= x0 and x1 <= rect.x1 + 1 and rect.y0 - 1 <= cy <= rect.y1 + 1


def _table_markdown(table) -> str:
    def cell(c: str | None) -> str:  # 单元格内自动换行，同样按中英文规则拼回
        parts = (c or "").split("\n")
        out = parts[0]
        for part in parts[1:]:
            out = join_text(out, part)
        return out

    rows = [[cell(c) for c in row] for row in table.extract()]
    out = ["|" + "|".join(rows[0]) + "|", "|" + "|".join("---" for _ in rows[0]) + "|"]
    out += ["|" + "|".join(r) + "|" for r in rows[1:]]
    return "\n".join(out)


def page_to_markdown(page: pymupdf.Page) -> str:
    tables = page.find_tables().tables
    rects = [pymupdf.Rect(t.bbox) for t in tables]
    elements: list[tuple[float, str]] = [(r.y0, _table_markdown(t)) for t, r in zip(tables, rects, strict=True)]

    height, right = page.rect.height, page.rect.width
    # 1. 全页的文字行（去掉表格内的），按 y 坐标合并成视觉行：同一行里中英文常被拆成几段
    visual: dict[int, list] = {}
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            if any(_inside(line["bbox"], r) for r in rects):
                continue
            visual.setdefault(round(line["bbox"][1]), []).extend(line["spans"])

    # 2. 逐行判断：标题 / 段落开头 / 接上一行。PyMuPDF 常把一段的换行拆进不同的块，所以按坐标判断，
    #    不按块判断：上一行写到了右边距附近、且行距正常，说明是自动换行，拼回同一段
    para, para_y, prev_x1, prev_y = "", 0.0, 0.0, -100.0
    for y in sorted(visual):
        spans = sorted(visual[y], key=lambda s: s["bbox"][0])
        text = "".join(s["text"] for s in spans).strip()
        if not text or (y < HEADER_Y and page.number > 0) or y > height - FOOTER_MARGIN:
            continue
        size = max(s["size"] for s in spans)
        x1 = max(s["bbox"][2] for s in spans)
        if size >= H3:
            if para:
                elements.append((para_y, para))
                para = ""
            level = "#" if size >= H1 else "##" if size >= H2 else "###"
            elements.append((y, f"{level} {text}"))
        elif para and not _ITEM.match(text) and prev_x1 > right - WRAP_MARGIN and y - prev_y < size * 2:
            para = join_text(para, text)
        else:
            if para:
                elements.append((para_y, para))
            para, para_y = text, y
        prev_x1, prev_y = x1, y
    if para:
        elements.append((para_y, para))

    lines = [t for _, t in sorted(elements, key=lambda e: e[0])]
    return "\n".join("- " + line[2:] if line.startswith("• ") else line for line in lines)


class ManualPDFLoader(BaseLoader):
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def lazy_load(self) -> Iterator[Document]:
        with pymupdf.open(self.path) as doc:
            for page in doc:
                yield Document(
                    page_content=page_to_markdown(page),
                    metadata={"source": self.path.name, "doc_id": self.path.stem, "page": page.number + 1},
                )
