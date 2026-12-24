"""把 data/manuals/src/*.md 渲染成带表格的 PDF（data/manuals/pdf/）。

只支持说明书用到的 Markdown 子集：标题、段落、列表、引用、表格。
PDF 已提交进仓库，这个脚本只在改说明书时本地运行：
    uv run python scripts/render_manuals.py [字体路径]
"""

import re
import sys
from pathlib import Path

from fpdf import FPDF
from fpdf.fonts import FontFace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/manuals/src"
OUT = ROOT / "data/manuals/pdf"
DEFAULT_FONT = "/Library/Fonts/Arial Unicode.ttf"


class ManualPDF(FPDF):
    def __init__(self, title: str, font_path: str):
        super().__init__(format="A5")
        self.doc_title = title
        self.add_font("cjk", "", font_path)
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(14, 14, 14)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("cjk", size=7)
        self.set_text_color(140)
        self.cell(0, 5, self.doc_title, align="R")
        self.ln(8)
        self.set_text_color(0)

    def footer(self):
        self.set_y(-10)
        self.set_font("cjk", size=7)
        self.set_text_color(140)
        self.cell(0, 5, f"- {self.page_no()} -", align="C")
        self.set_text_color(0)


def render(md_path: Path, font_path: str) -> Path:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()
    pdf = ManualPDF(title, font_path)
    pdf.add_page()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"-+", c) for c in cells):
                    rows.append(cells)
                i += 1
            pdf.set_font("cjk", size=8)
            with pdf.table(
                line_height=5,
                headings_style=FontFace(fill_color=(235, 238, 245)),
                col_widths=(1, 2) if len(rows[0]) == 2 else None,
            ) as table:
                for r in rows:
                    row = table.row()
                    for c in r:
                        row.cell(c)
            pdf.ln(3)
            continue
        if line.startswith("# "):
            pdf.set_font("cjk", size=16)
            pdf.multi_cell(0, 9, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("cjk", size=12)
            pdf.multi_cell(0, 7, line[3:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.set_font("cjk", size=10)
            pdf.multi_cell(0, 6, line[4:], new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("> "):
            pdf.set_font("cjk", size=7)
            pdf.set_text_color(120)
            pdf.multi_cell(0, 4.5, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(0)
            pdf.ln(1)
        elif line.startswith("- "):
            pdf.set_font("cjk", size=9)
            pdf.multi_cell(0, 5, "• " + line[2:], new_x="LMARGIN", new_y="NEXT")
        elif re.match(r"\d+\. ", line):
            pdf.set_font("cjk", size=9)
            pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
        elif line:
            pdf.set_font("cjk", size=9)
            pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        i += 1

    out = OUT / (md_path.stem + ".pdf")
    pdf.output(str(out))
    return out


if __name__ == "__main__":
    font = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FONT
    OUT.mkdir(parents=True, exist_ok=True)
    for md in sorted(SRC.glob("*.md")):
        out = render(md, font)
        print(out.relative_to(ROOT))
