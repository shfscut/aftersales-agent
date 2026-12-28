from aftersales.rag.loader import join_text


def test_join_cjk_without_space():
    assert join_text("调整佩戴位置，让发声单元贴近耳", "屏") == "调整佩戴位置，让发声单元贴近耳屏"


def test_join_cjk_and_latin_with_space():
    assert join_text("游泳时请切换到", "MP3") == "游泳时请切换到 MP3"
    assert join_text("同一时间只能连接 1", "台设备") == "同一时间只能连接 1 台设备"


def test_join_punct_without_space():
    assert join_text("支持 LE Audio、", "多点连接") == "支持 LE Audio、多点连接"


def test_table_cell_wrap_keeps_spacing():
    from aftersales.rag.loader import _table_markdown

    class T:
        def extract(self):
            return [["问题", "解决方法"], ["电脑上看不到「NIMBO\nX2」U 盘", "盖上盒盖 10\n秒后再取出"]]

    assert _table_markdown(T()).splitlines()[2] == "|电脑上看不到「NIMBO X2」U 盘|盖上盒盖 10 秒后再取出|"


def test_every_source_line_survives_pdf_parsing():
    """说明书源文件的每一行（去掉 Markdown 标记、空白归一后）都要在 PDF 解析结果里原样出现。"""
    import re
    from pathlib import Path

    from aftersales.rag.documents import load_pdf_lines

    root = Path(__file__).resolve().parents[1] / "data/manuals"
    norm = lambda x: re.sub(r"[|\s]+", " ", x).strip()  # noqa: E731
    lost = []
    for md in sorted((root / "src").glob("*.md")):
        _, lines = load_pdf_lines(root / "pdf" / f"{md.stem}.pdf")
        parsed = norm("\n".join(line.text.replace("|", " ") for line in lines))
        for raw in md.read_text(encoding="utf-8").splitlines():
            t = norm(re.sub(r"^(#+|>|-|\d+\.)\s*", "", raw.strip()).replace("|", " "))
            if t and set(t) - set("- ") and t not in parsed:
                lost.append(f"{md.stem}: {raw[:60]}")
    assert lost == []
