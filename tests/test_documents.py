from aftersales.rag.documents import Line, repair_lines


def texts(xs):
    return [x.text for x in repair_lines([Line(x, 1) for x in xs])]


def test_repair_br_in_table_cell():
    assert texts(["|声音小|调整位置，让发声单元贴近耳<br>屏|"]) == ["|声音小|调整位置，让发声单元贴近耳屏|"]


def test_repair_orphan_token_back_into_paragraph():
    assert texts(["游泳时请切换到 模式。", "MP3", "## 7. MP3 模式"]) == ["游泳时请切换到 MP3 模式。", "## 7. MP3 模式"]


def test_repair_leaves_normal_short_lines():
    assert texts(["Nimbo Pro 是旗舰款。", "2"]) == ["Nimbo Pro 是旗舰款。", "2"]
