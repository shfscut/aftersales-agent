"""golden 集核对：先由机器把明显没问题的题筛掉，只把拿不准的题交给人看。

    uv run python evals/check_golden.py            # 输出 evals/results/golden-check-<时间>.md

两层检查：
1. 确定性规则（不花钱）
   E1 证据缺失：某组证据在指定文档里找不到同时包含全部关键词的 chunk → 题目或关键词写错
   E2 证据过宽：某组证据在该文档里命中 > 3 个 chunk → 检索评测会「白捡」命中，关键词要更具体
   E3 参考答案里的数字、英文词不在证据 chunk 里 → 参考答案可能写错或证据没覆盖
   E4 问题点名的产品和证据文档对不上
2. 模型盲答（两个不同厂商的模型，看不到参考答案）
   每个模型拿到全部说明书全文 + 问题，独立回答，并给出原文依据、是否能回答、题目有没有歧义；
   再由裁判把盲答和参考答案对比：一致 / 部分一致 / 矛盾。
   M1 两个模型都和参考答案矛盾（高优先级：参考答案很可能错）
   M2 只有一个模型矛盾或部分一致（中优先级）
   M3 无答案题，有模型认为能答（看它给的原文依据，可能其实有答案）
   M4 可回答题，有模型认为说明书里没有答案
   M5 有模型认为题目有歧义
没有任何标记的题算「机器通过」，不需要人看。模型结果缓存在 data/.cache/golden-check/，重跑不花钱。
人工看过、结论是「不改」的题记进 evals/golden/reviewed.json（带题目内容的哈希）：
内容没变就归入「人工已核对」，不再列出；题目改过，哈希对不上，会重新列出。
"""

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersales.config import get_settings  # noqa: E402
from aftersales.llm import get_chat_model  # noqa: E402
from aftersales.rag.cache import DiskCache  # noqa: E402
from aftersales.rag.documents import split_document  # noqa: E402

GOLDEN = ROOT / "evals/golden/rag.jsonl"
REVIEWED = ROOT / "evals/golden/reviewed.json"
PDF_DIR = ROOT / "data/manuals/pdf"
PRODUCT_DOC = {"X1": "nimbo-air-x1", "X2": "nimbo-swim-x2", "Pro": "nimbo-pro"}
WIDE = 3


class Blind(BaseModel):
    quote: str = Field(default="", description="说明书中能回答问题的原文，可以多段；没有就留空")
    answer: str = Field(default="", description="你的回答")
    answerable: bool = Field(description="说明书里是否有足够信息回答")
    ambiguous: bool = Field(description="问题本身是否有歧义（指代不清、可以有多种合理理解）")
    ambiguity: str = Field(default="", description="有歧义时说明原因")


class Compare(BaseModel):
    verdict: str = Field(description="agree / partial / conflict")
    reason: str


BLIND_PROMPT = """下面是 Nimbo 耳机的全部说明书和售后政策。只根据这些内容回答用户问题，按字段填写。
不要用常识补充说明书里没有的信息。
判断歧义时：问题没点名产品、但答案对所有产品都一样（例如售后政策），不算歧义；
只有不同理解会得到不同答案时，才算歧义。

{corpus}"""

COMPARE_PROMPT = """对比两个回答在事实上是否一致：
- agree：模型回答包含参考答案的全部关键事实，且没有矛盾。模型多写的补充信息、注意事项不影响判定
- partial：模型回答缺少参考答案里的某个关键事实；或模型给出了参考答案没有的、会改变结论的条件（例如参考说「可以」，模型说「只有在某条件下才可以」）
- conflict：关键事实矛盾，或一个说能回答、一个说不能
问题：{q}
参考答案：{ref}
模型回答：{ans}"""


def hash_text(text: str) -> str:  # 提示词改了，缓存自动失效
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def case_hash(case) -> str:
    return hash_text(json.dumps([case["question"], case["evidence"], case["reference"]], ensure_ascii=False))


def chunk_union(chunks, group):
    return [c for c in chunks if c.metadata["doc_id"] == group["doc"] and all(k in c.page_content for k in group["kw"])]


def rule_checks(case, chunks) -> list[str]:
    flags = []
    hits_all = []
    for g in case["evidence"]:
        hits = chunk_union(chunks, g)
        if not hits:
            flags.append(f"E1 证据缺失：{g['doc']} 里没有同时包含 {g['kw']} 的 chunk")
        elif len(hits) > WIDE:
            flags.append(f"E2 证据过宽：{g['kw']} 在 {g['doc']} 命中 {len(hits)} 个 chunk")
        hits_all += hits
    if case["evidence"] and hits_all:
        text = "".join(c.page_content for c in hits_all)
        tokens = set(re.findall(r"[A-Za-z][A-Za-z0-9.-]*|\d+(?:\.\d+)?", case["reference"]))
        missing = sorted(t for t in tokens if t not in text)
        if missing:
            flags.append(f"E3 参考答案里的 {missing} 不在证据 chunk 里")
    for name, doc in PRODUCT_DOC.items():
        if re.search(rf"(?<![A-Za-z]){name}(?![A-Za-z0-9])", case["question"]):
            docs = {g["doc"] for g in case["evidence"]}
            if case["evidence"] and doc not in docs and "nimbo-service-policy" not in docs:
                flags.append(f"E4 问题提到 {name}，证据却来自 {sorted(docs)}")
    return flags


def build_corpus(chunks) -> str:
    by_doc: dict[str, list[str]] = {}
    for c in chunks:
        by_doc.setdefault(c.metadata["doc_id"], []).append(c.page_content)
    return "\n\n".join("\n".join(v) for v in by_doc.values())


def invoke_structured(runnables, inp, attempts: int = 3):
    """依次尝试每个模型，每个最多 attempts 次；模型没调用结构化输出的工具时返回 None。"""
    for runnable in runnables if isinstance(runnables, list) else [runnables]:
        for _ in range(attempts):
            out = runnable.invoke(inp)
            if out is not None:
                return out
    raise RuntimeError("模型连续多次没有返回结构化结果")


def cached_call(cache, key, fn):
    hit = cache.get(key)
    if hit is not None:
        return hit
    value = fn()
    cache.set(key, value)
    return value


def model_checks(case, corpus, blinders, judge, cache) -> tuple[list[str], dict]:
    flags, detail = [], {}
    conflicts = partials = 0
    for name, model in blinders.items():
        key = json.dumps([name, case["question"], corpus[:64], len(corpus), hash_text(BLIND_PROMPT)])
        b = cached_call(cache, "blind\n" + key, lambda: invoke_structured(
            model, [("system", BLIND_PROMPT.format(corpus=corpus)), ("human", case["question"])]).model_dump())
        detail[name] = b
        if b["ambiguous"]:
            flags.append(f"M5 {name} 认为题目有歧义：{b['ambiguity']}")
        if case["type"] == "no_answer":
            if b["answerable"]:
                flags.append(f"M3 无答案题，{name} 认为能答：{b['answer']}（依据：{b['quote'][:80]}）")
            continue
        if not b["answerable"]:
            flags.append(f"M4 {name} 认为说明书里没有答案")
            conflicts += 1
            continue
        ckey = "compare\n" + json.dumps([name, case["question"], case["reference"], b["answer"], hash_text(COMPARE_PROMPT)])
        c = cached_call(cache, ckey, lambda: invoke_structured(
            judge, COMPARE_PROMPT.format(q=case["question"], ref=case["reference"], ans=b["answer"])).model_dump())
        detail[name]["compare"] = c
        if c["verdict"] == "conflict":
            conflicts += 1
        elif c["verdict"] == "partial":
            partials += 1
    if case["type"] != "no_answer":
        if conflicts == len(blinders):
            flags.insert(0, "M1 两个模型都和参考答案矛盾")
        elif conflicts or partials:
            flags.append(f"M2 {conflicts} 个模型矛盾、{partials} 个模型部分一致")
    return flags, detail


def priority(flags) -> int:
    if any(f.startswith(("E1", "M1")) for f in flags):
        return 0
    if any(f.startswith(("E3", "E4", "M3", "M4")) for f in flags):
        return 1
    return 2


def main():
    s = get_settings()
    cases = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = [d for p in sorted(PDF_DIR.glob("*.pdf")) for d in split_document(p)]
    corpus = build_corpus(chunks)
    blinders = {
        # 网关上的 Claude 不支持强制 tool_choice，统一用 auto；模型偶尔不调用工具，由 invoke_structured 重试
        s.strong_model: get_chat_model("strong").with_structured_output(Blind, method="function_calling", tool_choice="auto"),
        s.judge_model: get_chat_model("judge").with_structured_output(Blind, method="function_calling", tool_choice="auto"),
    }
    judge = [  # 便宜模型偶尔连续不返回结构化结果，再用 judge 模型兜底
        get_chat_model("cheap").with_structured_output(Compare, method="function_calling"),
        get_chat_model("judge").with_structured_output(Compare, method="function_calling", tool_choice="auto"),
    ]
    cache = DiskCache("golden-check")

    reviewed = json.loads(REVIEWED.read_text(encoding="utf-8")) if REVIEWED.exists() else {}
    flagged, passed, accepted = [], [], []
    for case in cases:
        flags = rule_checks(case, chunks)
        mflags, detail = model_checks(case, corpus, blinders, judge, cache)
        flags += mflags
        r = reviewed.get(case["id"])
        if flags and r and r["hash"] == case_hash(case):
            print(f"{case['id']} 人工已核对")
            accepted.append((case, r["note"]))
            continue
        if flags and r:
            flags.append("R 题目在人工核对后改过，需要重新核对")
        print(f"{case['id']} {'通过' if not flags else '待看 ' + ' / '.join(f[:2] for f in flags)}")
        (flagged if flags else passed).append((case, flags, detail))

    flagged.sort(key=lambda x: (priority(x[1]), x[0]["id"]))
    lines = [
        f"# golden 核对报告（{datetime.now():%Y-%m-%d %H:%M}）", "",
        f"共 {len(cases)} 题：机器通过 {len(passed)} 题，人工已核对 {len(accepted)} 题，待人工看 {len(flagged)} 题。",
        f"盲答模型：{', '.join(blinders)}；对比裁判：{s.cheap_model}。", "",
        "## 怎么看", "",
        "每题按下面的顺序核对，只改 `evals/golden/rag.py`，改完运行 `make pdf` 重新生成 jsonl，再重跑本脚本：", "",
        "1. 先看「说明书原文」：参考答案的每个事实都能在原文里找到吗？找不到 → 改参考答案。",
        "2. 看两个模型的盲答：它们和参考答案不一样的地方，谁对？以原文为准。模型对 → 改参考答案；参考对 → 不用改（模型答错不是 golden 的问题）。",
        "3. 有歧义标记（M5）：换一种问法，让问题只有一种理解，比如补上产品名。",
        "4. 无答案题被认为能答（M3）：看模型给的依据。原文确实能回答 → 改成可回答题并补证据和参考答案；只是相关但答不了 → 保留。",
        "5. 证据问题（E1–E4）：E1 改关键词；E2 换成更具体的关键词（比如用表格里的整格内容）；E3 核对数字；E4 核对问题和证据是不是同一款产品。",
        "6. 看完一题在下面的方框里打勾，写结论（不改 / 改了什么）。结论是「不改」的，把题号、结论记进 `evals/golden/reviewed.json`，下次不再列出。", "",
        "优先级：🔴 很可能有错 → 🟡 需要判断 → ⚪ 轻微（通常不用改）。", "",
    ]
    icon = {0: "🔴", 1: "🟡", 2: "⚪"}
    for case, flags, detail in flagged:
        lines += [f"## {icon[priority(flags)]} {case['id']}（{case['type']}）{case['question']}", ""]
        lines += ["- [ ] 结论：", ""]
        lines += [f"- {f}" for f in flags] + [""]
        lines += [f"**参考答案**：{case['reference'] or '（无答案题）'}", ""]
        for g in case["evidence"]:
            for c in chunk_union(chunks, g)[:2]:
                lines += [f"**说明书原文**（{c.metadata['doc_id']} 第 {c.metadata['page']} 页 · {c.metadata['section']}）：", "", "```", c.page_content, "```", ""]
        for name, b in detail.items():
            cmp = b.get("compare")
            verdict = f"，对比：{cmp['verdict']}（{cmp['reason']}）" if cmp else ""
            lines += [f"**{name} 盲答**（能答={b['answerable']}{verdict}）：{b['answer'] or '—'}", "", f"> 依据：{b['quote'] or '—'}", ""]
    lines += ["## 人工已核对（不改）", ""] + [f"- {c['id']}：{note}" for c, note in accepted] + [""]
    lines += ["## 机器通过的题", "", ", ".join(c["id"] for c, _, _ in passed), ""]

    out = ROOT / f"evals/results/golden-check-{datetime.now():%Y%m%d-%H%M%S}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n机器通过 {len(passed)}，人工已核对 {len(accepted)}，待看 {len(flagged)}；报告：{out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
