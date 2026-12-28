"""长期记忆：抽取结果的代码校验、合并规则、产品问答怎么用记忆。模型是假的。"""

import asyncio

import pytest
from langchain_core.messages import HumanMessage

from aftersales.biz.tickets import InMemoryTicketService
from aftersales.graphs.product_qa import Answer, QAContext, build_product_qa_graph
from aftersales.memory import Extraction, Profile, _states_a_fact, extract
from tests.fakes import FakeRetriever, FakeStructuredLLM, manual_doc


@pytest.mark.parametrize("quote, text, ok", [
    ("我用安卓", "我用安卓", True),
    ("我用安卓", "我用安卓，X2 能连吗？", True),
    ("安卓", "X2 能连安卓吗", False),
    ("我用 iPhone", "如果我用 iPhone，能用 LE Audio 吗", False),  # 只摘了半句，漏掉「如果」
    ("我用苹果", "我用安卓", False),  # 编出来的原话
    ("", "你好", False),
])
def test_only_statements_from_the_user_count(quote, text, ok):
    assert _states_a_fact(quote, text) is ok


def test_extract_drops_result_without_valid_quote_and_retries_none():
    good = Extraction(quote="我用安卓", phone_os="android")
    assert asyncio.run(extract(FakeStructuredLLM([None, good]), "我用安卓")).phone_os == "android"
    assert asyncio.run(extract(FakeStructuredLLM([good]), "X2 能连安卓吗")) == Profile()
    with pytest.raises(ValueError):
        asyncio.run(extract(FakeStructuredLLM([None] * 3), "我用安卓"))


def test_asking_about_a_product_does_not_mean_owning_it():
    out = Extraction(quote="我用安卓", phone_os="android", products=["Nimbo Air X1"])
    assert asyncio.run(extract(FakeStructuredLLM([out]), "我用安卓，X1 防水吗")) == Profile(phone_os="android")
    out = Extraction(quote="我是华为的", phone_os="android", products=["Nimbo Air X1"])
    assert asyncio.run(extract(FakeStructuredLLM([out]), "我是华为的，怎么连 X1")) == Profile(phone_os="android")
    out = Extraction(quote="我的 Pro 充电盒坏了", products=["Nimbo Pro"])
    assert asyncio.run(extract(FakeStructuredLLM([out]), "我的 Pro 充电盒坏了")).products == ["Nimbo Pro"]


def test_merge_newer_os_wins_and_lists_accumulate():
    old = Profile(phone_os="android", products=["Nimbo Pro"], scenes=["跑步"])
    new = old.merged(Profile(phone_os="ios", products=["Nimbo Air X1"]))
    assert new == Profile(phone_os="ios", products=["Nimbo Air X1", "Nimbo Pro"], scenes=["跑步"])
    assert new.merged(Profile()) == new


def ask(memory, answers=("a",)):
    llm = FakeStructuredLLM([Answer(quote="q", answer=a, answerable=True, cited=[1]) for a in answers],
                            rewritten="安卓手机怎么连接 X1")
    retriever = FakeRetriever(docs=[manual_doc()], seen=[])
    ctx = QAContext(retriever=retriever, llm=llm, tickets=InMemoryTicketService(), thread_id="t", memory=memory)
    llm.out = asyncio.run(build_product_qa_graph().ainvoke({"messages": [HumanMessage("X1 怎么连手机")]}, context=ctx))
    return llm, retriever


def test_product_qa_uses_memory_in_rewrite_and_answer():
    llm, retriever = ask("手机系统：安卓")
    assert retriever.seen == ["安卓手机怎么连接 X1"]
    assert "手机系统：安卓" in llm.rewrite_prompts[0][0].content and "手机系统：安卓" in llm.prompts[0][0].content


def test_product_qa_without_memory_is_unchanged():
    llm, retriever = ask("")
    assert llm.rewrite_prompts == [] and retriever.seen == ["X1 怎么连手机"]
    assert "已知用户" not in llm.prompts[0][0].content


def test_blank_answer_is_retried_then_handed_off():
    llm, _ = ask("", ["", "可以"])
    assert llm.out["outcome"] == "answered" and llm.out["messages"][-1].content == "可以"
    llm, _ = ask("", [""] * 5)
    assert llm.out["outcome"] == "no_answer" and llm.out["messages"][-1].content
