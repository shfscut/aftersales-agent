"""产品问答子图：改写 query → 比较题拆成子问题 → 检索 → 阈值闸门 → 生成带引用的答案 / 拒答并建工单。

    START → rewrite → split → retrieve ─┬─(有一个子问题的最高分 < 阈值)─→ no_answer → END
                                        └─→ generate ─┬─(answerable)──→ END
                                                      └─(不可回答)────→ no_answer → END

split 平时什么都不做；问题在比较多款产品时，每款拆一个子问题，分别检索、分别过闸门。

依赖（检索器、模型、工单服务）通过 LangGraph 的 context_schema 在调用时注入，
图本身不持有任何外部连接，测试时直接换成假的。no_answer 节点是异步的（工单走 MCP），整图用 ainvoke 调用。
"""

import logging
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, ValidationError

from aftersales.biz.tickets import TicketService

log = logging.getLogger(__name__)

MAX_PARSE_ATTEMPTS = 2

PRODUCTS = {"x1", "x2", "pro"}
_PRODUCT_RE = re.compile(r"(?<![a-z0-9])(?:x1|x2|pro)(?![a-z0-9])", re.I)
_ALL_PRODUCTS_RE = re.compile(r"三款|哪款|哪一款|哪几款|每款")

NO_ANSWER_TEXT = "说明书里没有找到能确定回答这个问题的内容，我不想给你不准确的答案。已经帮你转人工客服，工单号 {ticket_id}，客服会在服务时间内联系你。"
NO_ANSWER_TEXT_NO_TICKET = "说明书里没有找到能确定回答这个问题的内容，我不想给你不准确的答案。转人工系统暂时不可用，请稍后再试或拨打客服热线。"

REWRITE_PROMPT = """把用户最后一个问题改写成一个独立、完整的检索问题：补全指代的产品名和上下文，只输出改写后的问题。{memory}"""
REWRITE_MEMORY = """
已知用户的情况：{memory}。只在问题没说清产品或手机系统、而答案取决于它时，用来补全
（连接、配对、传歌这类操作取决于手机系统）；问题已经说明的以问题为准。
拥有多款产品时不要替用户选。"""

REWRITE_EARLIER = """
更早的对话摘要，只用来看懂指代：{earlier}"""
SPLIT_PROMPT = """Nimbo 有三款耳机：Nimbo Air X1、Nimbo Swim X2、Nimbo Pro。
用户的问题可能要比较其中几款。需要比较时，拆成 2 到 3 个子问题：每款产品一个，只问这一款，
直接问要比较的那一项，不要带「哪个更」「比」这类说法。
例：「X1 和 X2 哪个更轻」→「X1 有多重？」「X2 有多重？」
不是在比较这几款产品时（例如 Pro 指的是手机型号），questions 留空。"""
ANSWER_PROMPT = """你是 Nimbo 耳机的售后客服。根据下面编号的资料回答用户问题，按顺序填写：
1. quote：先从资料里摘出能回答问题的原文（可以是表格里的一行）；找不到就留空。
2. answer：根据摘出的原文，用简洁的中文回答；不要提「资料」「编号」等字眼。
3. answerable：quote 能支撑 answer 就填 true。只要资料里有答案就算可回答，哪怕只能回答一部分。
   资料完全没有涉及，或只讲了别的产品而没有讲用户问的这款，才填 false，不要猜。
   资料没写某个功能或状态，不能推断为「不支持」「没有」，也填 false。
4. cited：quote 来自哪几条资料的编号。
{memory}
{context}"""
ANSWER_MEMORY = """
已知用户的情况：{memory}。资料里有按手机系统分别写的步骤时，quote 要摘用户对应的那一种，
answer 必须给出那一种的完整步骤，不能只给通用步骤，也不要给另一种；和问题冲突时以问题为准。
这些情况只用来选择内容，不能当作资料来回答问题。
"""

ANSWER_COMPARE = """
这个问题在比较多款产品，以这一条为准：不填 quote，改填 quotes，每款产品一条，从这一款的资料里逐字摘出回答问题的原文，cited 填全。
某一款的资料没写，就把它的 quote 留空，answerable 填 false。原文必须直接写到要比较的那一项，和问题无关的、要靠别的参数推断的都不算依据，
不能只答其中一款，也不能从「没写」推断「不支持」「不能用」。
"""


class Answer(BaseModel):
    """字段顺序就是生成顺序：先摘原文、再回答、最后判断能否回答，避免模型没看资料就先下结论。"""

    quote: str = Field(default="", description="资料中能回答问题的原文；找不到留空")
    answer: str = Field(default="", description="给用户的回答")
    answerable: bool = Field(description="quote 是否足以支撑回答")
    cited: list[int] = Field(default_factory=list, description="quote 所在资料的编号，从 1 开始")


class ProductQuote(BaseModel):
    product: str = Field(description="产品名：Nimbo Air X1、Nimbo Swim X2 或 Nimbo Pro")
    quote: str = Field(default="", description="这一款的资料里能回答问题的原文，逐字摘抄；没有就留空")


class CompareAnswer(BaseModel):
    """比较题用：每款产品单独摘原文，由代码核对，不靠模型自觉（_all_quoted）。字段顺序同 Answer。"""

    quotes: list[ProductQuote] = Field(default_factory=list, description="每款产品一条")
    answer: str = Field(default="", description="给用户的回答")
    answerable: bool = Field(description="每一款是否都有原文支撑回答")
    cited: list[int] = Field(default_factory=list, description="这些原文所在资料的编号，从 1 开始")


class SubQuestions(BaseModel):
    questions: list[str] = Field(default_factory=list, description="每款产品一个子问题；不需要拆就留空")


class QAState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    queries: list[str]  # 实际检索的问题：平时就是 query，比较题是每款产品一个
    groups: list[list[Document]]  # 每个检索问题各自查到的资料
    docs: list[Document]  # 合并去重后的资料
    citations: list[dict]
    outcome: Literal["answered", "no_answer"]
    ticket_id: str | None


@dataclass
class QAContext:
    retriever: BaseRetriever
    llm: Any  # BaseChatModel；测试里是假的
    tickets: TicketService
    thread_id: str
    no_answer_threshold: float = 0.05
    memory: str = ""  # 用户的长期记忆，空表示没有
    earlier: str = ""  # 较早对话的摘要，空表示没有


def _last_question(state: QAState) -> str:
    return next(str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage))


def rewrite(state: QAState, runtime: Runtime[QAContext]) -> dict:
    question = _last_question(state)
    memory, earlier = runtime.context.memory, runtime.context.earlier
    if sum(isinstance(m, HumanMessage) for m in state["messages"]) == 1 and not memory and not earlier:
        return {"query": question}  # 单轮、没有记忆时不需要改写，省一次模型调用
    prompt = REWRITE_PROMPT.format(memory=REWRITE_MEMORY.format(memory=memory) if memory else "")
    if earlier:
        prompt += REWRITE_EARLIER.format(earlier=earlier)
    msg = runtime.context.llm.invoke([SystemMessage(prompt), *state["messages"]])
    return {"query": msg.content.strip() or question}


def products_in(text: str) -> set[str]:
    return {m.lower() for m in _PRODUCT_RE.findall(text)}


def products_to_compare(query: str) -> set[str]:
    """问题可能在比较哪几款；不像比较题就返回空。"""
    named = products_in(query)
    if len(named) >= 2:
        return named
    return set(PRODUCTS) if not named and _ALL_PRODUCTS_RE.search(query) else set()


def _covers(questions: list[str], products: set[str]) -> bool:
    """每个子问题只问一款，并且要比较的每一款都问到了。漏掉一款，闸门就发现不了它缺资料。"""
    asked = [products_in(q) for q in questions]
    return 2 <= len(questions) <= 3 and all(len(a) == 1 for a in asked) and set().union(*asked) == products


def split(state: QAState, runtime: Runtime[QAContext]) -> dict:
    query = state["query"]
    products = products_to_compare(query)
    if not products:
        return {"queries": [query]}
    llm = runtime.context.llm.with_structured_output(SubQuestions, method="function_calling")
    out: SubQuestions | None = None
    try:
        for _ in range(MAX_PARSE_ATTEMPTS):  # 和 generate 一样，模型偶尔不调用结构化输出的工具
            out = llm.invoke([SystemMessage(SPLIT_PROMPT), HumanMessage(query)])
            if out is not None:
                break
    except Exception as e:
        log.warning("拆分比较题失败，按原问题检索：%r", e)
        return {"queries": [query]}
    questions = out.questions if out else []
    return {"queries": questions if _covers(questions, products) else [query]}


def retrieve(state: QAState, runtime: Runtime[QAContext]) -> dict:
    groups = runtime.context.retriever.batch(state["queries"])
    merged: dict[str | None, Document] = {}
    for d in (d for g in groups for d in g):
        merged.setdefault(d.id, d)
    return {"groups": groups, "docs": list(merged.values())}


def _has_evidence(docs: list[Document], threshold: float) -> bool:
    scores = [d.metadata["rerank_score"] for d in docs if "rerank_score" in d.metadata]
    return bool(docs) and (not scores or max(scores) >= threshold)


def gate(state: QAState, runtime: Runtime[QAContext]) -> Literal["generate", "no_answer"]:
    """确定性闸门：rerank 最高分低于阈值直接拒答，不交给模型判断。没有 rerank 分数时不拦。

    比较题每一款都要过，否则模型会拿一半的数据下结论。
    """
    threshold = runtime.context.no_answer_threshold
    return "generate" if all(_has_evidence(g, threshold) for g in state["groups"]) else "no_answer"


def _plain(text: str) -> str:
    """只留文字和数字：模型摘抄表格时会改动竖线、空格和标点。"""
    return re.sub(r"[\W_]+", "", text).lower()


def _all_quoted(quotes: list[ProductQuote], state: QAState) -> bool:
    """每个子问题的产品都要有一条原文，并且确实出自这个子问题查到的资料。"""
    for query, docs in zip(state["queries"], state["groups"], strict=True):
        source = _plain("\n".join(d.page_content for d in docs))
        parts = [_plain(part) for q in quotes if products_in(q.product) == products_in(query)
                 for part in re.split(r"[\n。；;…]", q.quote)]
        if not any(part and part in source for part in parts):
            return False
    return True


def generate(state: QAState, runtime: Runtime[QAContext]) -> dict:
    docs = state["docs"]
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, start=1))
    comparing = len(state["queries"]) > 1
    structured = runtime.context.llm.with_structured_output(CompareAnswer if comparing else Answer, method="function_calling")
    memory = runtime.context.memory
    extra = ANSWER_MEMORY.format(memory=memory) if memory else ""
    if comparing:
        extra += ANSWER_COMPARE
    system = ANSWER_PROMPT.format(context=context, memory=extra)
    question = _last_question(state)
    if memory:  # 改写时已经按记忆补全了产品和手机系统，一起给模型，它才会选对那一份步骤
        question = f"{question}\n（补全后的问题：{state['query']}）"
    prompt = [SystemMessage(system), HumanMessage(question)]
    ans: Answer | CompareAnswer | None = None
    for _ in range(MAX_PARSE_ATTEMPTS):  # 模型偶尔不调用结构化输出的工具，解析结果为 None
        try:
            ans = structured.invoke(prompt)
        except ValidationError as e:  # 漏填必填字段，和没拿到结果一样处理
            log.warning("回答的结构不完整：%s", e)
            ans = None
        if ans is not None and ans.answerable and not ans.answer.strip():
            ans = None  # 说能回答却没写回答，和没拿到结果一样处理
        if ans is not None:
            break
    if ans is None or not ans.answerable:  # 仍然拿不到就按拒答处理，不把半成品给用户
        return {"outcome": "no_answer"}
    if isinstance(ans, CompareAnswer) and not _all_quoted(ans.quotes, state):
        log.info("比较题有产品缺原文依据，拒答：%s", [q.model_dump() for q in ans.quotes])
        return {"outcome": "no_answer"}
    cited = [docs[i - 1] for i in dict.fromkeys(ans.cited) if 1 <= i <= len(docs)]
    citations = [
        {"chunk_id": d.id, "title": d.metadata["title"], "section": d.metadata["section"], "page": d.metadata["page"]}
        for d in cited
    ]
    return {"messages": [AIMessage(ans.answer)], "citations": citations, "outcome": "answered"}


def after_generate(state: QAState) -> Literal["no_answer", "__end__"]:
    return "no_answer" if state.get("outcome") == "no_answer" else END  # pyright: ignore[reportReturnType]


async def no_answer(state: QAState, runtime: Runtime[QAContext]) -> dict:
    ctx = runtime.context
    ticket_id = await ctx.tickets.create(ctx.thread_id, "no_answer", _last_question(state))
    text = NO_ANSWER_TEXT.format(ticket_id=ticket_id) if ticket_id else NO_ANSWER_TEXT_NO_TICKET
    return {
        "messages": [AIMessage(text)],
        "citations": [],
        "outcome": "no_answer",
        "ticket_id": ticket_id,
    }


def build_product_qa_graph():
    g = StateGraph(QAState, context_schema=QAContext)
    g.add_node(rewrite)
    g.add_node(split)
    g.add_node(retrieve)
    g.add_node(generate)
    g.add_node(no_answer)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "split")
    g.add_edge("split", "retrieve")
    g.add_conditional_edges("retrieve", gate)
    g.add_conditional_edges("generate", after_generate)
    g.add_edge("no_answer", END)
    return g.compile()
