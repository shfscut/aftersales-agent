"""产品问答子图：改写 query → 检索 → 阈值闸门 → 生成带引用的答案 / 拒答并建工单。

    START → rewrite → retrieve ─┬─(最高分 < 阈值)─────────────→ no_answer → END
                                └─→ generate ─┬─(answerable)──→ END
                                              └─(不可回答)────→ no_answer → END

依赖（检索器、模型、工单服务）通过 LangGraph 的 context_schema 在调用时注入，
图本身不持有任何外部连接，测试时直接换成假的。no_answer 节点是异步的（工单走 MCP），整图用 ainvoke 调用。
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from aftersales.biz.tickets import TicketService

MAX_PARSE_ATTEMPTS = 2

NO_ANSWER_TEXT = "说明书里没有找到能确定回答这个问题的内容，我不想给你不准确的答案。已经帮你转人工客服，工单号 {ticket_id}，客服会在服务时间内联系你。"
NO_ANSWER_TEXT_NO_TICKET = "说明书里没有找到能确定回答这个问题的内容，我不想给你不准确的答案。转人工系统暂时不可用，请稍后再试或拨打客服热线。"

REWRITE_PROMPT = """把用户最后一个问题改写成一个独立、完整的检索问题：补全指代的产品名和上下文，只输出改写后的问题。{memory}"""
REWRITE_MEMORY = """
已知用户的情况：{memory}。只在问题没说清产品或手机系统、而答案取决于它时，用来补全
（连接、配对、传歌这类操作取决于手机系统）；问题已经说明的以问题为准。
拥有多款产品时不要替用户选。"""

REWRITE_EARLIER = """
更早的对话摘要，只用来看懂指代：{earlier}"""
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


class Answer(BaseModel):
    """字段顺序就是生成顺序：先摘原文、再回答、最后判断能否回答，避免模型没看资料就先下结论。"""

    quote: str = Field(default="", description="资料中能回答问题的原文；找不到留空")
    answer: str = Field(default="", description="给用户的回答")
    answerable: bool = Field(description="quote 是否足以支撑回答")
    cited: list[int] = Field(default_factory=list, description="quote 所在资料的编号，从 1 开始")


class QAState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    docs: list[Document]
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


def retrieve(state: QAState, runtime: Runtime[QAContext]) -> dict:
    return {"docs": runtime.context.retriever.invoke(state["query"])}


def gate(state: QAState, runtime: Runtime[QAContext]) -> Literal["generate", "no_answer"]:
    """确定性闸门：rerank 最高分低于阈值直接拒答，不交给模型判断。没有 rerank 分数时不拦。"""
    scores = [d.metadata["rerank_score"] for d in state["docs"] if "rerank_score" in d.metadata]
    if not state["docs"] or (scores and max(scores) < runtime.context.no_answer_threshold):
        return "no_answer"
    return "generate"


def generate(state: QAState, runtime: Runtime[QAContext]) -> dict:
    docs = state["docs"]
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, start=1))
    structured = runtime.context.llm.with_structured_output(Answer, method="function_calling")
    memory = runtime.context.memory
    system = ANSWER_PROMPT.format(context=context, memory=ANSWER_MEMORY.format(memory=memory) if memory else "")
    question = _last_question(state)
    if memory:  # 改写时已经按记忆补全了产品和手机系统，一起给模型，它才会选对那一份步骤
        question = f"{question}\n（补全后的问题：{state['query']}）"
    prompt = [SystemMessage(system), HumanMessage(question)]
    ans: Answer | None = None
    for _ in range(MAX_PARSE_ATTEMPTS):  # 模型偶尔不调用结构化输出的工具，解析结果为 None
        ans = structured.invoke(prompt)
        if ans is not None and ans.answerable and not ans.answer.strip():
            ans = None  # 说能回答却没写回答，和没拿到结果一样处理
        if ans is not None:
            break
    if ans is None or not ans.answerable:  # 仍然拿不到就按拒答处理，不把半成品给用户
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
    g.add_node(retrieve)
    g.add_node(generate)
    g.add_node(no_answer)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("retrieve", gate)
    g.add_conditional_edges("generate", after_generate)
    g.add_edge("no_answer", END)
    return g.compile()
