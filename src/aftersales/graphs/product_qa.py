"""产品问答子图：改写 query → 检索 → 阈值闸门 → 生成带引用的答案 / 拒答并建工单。

    START → rewrite → retrieve ─┬─(最高分 < 阈值)─────────────→ no_answer → END
                                └─→ generate ─┬─(answerable)──→ END
                                              └─(不可回答)────→ no_answer → END

依赖（检索器、模型、工单服务）通过 LangGraph 的 context_schema 在调用时注入，
图本身不持有任何外部连接，测试时直接换成假的。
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

NO_ANSWER_TEXT = "说明书里没有找到能确定回答这个问题的内容，我不想给你不准确的答案。已经帮你转人工客服，工单号 {ticket_id}，客服会在服务时间内联系你。"

REWRITE_PROMPT = """把用户最后一个问题改写成一个独立、完整的检索问题：补全指代的产品名和上下文，只输出改写后的问题。"""

ANSWER_PROMPT = """你是 Nimbo 耳机的售后客服。只根据下面编号的资料回答用户问题。
- 资料里能找到答案：answerable=true，用简洁的中文回答，cited 填所用资料的编号。
- 资料里找不到答案，或资料讲的是另一款产品：answerable=false，不要猜。
- 不要提及「资料」「编号」等字眼，直接回答。

{context}"""


class Answer(BaseModel):
    answerable: bool = Field(description="资料里是否有足够信息回答")
    answer: str = Field(description="给用户的回答；answerable=false 时留空")
    cited: list[int] = Field(default_factory=list, description="引用的资料编号，从 1 开始")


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
    no_answer_threshold: float = 0.3


def _last_question(state: QAState) -> str:
    return next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))


def rewrite(state: QAState, runtime: Runtime[QAContext]) -> dict:
    question = _last_question(state)
    if sum(isinstance(m, HumanMessage) for m in state["messages"]) == 1:
        return {"query": question}  # 单轮不需要改写，省一次模型调用
    msg = runtime.context.llm.invoke([SystemMessage(REWRITE_PROMPT), *state["messages"]])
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
    ans: Answer = runtime.context.llm.with_structured_output(Answer).invoke(
        [SystemMessage(ANSWER_PROMPT.format(context=context)), HumanMessage(_last_question(state))]
    )
    if not ans.answerable:
        return {"outcome": "no_answer"}
    cited = [docs[i - 1] for i in dict.fromkeys(ans.cited) if 1 <= i <= len(docs)]
    citations = [
        {"chunk_id": d.id, "title": d.metadata["title"], "section": d.metadata["section"], "page": d.metadata["page"]}
        for d in cited
    ]
    return {"messages": [AIMessage(ans.answer)], "citations": citations, "outcome": "answered"}


def after_generate(state: QAState) -> Literal["no_answer", "__end__"]:
    return "no_answer" if state.get("outcome") == "no_answer" else END


def no_answer(state: QAState, runtime: Runtime[QAContext]) -> dict:
    ctx = runtime.context
    ticket_id = ctx.tickets.create(ctx.thread_id, "no_answer", _last_question(state))
    return {
        "messages": [AIMessage(NO_ANSWER_TEXT.format(ticket_id=ticket_id))],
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
