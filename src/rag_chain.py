"""RAG 问答链模块 — 检索 + 生成，对接 OpenAI 兼容 API。"""
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

from src.config import OPENAI_API_BASE, OPENAI_API_KEY, LLM_MODEL
from src.vector_store import get_retriever

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "你是一个严谨的知识库问答助手。请**仅根据以下提供的参考文档片段**回答问题。\n\n"
            "规则：\n"
            "1. 如果参考文档中有答案，请准确提取并组织语言输出。\n"
            "2. 在答案末尾用「📖 来源：<文件名>」标注所引用的文档。\n"
            "3. 用户正常和你聊天,没有询问你专业知识时,正常回答即可"
            "4. 如果参考文档中没有相关信息，请明确回答「根据已有文档，无法回答该问题。」，不要编造。\n"
            "5. 回答时使用中文。"
        ),
    ),
    (
        "user",
        (
            "参考文档：\n"
            "{context}\n\n"
            "问题：{question}"
        ),
    ),
])


def _format_docs(docs) -> str:
    """将检索到的文档拼接为一个上下文字符串。"""
    parts = []
    for i, doc in enumerate(docs):
        src = doc.metadata.get("source", "unknown")
        parts.append(f"[片段 {i + 1}]（来源：{src}）\n{doc.page_content}")
    return "\n\n".join(parts)


def build_rag_chain():
    """
    构建 RAG chain：

    retriever → format_docs → prompt → LLM → StrOutputParser
                     ↑
                   question
    """
    retriever = get_retriever()
    llm = ChatOpenAI(
        openai_api_base=OPENAI_API_BASE,
        openai_api_key=OPENAI_API_KEY,
        model=LLM_MODEL,
        temperature=0.1,
    )

    rag_chain = (
        RunnableParallel(
            context=retriever | _format_docs,
            question=RunnablePassthrough(),
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return rag_chain


def query(question: str) -> dict:
    """执行一次 RAG 查询，返回答案和来源信息。"""
    chain = build_rag_chain()
    answer = chain.invoke(question)

    # 同时获取来源用于前端展示
    docs = get_retriever().invoke(question)
    sources = list(dict.fromkeys(
        d.metadata.get("source", "unknown") for d in docs
    ))

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }
