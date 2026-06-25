"""Streamlit前端 """
import os
import tempfile
import streamlit as st

from src.config import (
    OPENAI_API_BASE,
    OPENAI_API_KEY,
    LLM_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVER_K,
    CHROMA_PERSIST_DIR,
)
from src.document_loader import load_single_file, split_documents
from src.vector_store import (
    add_documents,
    rebuild_from_documents,
    get_collection_count,
    get_collection_sources,
)
from src.rag_chain import build_rag_chain, query

# ── 页面配置 ───────────────────────────────────────────────
st.set_page_config(page_title="知识库问答 Agent", page_icon="📚", layout="wide")
st.title("📚 本地知识库问答 Agent")

# ── 初始化 session_state ───────────────────────────────────
for key, default in [
    ("chain", None),
    ("messages", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default



# ── 侧边栏 ─────────────────────────────────────────────────
with st.sidebar:
    st.divider()
    st.header("📄 文档管理")

    uploaded_files = st.file_uploader(
        "上传知识文档",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("➕ 添加至向量库", use_container_width=True):
        with st.spinner("正在处理文档..."):
            all_chunks = []
            for uf in uploaded_files:
                # 写入临时文件
                suffix = os.path.splitext(uf.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name

                try:
                    docs = load_single_file(tmp_path)
                    chunks = split_documents(docs)
                    all_chunks.extend(chunks)
                    st.toast(f"✅ {uf.name} → {len(chunks)} 个块")
                except Exception as e:
                    st.error(f"❌ {uf.name}: {e}")
                finally:
                    os.unlink(tmp_path)

            if all_chunks:
                add_documents(all_chunks)
                st.success(f"已添加 {len(all_chunks)} 个文档块到向量库")
                st.session_state.chain = None  # 让下次问答时重建
                st.rerun()

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑 重建向量库", use_container_width=True):
            with st.spinner("正在重建..."):
                rebuild_from_documents([])
                st.session_state.chain = None
                st.rerun()
    with col_b:
        count = get_collection_count()
        st.metric("向量块数", count)

    # 已加载的文档来源
    sources = get_collection_sources()
    if sources:
        st.caption("已索引文档：")
        for s in sources:
            st.caption(f"  📑 {s}")

# ── 主区域：聊天界面 ───────────────────────────────────────

# 显示历史消息（首次加载时显示欢迎语）
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("👋 你好！请先在侧边栏上传知识文档并构建向量库，然后输入问题开始问答。")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📖 参考来源"):
                for s in msg["sources"]:
                    st.caption(f"  • {s}")

# 输入框
if prompt := st.chat_input("请输入你的问题..."):
    # 1. 先把用户消息存入状态，立刻单独渲染用户气泡
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    # 单独绘制当前用户提问
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. 再执行耗时的RAG查询（此时页面已经显示用户问题）
    try:
        result = query(prompt)
        answer = result["answer"]
        sources = result["sources"]
        ai_msg = {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
        st.session_state.messages.append(ai_msg)
        # 渲染AI回复气泡+参考来源
        with st.chat_message("assistant"):
            st.markdown(answer)
            if sources:
                with st.expander("📖 参考来源"):
                    for s in sources:
                        st.caption(f"  • {s}")

    except Exception as e:
        err_msg = {
            "role": "assistant",
            "content": f"❌ 出错了：{e}",
        }
        st.session_state.messages.append(err_msg)
        with st.chat_message("assistant"):
            st.markdown(err_msg["content"])
