# ===================== 【必须放在文件最顶部，所有import之前】 =====================
import os
# 强制全局离线，阻断所有huggingface系列库的网络请求，解决httpx客户端关闭报错
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
# ==============================================================================

"""Streamlit 前端 — 本地知识库问答 Agent。"""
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
    ("llm_base", OPENAI_API_BASE),
    ("llm_key", OPENAI_API_KEY),
    ("llm_model", LLM_MODEL),
    ("chunk_size", CHUNK_SIZE),
    ("chunk_overlap", CHUNK_OVERLAP),
    ("retriever_k", RETRIEVER_K),
]:
    if key not in st.session_state:
        st.session_state[key] = default




# ── 辅助函数 ────────────────────────────────────────────────
def _update_chain():
    """供侧边栏按钮调用：用当前配置重建 chain."""
    import src.config as cfg

    cfg.OPENAI_API_BASE = st.session_state.llm_base
    cfg.OPENAI_API_KEY = st.session_state.llm_key
    cfg.LLM_MODEL = st.session_state.llm_model
    cfg.CHUNK_SIZE = st.session_state.chunk_size
    cfg.CHUNK_OVERLAP = st.session_state.chunk_overlap
    cfg.RETRIEVER_K = st.session_state.retriever_k

    try:
        st.session_state.chain = build_rag_chain()
        st.session_state.chain_valid = True
    except Exception as e:
        st.session_state.chain_valid = False
        st.error(f"Chain 初始化失败: {e}")


# ── 侧边栏 ─────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ LLM 配置")
    st.text_input("API Base URL", key="llm_base")
    st.text_input("API Key", key="llm_key", type="password")
    st.text_input("模型名", key="llm_model")
    st.button("🔄 更新 Chain 配置", on_click=_update_chain, use_container_width=True)

    st.divider()
    st.header("📐 分块参数")
    st.number_input("Chunk Size", min_value=128, max_value=4096, step=64, key="chunk_size")
    st.number_input("Chunk Overlap", min_value=0, max_value=512, step=8, key="chunk_overlap")
    st.number_input("检索 Top-K", min_value=1, max_value=20, step=1, key="retriever_k")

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

# 输入框 — 必须放在所有 st.chat_message 之后，主区域内不能有其它非 chat 元素
if prompt := st.chat_input("请输入你的问题..."):
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 生成回答
    try:
        result = query(prompt)
        answer = result["answer"]
        sources = result["sources"]
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
    except Exception as e:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"❌ 出错了：{e}",
        })

    # rerun 让历史循环统一渲染，避免重复显示
    st.rerun()