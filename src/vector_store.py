"""向量化与向量库模块 — ChromaDB + sentence-transformers 本地 embedding。"""
# ===================== 新增：强制离线配置，必须放在所有import最前面 =====================
import os
# 彻底禁用huggingface所有网络请求，解决httpx客户端关闭报错
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
# 删除原有的下载超时配置（离线模式下完全不需要）

# ===================== 以下全部保留你原本的导入与业务代码，无删减 =====================
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from src.config import (
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    RETRIEVER_K,
)

# 全局单例
_embeddings = None
_vector_store: Chroma | None = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """延迟加载 embedding 模型（从本地缓存读取，不再联网）。"""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vector_store() -> Chroma:
    """获取或创建持久化 Chroma 实例。"""
    global _vector_store
    if _vector_store is None:
        _vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=_get_embeddings(),
            persist_directory=CHROMA_PERSIST_DIR,
        )
    return _vector_store


def add_documents(docs: list[Document]) -> None:
    """将文档块添加到向量库（增量）。"""
    if not docs:
        return
    store = get_vector_store()
    store.add_documents(docs)


def rebuild_from_documents(docs: list[Document]) -> None:
    """重建向量库：清空后重新添加。"""
    global _vector_store
    _vector_store = None
    # 删除旧集合后重建
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    if docs:
        store = get_vector_store()
        store.add_documents(docs)


def get_retriever(k: int = RETRIEVER_K):
    """返回配置好的 retriever，用于 RAG 链。"""
    return get_vector_store().as_retriever(search_kwargs={"k": k})


def get_collection_count() -> int:
    """返回当前向量库中文档块数量（不触发 embedding 加载）。"""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        return client.get_collection(COLLECTION_NAME).count()
    except Exception:
        return 0


def get_collection_sources() -> list[str]:
    """返回向量库中所有不重复的文档来源文件名（不触发 embedding 加载）。"""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        col = client.get_collection(COLLECTION_NAME)
        results = col.get()
        sources = set()
        for meta in results.get("metadatas", []):
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)
    except Exception:
        return []