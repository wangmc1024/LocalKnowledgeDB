"""文档加载与分块模块 — 支持 PDF / TXT / Markdown，中文语义切分。"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, CHINESE_SEPARATORS


def load_single_file(file_path: str) -> list[Document]:
    """加载单个文件，根据扩展名分派加载器，返回 Document 列表（未分块）。"""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()
    elif ext in (".txt", ".md", ".markdown"):
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
    else:
        raise ValueError(f"不支持的文件格式: {ext}（当前仅支持 PDF / TXT / MD）")

    # 注入来源文件名到 metadata
    fname = os.path.basename(file_path)
    for d in docs:
        d.metadata["source"] = fname

    return docs


def load_directory(dir_path: str) -> list[Document]:
    """遍历目录下所有支持的文件，返回合并后的 Document 列表（未分块）。"""
    all_docs: list[Document] = []
    supported = {".pdf", ".txt", ".md", ".markdown"}

    for root, _dirs, files in os.walk(dir_path):
        for fname in files:
            if Path(fname).suffix.lower() not in supported:
                continue
            fpath = os.path.join(root, fname)
            try:
                all_docs.extend(load_single_file(fpath))
            except Exception as e:
                print(f"[WARN] 跳过 {fpath}: {e}")

    return all_docs


def split_documents(docs: list[Document]) -> list[Document]:
    """使用中文语义分隔符切分 Document 列表。"""
    splitter = RecursiveCharacterTextSplitter(
        separators=CHINESE_SEPARATORS,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        keep_separator=True,
    )
    return splitter.split_documents(docs)
