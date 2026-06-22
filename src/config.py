import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI 兼容 API 配置（优先从环境变量读取）
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-your-api-key")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Embedding 模型（优先使用本地路径，避免网络下载）
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "/home/sanziyue/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots/7999e1d3359715c523056ef9478215996d62a620",
)

# 文档分块参数
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# 中文语义分隔符（按优先级）
CHINESE_SEPARATORS = [
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    "，",
    "、",
    " ",
    "",
]

# 向量库
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "knowledge_base"

# 检索参数
RETRIEVER_K = 4
