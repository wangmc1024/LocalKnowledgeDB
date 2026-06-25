# 📚 本地知识库问答 Agent 

## 一、项目概述

本项目是一个基于 **RAG（Retrieval-Augmented Generation，检索增强生成）** 架构的本地知识库问答系统。用户上传 PDF、TXT 或 Markdown 文档后，系统将文档向量化存入本地向量数据库；提问时，系统先检索与问题最相关的文档片段，再将其作为上下文交给大语言模型（LLM）生成准确、有来源依据的回答。

- **前端**：Streamlit（Web 聊天界面）
- **LLM**：OpenAI 兼容 API（默认使用 DeepSeek）
- **Embedding**：本地 `BAAI/bge-small-zh-v1.5`（sentence-transformers，完全离线）
- **向量库**：ChromaDB（本地持久化）
- **编排框架**：LangChain（文档加载、文本分块、RAG Chain 构建）

---

## 二、设计思路

### 2.1 为什么选择 RAG 架构

传统的 LLM 对话存在两个核心问题：

1. **知识截止**：模型训练数据有截止日期，无法回答最新信息。
2. **幻觉**：模型在缺乏知识时可能编造答案。

RAG 通过「检索 → 增强 → 生成」三步解决以上问题：先将用户私有文档向量化存入知识库；提问时检索最相关的文档片段，将其作为 prompt 的上下文注入 LLM，强制模型仅基于提供的资料作答，从而**有效抑制幻觉、实现知识实时更新**。

### 2.2 完全离线的 Embedding 方案

本项目采用 **本地 Embedding 模型**（`BAAI/bge-small-zh-v1.5`），而非调用 OpenAI Embedding API，原因如下：

- **隐私安全**：文档内容不离开本地，适合企业内部知识库场景。
- **零网络依赖**：模型从本地 HuggingFace 缓存加载，通过设置 `HF_HUB_OFFLINE=1` 等环境变量彻底阻断网络请求。
- **成本控制**：无需为 embedding 调用付费。
- **中文优化**：`bge-small-zh-v1.5` 是 BAAI 专为中文场景优化的轻量模型，在中文语义检索任务上表现优异。

### 2.3 中文语义分块设计

文本分块是 RAG 的关键环节。本项目专门设计了中文语义分隔符优先级列表：

```python
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]
```

使用 LangChain 的 `RecursiveCharacterTextSplitter`，按上述优先级递归切分：

- 优先在**段落边界**（`\n\n`）切分，保持段落语义完整。
- 其次按**中文标点**（句号、感叹号、问号等）切分。
- 默认 chunk_size=500、chunk_overlap=50，在语义完整性与检索粒度之间取得平衡。

### 2.4 单例模式与懒加载

Embedding 模型和 ChromaDB 实例均采用**全局单例 + 懒加载**模式：

- **Embedding 模型**：加载 sentence-transformers 模型耗时较长（约数秒），单例避免每次查询重复加载。
- **ChromaDB 向量库**：单例确保所有操作使用同一持久化实例，避免数据不一致。

### 2.5 严格的 Prompt 约束

RAG 的 System Prompt 设计了四条硬规则：

1. 仅根据参考文档回答，不得使用外部知识。
2. 答案末尾标注来源文件名。
3. 文档无相关信息时明确拒绝回答，绝不编造。
4. 统一使用中文输出。

LLM 的 temperature 设为 0.1，进一步降低随机性，确保答案稳定、可复现。

### 2.6 模块化架构

将系统拆分为 5 个独立模块（详见第三章），每个模块职责单一：

- 配置修改只需改 `config.py`，无需改动业务代码。
- 更换 Embedding 模型或向量库只需修改 `vector_store.py`。
- 更换 LLM 或 Prompt 只需修改 `rag_chain.py`。

---

## 三、功能模块

### 3.1 模块总览

| 模块 | 文件 | 核心职责 |
|------|------|----------|
| 前端交互模块 | `app.py` | Streamlit Web UI，聊天界面 + 侧边栏配置 + 文档上传 |
| 配置管理模块 | `src/config.py` | 环境变量加载、全局参数定义 |
| 文档加载与分块模块 | `src/document_loader.py` | PDF/TXT/MD 文档解析、中文语义分块 |
| 向量化与向量库模块 | `src/vector_store.py` | Embedding 加载、ChromaDB 持久化、检索接口 |
| RAG 问答链模块 | `src/rag_chain.py` | RAG Chain 构建、LLM 调用、问答执行 |

### 3.2 前端交互模块（`app.py`）

**功能清单：**

- **页面配置**：宽屏布局、标题「📚 本地知识库问答 Agent」。
- **Session State 管理**：持久化 LLM 配置、分块参数、聊天历史。
- **侧边栏 — LLM 配置**：API Base URL / API Key / 模型名，支持动态修改并重建 Chain。
- **侧边栏 — 分块参数**：Chunk Size / Chunk Overlap / 检索 Top-K 可调。
- **侧边栏 — 文档管理**：文件上传器（支持 PDF/TXT/MD，可多选），一键添加到向量库，显示向量库指标（块数、已索引文档列表），支持重建向量库。
- **主区域 — 聊天界面**：使用 `st.chat_message` 渲染历史对话，`st.chat_input` 接收问题，展示答案及参考来源（可展开）。

### 3.3 配置管理模块（`src/config.py`）

**功能清单：**

- 通过 `python-dotenv` 加载 `.env` 文件中的环境变量。
- 定义 LLM API 配置（Base URL / Key / Model），支持环境变量覆盖。
- 定义 Embedding 模型本地路径，默认指向 BGE-small-zh-v1.5 的 HuggingFace 缓存快照。
- 定义分块参数（chunk_size=500, chunk_overlap=50）。
- 定义中文语义分隔符列表。
- 定义向量库持久化目录和集合名称。
- 定义检索默认 Top-K 值（4）。

### 3.4 文档加载与分块模块（`src/document_loader.py`）

**功能清单：**

- **`load_single_file(file_path)`**：根据扩展名分派加载器——
  - `.pdf` → `PyPDFLoader`
  - `.txt` / `.md` / `.markdown` → `TextLoader`（UTF-8 编码）
  - 注入来源文件名到每个 Document 的 metadata。
- **`load_directory(dir_path)`**：递归遍历目录，加载所有支持的文件，跳过异常文件并打印警告。
- **`split_documents(docs)`**：使用 `RecursiveCharacterTextSplitter` + 中文分隔符进行语义切分，保留分隔符。

### 3.5 向量化与向量库模块（`src/vector_store.py`）

**功能清单：**

- **强制离线**：模块顶部设置 `HF_HUB_OFFLINE=1` 等环境变量，阻断 HuggingFace 网络请求。
- **`_get_embeddings()`**：懒加载 `HuggingFaceEmbeddings`（CPU 模式，归一化输出），从本地缓存读取。
- **`get_vector_store()`**：获取/创建 ChromaDB 持久化实例（全局单例）。
- **`add_documents(docs)`**：增量添加文档块到向量库。
- **`rebuild_from_documents(docs)`**：清空集合后重建向量库。
- **`get_retriever(k)`**：返回 Chroma retriever，用于 RAG 链的检索阶段。
- **`get_collection_count()`**：查询向量库中文档块数量（直接操作 ChromaDB，不触发 embedding 加载）。
- **`get_collection_sources()`**：查询已索引的文档来源列表（去重、排序）。

### 3.6 RAG 问答链模块（`src/rag_chain.py`）

**功能清单：**

- **`RAG_PROMPT`**：严格的 ChatPromptTemplate——
  - System 消息定义助手角色和四条回答规则。
  - User 消息模板注入 `{context}` 和 `{question}`。
- **`_format_docs(docs)`**：将检索到的文档列表格式化为上下文字符串，标注每个片段的编号和来源文件名。
- **`build_rag_chain()`**：构建 LCEL（LangChain Expression Language）链——
  ```
  RunnableParallel(context=retriever|format_docs, question=RunnablePassthrough())
  → RAG_PROMPT
  → ChatOpenAI(temperature=0.1)
  → StrOutputParser()
  ```
- **`query(question)`**：执行一次完整的 RAG 查询，返回 `{question, answer, sources}` 字典。

---

## 四、模块组织关系

### 4.1 依赖关系图

```
app.py (前端入口)
 ├── src/config.py          # 导入配置常量
 ├── src/document_loader.py # 导入 load_single_file, split_documents
 ├── src/vector_store.py    # 导入 add_documents, rebuild_from_documents, get_collection_*
 └── src/rag_chain.py       # 导入 build_rag_chain, query

src/rag_chain.py
 ├── src/config.py          # LLM 配置
 └── src/vector_store.py    # get_retriever()

src/vector_store.py
 └── src/config.py          # Embedding/Chroma 配置

src/document_loader.py
 └── src/config.py          # 分块参数
```

### 4.2 数据流（完整问答流程）

```
┌─────────────────────────────────────────────────────────┐
│  1. 文档上传阶段                                         │
│                                                         │
│  用户上传 PDF/TXT/MD                                     │
│       │                                                 │
│       ▼                                                 │
│  document_loader.load_single_file()   ← 解析文档         │
│       │                                                 │
│       ▼                                                 │
│  document_loader.split_documents()    ← 中文语义分块     │
│       │                                                 │
│       ▼                                                 │
│  vector_store.add_documents()         ← 向量化 + 持久化  │
│       │                                                 │
│       ▼                                                 │
│  ChromaDB (chroma_db/)                ← 本地向量存储     │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  2. 问答阶段                                             │
│                                                         │
│  用户输入问题                                            │
│       │                                                 │
│       ▼                                                 │
│  rag_chain.query(question)                              │
│       │                                                 │
│       ├──▶ vector_store.get_retriever(k).invoke(q)      │
│       │       │                                         │
│       │       ▼                                         │
│       │    ChromaDB 相似度检索 → top-K 文档片段          │
│       │                                                 │
│       ├──▶ _format_docs(docs)  → 拼接上下文字符串       │
│       │                                                 │
│       ├──▶ RAG_PROMPT.format(context, question)         │
│       │                                                 │
│       ├──▶ ChatOpenAI (DeepSeek API) → 生成答案          │
│       │                                                 │
│       └──▶ 返回 {answer, sources}                       │
│       │                                                 │
│       ▼                                                 │
│  Streamlit 渲染答案 + 参考来源                           │
└─────────────────────────────────────────────────────────┘
```

### 4.3 控制流（Streamlit 事件驱动）

```
app.py 启动
  │
  ├── 初始化 session_state（LLM配置/分块参数/聊天历史）
  │
  ├── 渲染侧边栏
  │     ├── 用户修改 LLM 配置 → _update_chain() → build_rag_chain()
  │     ├── 用户上传文档 → load_single_file → split_documents → add_documents
  │     └── 用户重建向量库 → rebuild_from_documents
  │
  └── 渲染主区域
        ├── 显示历史消息（chat_message）
        └── 监听 chat_input
              └── 用户发送问题 → query() → 追加消息 → st.rerun()
```

---

## 五、测试过程

### 5.1 测试策略说明

本项目为个人/小团队工具型项目，当前**未包含自动化单元测试或集成测试**（经 `glob **/*test*` 搜索确认）。测试采用**手动功能验证**的方式进行，覆盖以下场景。

### 5.2 环境准备测试

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 执行 `bash run.sh` | conda 环境 `knowledge-qa` 激活，依赖检查通过 |
| 2 | 浏览器访问 `http://localhost:8501` | 显示「📚 本地知识库问答 Agent」标题及侧边栏 |
| 3 | 检查终端日志 | 无 HuggingFace 网络请求报错（离线模式生效） |

### 5.3 文档上传与向量化测试

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 上传一份中文 PDF 文件 | 显示 toast 提示「✅ xxx.pdf → N 个块」 |
| 2 | 上传一份 TXT 文件 | 同上，成功分块 |
| 3 | 上传一份 Markdown 文件 | 同上 |
| 4 | 同时上传多个文件 | 所有文件均成功处理，显示总块数 |
| 5 | 上传不支持格式（如 .docx） | Streamlit 前端限制不可选，或后端报错提示 |
| 6 | 查看侧边栏「向量块数」指标 | 数字与上传块数一致 |
| 7 | 查看「已索引文档」列表 | 显示所有上传文件名（去重） |
| 8 | 点击「重建向量库」 | 向量块数归零，已索引文档清空 |

### 5.4 RAG 问答测试

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 在聊天框输入文档中存在的问题 | 答案准确，末尾标注「📖 来源：xxx.pdf」 |
| 2 | 输入文档中不存在的无关问题 | 回答「根据已有文档，无法回答该问题。」 |
| 3 | 输入空问题 | 不会触发查询 |
| 4 | 展开「📖 参考来源」折叠面板 | 显示检索到的文档来源列表 |
| 5 | 连续多轮提问 | 每条消息正确渲染，历史消息不丢失 |

### 5.5 配置调整测试

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 修改 Chunk Size 为 256 | 后续上传的文档按 256 字符分块 |
| 2 | 修改 Top-K 为 6 | 检索返回 6 个文档片段 |
| 3 | 修改模型名为其他兼容模型 | Chain 重新构建成功（或不成功时显示错误） |
| 4 | 修改 API Base URL | 同上 |

### 5.6 异常处理测试

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 未上传文档直接提问 | 返回无结果或报错提示 |
| 2 | 上传损坏的 PDF 文件 | 显示错误 toast，不崩溃 |
| 3 | API Key 错误时提问 | 显示错误信息，不崩溃 |
| 4 | API 服务不可用时提问 | 显示连接错误，不崩溃 |

---

## 六、技术栈一览

| 层面 | 技术 | 版本要求 | 用途 |
|------|------|----------|------|
| 前端 | Streamlit | ≥ 1.35.0 | Web UI，聊天界面 + 侧边栏 |
| LLM 框架 | LangChain | ≥ 0.3.0 | RAG Chain 编排 |
| LLM 适配 | langchain-openai | ≥ 0.2.0 | 对接 OpenAI 兼容 API |
| 文档加载 | langchain-community + pypdf | ≥ 0.3.0 / ≥ 4.0.0 | PDF/TXT/MD 解析 |
| 文本分块 | langchain-text-splitters | ≥ 0.3.0 | 中文语义分块 |
| Embedding | sentence-transformers + HuggingFaceEmbeddings | ≥ 3.0.0 | 本地中文文本向量化 |
| 向量库 | ChromaDB + langchain-chroma | ≥ 0.5.0 / ≥ 0.2.0 | 向量持久化存储与检索 |
| 配置管理 | python-dotenv | ≥ 1.0.0 | 环境变量加载 |
| 环境管理 | conda (knowledge-qa) | — | Python 环境隔离 |
| LLM 服务 | DeepSeek API (deepseek-v4-flash) | — | 答案生成 |

---

## 七、目录结构

```
knowledgeDB/
├── .env                    # 实际环境变量（含密钥，已 gitignore）
├── .env.example            # 环境变量模板
├── .gitignore              # Git 忽略规则
├── app.py                  # ★ Streamlit 主入口
├── requirements.txt        # Python 依赖清单
├── run.sh                  # 启动脚本
├── src/                    # ★ 核心源码模块
│   ├── __init__.py         # Python 包标记
│   ├── config.py           # 全局配置
│   ├── document_loader.py  # 文档加载与分块
│   ├── rag_chain.py        # RAG 问答链构建与查询
│   └── vector_store.py     # 向量库管理
├── chroma_db/              # ChromaDB 持久化数据（已 gitignore）
└── data/                   # 预留文档目录
```

---

## 八、总结

本项目实现了一个**轻量、安全、可扩展**的本地知识库问答系统，核心亮点包括：

1. **完全离线 Embedding**：文档内容不出本地，保障隐私安全。
2. **中文语义优化**：专用中文分隔符进行文本分块，确保检索片段的语义完整性。
3. **严格 Prompt 约束**：强制 LLM 仅基于参考文档作答，有效抑制幻觉。
4. **模块化设计**：各模块职责单一、低耦合，便于维护和扩展（如更换向量库、替换 LLM 等）。
5. **开箱即用**：通过 Streamlit 提供友好的 Web 界面，无需命令行操作。

后续可考虑增加自动化测试覆盖（单元测试 + 集成测试）、支持更多文档格式（如 DOCX、HTML）、引入对话历史记忆等特性。
