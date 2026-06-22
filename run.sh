#!/bin/bash
# 启动知识库问答 Agent
# 使用 conda knowledge-qa 环境

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_PYTHON="/home/sanziyue/miniconda3/envs/knowledge-qa/bin/python3"

cd "$PROJECT_DIR"

echo "=== 知识库问答 Agent ==="
echo "环境: knowledge-qa (conda)"
echo ""

# 检查依赖
"$CONDA_PYTHON" -c "import langchain, chromadb, streamlit; print('依赖检查通过 ✅')" || {
    echo "依赖缺失，正在安装..."
    /home/sanziyue/miniconda3/envs/knowledge-qa/bin/pip install -r requirements.txt
}

# 启动
exec /home/sanziyue/miniconda3/envs/knowledge-qa/bin/streamlit run app.py "$@"
