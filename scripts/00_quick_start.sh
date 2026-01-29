#!/bin/bash
# OCTA-VLM 快速启动脚本
# 一键执行: QA生成 → 验证 → 准备训练

set -e

echo "=============================================="
echo "OCTA-VLM Quick Start"
echo "=============================================="

# ========== 路径配置 ==========
# 根目录
ROOT_DIR="/home/jovyan/work"

# 数据集路径
MANIFEST_PATH="${ROOT_DIR}/Datasets/OCTA500_data/manifests/octa500_manifest_v2.csv"

# 输出目录
OUTPUT_DIR="${ROOT_DIR}/outputs/octa_vlm"
QA_OUTPUT_DIR="${OUTPUT_DIR}/qa_data"

# 项目代码目录 (假设你把代码放在这里)
CODE_DIR="${ROOT_DIR}/octa_vlm"

# ========== 检查环境 ==========
echo ""
echo "[Step 0] Checking environment..."

# 检查Python
python --version

# 检查manifest文件
if [ ! -f "$MANIFEST_PATH" ]; then
    echo "ERROR: Manifest not found at $MANIFEST_PATH"
    echo "Please update MANIFEST_PATH in this script"
    exit 1
fi
echo "✓ Manifest found: $MANIFEST_PATH"

# 检查代码目录
if [ ! -d "$CODE_DIR/src" ]; then
    echo "ERROR: Code directory not found at $CODE_DIR"
    echo "Please copy the octa_vlm project to $CODE_DIR"
    exit 1
fi
echo "✓ Code directory found: $CODE_DIR"

# 创建输出目录
mkdir -p "$QA_OUTPUT_DIR"
echo "✓ Output directory: $QA_OUTPUT_DIR"

# ========== 安装依赖 ==========
echo ""
echo "[Step 1] Installing dependencies..."

# 基础依赖 (不需要OpenCV的libGL)
pip install --quiet numpy pandas pillow tqdm scipy

# 检查是否需要安装其他依赖
if ! python -c "import transformers" 2>/dev/null; then
    echo "Installing transformers (latest from git for Qwen2.5-VL support)..."
    pip install --quiet git+https://github.com/huggingface/transformers accelerate
fi

if ! python -c "import peft" 2>/dev/null; then
    echo "Installing peft..."
    pip install --quiet peft
fi

echo "✓ Dependencies installed"

# ========== 生成QA对 ==========
echo ""
echo "[Step 2] Generating QA pairs..."
echo "  Manifest: $MANIFEST_PATH"
echo "  Output: $QA_OUTPUT_DIR"

cd "$CODE_DIR"

# 使用增强版QA生成器
python src/qa_generator_v2.py \
    --manifest "$MANIFEST_PATH" \
    --output_dir "$QA_OUTPUT_DIR"

# ========== 验证输出 ==========
echo ""
echo "[Step 3] Validating generated data..."

# 检查生成的文件
for split in train val test; do
    file="${QA_OUTPUT_DIR}/octa_qa_${split}.json"
    if [ -f "$file" ]; then
        count=$(python -c "import json; print(len(json.load(open('$file'))))")
        echo "  ✓ ${split}: ${count} QA pairs"
    else
        echo "  ✗ ${split}: NOT FOUND"
    fi
done

# ========== 显示样例 ==========
echo ""
echo "[Step 4] Sample QA pair:"
python -c "
import json
with open('${QA_OUTPUT_DIR}/octa_qa_train.json') as f:
    data = json.load(f)
    sample = data[0]
    print(f'  Question: {sample[\"question\"]}')
    print(f'  Answer: {sample[\"answer\"][:200]}...')
    print(f'  Type: {sample[\"question_type\"]}')
    print(f'  Difficulty: {sample[\"difficulty\"]}')
"

# ========== 完成 ==========
echo ""
echo "=============================================="
echo "QA Generation Complete!"
echo "=============================================="
echo ""
echo "Generated files:"
ls -la "$QA_OUTPUT_DIR"/*.json
echo ""
echo "Next steps:"
echo "  1. Review generated QA pairs"
echo "  2. Run training: bash scripts/02_train_v2.sh"
echo ""
echo "=============================================="
