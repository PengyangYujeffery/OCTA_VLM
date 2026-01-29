#!/bin/bash
# OCTA-VLM QA对生成脚本

set -e

# 配置路径 (根据你的环境修改)
MANIFEST_PATH="/home/jovyan/work/octa500_manifest_v2.csv"
OUTPUT_DIR="/home/jovyan/work/octa_vlm/data"

# 创建输出目录
mkdir -p ${OUTPUT_DIR}

echo "======================================"
echo "OCTA-VLM QA对生成"
echo "======================================"
echo "Manifest: ${MANIFEST_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "======================================"

# 生成训练集QA对
echo "[1/3] Generating train QA pairs..."
python src/qa_generator.py \
    --manifest ${MANIFEST_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --split train

# 生成验证集QA对
echo "[2/3] Generating val QA pairs..."
python src/qa_generator.py \
    --manifest ${MANIFEST_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --split val

# 生成测试集QA对
echo "[3/3] Generating test QA pairs..."
python src/qa_generator.py \
    --manifest ${MANIFEST_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --split test

echo "======================================"
echo "QA generation completed!"
echo "Output files:"
ls -la ${OUTPUT_DIR}/*.json
echo "======================================"
