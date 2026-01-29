#!/bin/bash
# OCTA-VLM 评估脚本

set -e

# 配置
MODEL_PATH=$1  # 第一个参数: 模型路径
TEST_JSON=$2   # 第二个参数: 测试集JSON路径
OUTPUT_DIR=$3  # 第三个参数: 输出目录

if [ -z "$MODEL_PATH" ] || [ -z "$TEST_JSON" ]; then
    echo "Usage: $0 <model_path> <test_json> [output_dir]"
    echo "Example: $0 outputs/exp_xxx/checkpoint_best data/octa_qa_test.json"
    exit 1
fi

if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="${MODEL_PATH}/evaluation_$(date +%Y%m%d_%H%M%S)"
fi

echo "======================================"
echo "OCTA-VLM Evaluation"
echo "======================================"
echo "Model: ${MODEL_PATH}"
echo "Test JSON: ${TEST_JSON}"
echo "Output: ${OUTPUT_DIR}"
echo "======================================"

mkdir -p ${OUTPUT_DIR}

python src/evaluate.py \
    --model_path ${MODEL_PATH} \
    --test_json ${TEST_JSON} \
    --output_dir ${OUTPUT_DIR}

echo "======================================"
echo "Evaluation completed!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "======================================"
