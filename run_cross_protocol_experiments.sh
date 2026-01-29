#!/bin/bash
# ============================================================================
# OCTA-VLM Cross-Protocol 完整实验脚本
# ============================================================================
# 
# 使用步骤:
# 1. 先生成cross-protocol QA数据:
#    python generate_cross_protocol_qa.py
#
# 2. 运行本脚本:
#    bash run_cross_protocol_experiments.sh
#
# ============================================================================

set -e

# ============================================================================
# 配置 
# ============================================================================
WORK_DIR="/home/jovyan/work"
TRAIN_SCRIPT="${WORK_DIR}/octa_vlm/octa_vlm_v2/src/train_v4.py"
CROSS_QA_DIR="${WORK_DIR}/outputs/octa_vlm/cross_protocol_qa"
OUTPUT_BASE="${WORK_DIR}/outputs/octa_vlm/cross_protocol_experiments"
ORIGINAL_CHECKPOINT="${WORK_DIR}/outputs/octa_vlm/exp_v5_weighted/checkpoint_best"

# 通用训练参数
EPOCHS=3
BATCH_SIZE=2
LR="5e-5"
GRAD_ACCUM=4
WEIGHT_IMPOSSIBLE=2.5

# ============================================================================
# 检查依赖
# ============================================================================
echo "============================================================================"
echo "OCTA-VLM Cross-Protocol Experiments"
echo "============================================================================"
echo "开始时间: $(date)"

# 检查训练脚本
if [ ! -f "${TRAIN_SCRIPT}" ]; then
    echo "❌ Error: Training script not found: ${TRAIN_SCRIPT}"
    exit 1
fi

# 检查QA数据目录
if [ ! -d "${CROSS_QA_DIR}" ]; then
    echo "❌ Error: Cross-protocol QA data not found at ${CROSS_QA_DIR}"
    echo "请先运行: python generate_cross_protocol_qa.py"
    exit 1
fi

# 创建输出目录
mkdir -p ${OUTPUT_BASE}

echo "✓ 配置检查通过"
echo ""

# ============================================================================
# 实验函数
# ============================================================================
run_experiment() {
    local EXP_ID=$1
    local EXP_NAME=$2
    local TRAIN_JSON=$3
    local VAL_JSON=$4
    local DESCRIPTION=$5
    
    local OUTPUT_DIR="${OUTPUT_BASE}/${EXP_ID}"
    
    echo ""
    echo "============================================================================"
    echo "实验: ${EXP_NAME}"
    echo "描述: ${DESCRIPTION}"
    echo "============================================================================"
    echo "训练数据: ${TRAIN_JSON}"
    echo "验证数据: ${VAL_JSON}"
    echo "输出目录: ${OUTPUT_DIR}"
    echo ""
    
    # 检查是否已完成
    if [ -f "${OUTPUT_DIR}/checkpoint_best/training_info.json" ]; then
        echo "⚠️ 已存在checkpoint，跳过此实验"
        echo "   如需重新训练，请删除: ${OUTPUT_DIR}"
        return 0
    fi
    
    # 检查数据文件
    if [ ! -f "${TRAIN_JSON}" ]; then
        echo "❌ 训练数据不存在: ${TRAIN_JSON}"
        return 1
    fi
    
    if [ ! -f "${VAL_JSON}" ]; then
        echo "❌ 验证数据不存在: ${VAL_JSON}"
        return 1
    fi
    
    # 创建输出目录
    mkdir -p ${OUTPUT_DIR}
    
    # 开始训练
    echo ">>> 开始训练..."
    python ${TRAIN_SCRIPT} \
        --train_json ${TRAIN_JSON} \
        --val_json ${VAL_JSON} \
        --output_dir ${OUTPUT_DIR} \
        --resume_from ${ORIGINAL_CHECKPOINT} \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR} \
        --gradient_accumulation ${GRAD_ACCUM} \
        --weight_impossible ${WEIGHT_IMPOSSIBLE} \
        2>&1 | tee ${OUTPUT_DIR}/training.log
    
    echo ""
    echo "✓ ${EXP_NAME} 完成!"
    echo "  Checkpoint: ${OUTPUT_DIR}/checkpoint_best"
    echo ""
}

# ============================================================================
# 运行实验
# ============================================================================

echo ""
echo ">>> 将运行以下实验:"
echo "    Exp-A: 6mm→6mm (基准)"
echo "    Exp-B: 6mm训练模型 (用于3mm测试)"
echo "    Exp-C: 3mm→3mm (基准)"
echo "    Exp-D: 3mm训练模型 (用于6mm测试)"
echo ""
read -p "按回车开始，Ctrl+C取消..."

# Exp-A: 6mm→6mm
run_experiment \
    "exp_A_6mm_to_6mm" \
    "Exp-A: 6mm→6mm" \
    "${CROSS_QA_DIR}/6mm/train.json" \
    "${CROSS_QA_DIR}/6mm/val.json" \
    "在6mm数据上训练，在6mm数据上测试 (基准)"

# Exp-C: 3mm→3mm  
run_experiment \
    "exp_C_3mm_to_3mm" \
    "Exp-C: 3mm→3mm" \
    "${CROSS_QA_DIR}/3mm/train.json" \
    "${CROSS_QA_DIR}/3mm/val.json" \
    "在3mm数据上训练，在3mm数据上测试 (基准)"

# ============================================================================
# 实验完成后的评估说明
# ============================================================================

echo ""
echo "============================================================================"
echo "训练完成!"
echo "============================================================================"
echo ""
echo "接下来需要运行评估:"
echo ""
echo "# Exp-A测试 (6mm→6mm)"
echo "python gpt4o_baseline_comparison_v3.py \\"
echo "    --conditions octa_vlm \\"
echo "    --checkpoint ${OUTPUT_BASE}/exp_A_6mm_to_6mm/checkpoint_best \\"
echo "    --test_data ${CROSS_QA_DIR}/6mm/test.json"
echo ""
echo "# Exp-B测试 (6mm→3mm 跨协议)"
echo "python gpt4o_baseline_comparison_v3.py \\"
echo "    --conditions octa_vlm \\"
echo "    --checkpoint ${OUTPUT_BASE}/exp_A_6mm_to_6mm/checkpoint_best \\"
echo "    --test_data ${CROSS_QA_DIR}/6mm/test_cross_3mm.json"
echo ""
echo "# Exp-C测试 (3mm→3mm)"
echo "python gpt4o_baseline_comparison_v3.py \\"
echo "    --conditions octa_vlm \\"
echo "    --checkpoint ${OUTPUT_BASE}/exp_C_3mm_to_3mm/checkpoint_best \\"
echo "    --test_data ${CROSS_QA_DIR}/3mm/test.json"
echo ""
echo "# Exp-D测试 (3mm→6mm 跨协议)"
echo "python gpt4o_baseline_comparison_v3.py \\"
echo "    --conditions octa_vlm \\"
echo "    --checkpoint ${OUTPUT_BASE}/exp_C_3mm_to_3mm/checkpoint_best \\"
echo "    --test_data ${CROSS_QA_DIR}/3mm/test_cross_6mm.json"
echo ""
echo "============================================================================"
echo "结束时间: $(date)"
echo "============================================================================"
