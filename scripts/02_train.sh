#!/bin/bash
# OCTA-VLM 训练脚本

set -e

# ============ 配置 ============
# 数据路径
TRAIN_JSON="/home/jovyan/work/octa_vlm/data/octa_qa_train.json"
VAL_JSON="/home/jovyan/work/octa_vlm/data/octa_qa_val.json"
OUTPUT_DIR="/home/jovyan/work/octa_vlm/outputs/exp_$(date +%Y%m%d_%H%M%S)"

# 模型配置
BASE_MODEL="Qwen/Qwen2-VL-2B-Instruct"
LORA_R=16
LORA_ALPHA=32

# 训练配置
NUM_EPOCHS=10
BATCH_SIZE=2
LEARNING_RATE=2e-4
MAX_LENGTH=512
IMAGE_SIZE=384

# ============ 环境检查 ============
echo "======================================"
echo "OCTA-VLM Training"
echo "======================================"
echo "GPU Info:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "======================================"

# 创建输出目录
mkdir -p ${OUTPUT_DIR}

# 保存配置
cat > ${OUTPUT_DIR}/config.txt << EOF
Train JSON: ${TRAIN_JSON}
Val JSON: ${VAL_JSON}
Base Model: ${BASE_MODEL}
LoRA R: ${LORA_R}
LoRA Alpha: ${LORA_ALPHA}
Epochs: ${NUM_EPOCHS}
Batch Size: ${BATCH_SIZE}
Learning Rate: ${LEARNING_RATE}
Max Length: ${MAX_LENGTH}
Image Size: ${IMAGE_SIZE}
Start Time: $(date)
EOF

# ============ 开始训练 ============
echo "Starting training..."

python src/train.py \
    --train_json ${TRAIN_JSON} \
    --val_json ${VAL_JSON} \
    --output_dir ${OUTPUT_DIR} \
    --base_model ${BASE_MODEL} \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --num_epochs ${NUM_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --learning_rate ${LEARNING_RATE} \
    --max_length ${MAX_LENGTH} \
    --image_size ${IMAGE_SIZE} \
    --fp16 \
    --num_workers 4 \
    --log_steps 50 \
    --save_epochs 2

echo "======================================"
echo "Training completed!"
echo "Output: ${OUTPUT_DIR}"
echo "End Time: $(date)"
echo "======================================"
