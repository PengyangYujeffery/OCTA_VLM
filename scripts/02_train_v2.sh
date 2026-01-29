#!/bin/bash
# OCTA-VLM 训练脚本 v2.0
# 基于 Qwen2.5-VL-3B-Instruct

set -e

# ========== 路径配置 ==========
ROOT_DIR="/home/jovyan/work"
OUTPUT_BASE="${ROOT_DIR}/outputs/octa_vlm"
QA_DIR="${OUTPUT_BASE}/qa_data"

# 训练数据
TRAIN_JSON="${QA_DIR}/octa_qa_train.json"
VAL_JSON="${QA_DIR}/octa_qa_val.json"

# 实验输出
EXP_NAME="exp_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_BASE}/${EXP_NAME}"

# ========== 模型配置 ==========
BASE_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05

# ========== 训练配置 ==========
NUM_EPOCHS=10
BATCH_SIZE=2                # A6000/A100可用2, 较小显存用1
GRADIENT_ACCUM=4            # 有效batch = 2 * 4 = 8
LEARNING_RATE=2e-4
WARMUP_RATIO=0.1
MAX_LENGTH=1024
IMAGE_SIZE=448

# ========== 环境检查 ==========
echo "=============================================="
echo "OCTA-VLM Training v2.0"
echo "Qwen2.5-VL-3B-Instruct + LoRA"
echo "=============================================="
echo ""

# GPU信息
echo "[GPU Information]"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
else
    echo "No NVIDIA GPU detected!"
    exit 1
fi
echo ""

# 检查数据
echo "[Data Check]"
if [ ! -f "$TRAIN_JSON" ]; then
    echo "ERROR: Training data not found: $TRAIN_JSON"
    echo "Please run: bash scripts/00_quick_start.sh first"
    exit 1
fi
TRAIN_COUNT=$(python -c "import json; print(len(json.load(open('$TRAIN_JSON'))))")
VAL_COUNT=$(python -c "import json; print(len(json.load(open('$VAL_JSON'))))")
echo "  Train samples: $TRAIN_COUNT"
echo "  Val samples: $VAL_COUNT"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 保存配置
cat > "$OUTPUT_DIR/config.yaml" << EOF
experiment:
  name: $EXP_NAME
  timestamp: $(date -Iseconds)

model:
  base_model: $BASE_MODEL
  lora_r: $LORA_R
  lora_alpha: $LORA_ALPHA
  lora_dropout: $LORA_DROPOUT

training:
  num_epochs: $NUM_EPOCHS
  batch_size: $BATCH_SIZE
  gradient_accumulation: $GRADIENT_ACCUM
  effective_batch_size: $((BATCH_SIZE * GRADIENT_ACCUM))
  learning_rate: $LEARNING_RATE
  warmup_ratio: $WARMUP_RATIO
  max_length: $MAX_LENGTH
  image_size: $IMAGE_SIZE

data:
  train_json: $TRAIN_JSON
  val_json: $VAL_JSON
  train_samples: $TRAIN_COUNT
  val_samples: $VAL_COUNT
EOF

echo "[Configuration]"
cat "$OUTPUT_DIR/config.yaml"
echo ""

# ========== 开始训练 ==========
echo "=============================================="
echo "Starting training..."
echo "Output: $OUTPUT_DIR"
echo "=============================================="
echo ""

# 切换到代码目录
cd "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]}")")")"

# 运行训练
python -u src/train_v2.py \
    --train_json "$TRAIN_JSON" \
    --val_json "$VAL_JSON" \
    --output_dir "$OUTPUT_DIR" \
    --base_model "$BASE_MODEL" \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --num_epochs $NUM_EPOCHS \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation $GRADIENT_ACCUM \
    --learning_rate $LEARNING_RATE \
    --warmup_ratio $WARMUP_RATIO \
    --max_length $MAX_LENGTH \
    --image_size $IMAGE_SIZE \
    --fp16 \
    2>&1 | tee "$OUTPUT_DIR/training.log"

# ========== 完成 ==========
echo ""
echo "=============================================="
echo "Training Completed!"
echo "=============================================="
echo "Output directory: $OUTPUT_DIR"
echo ""
echo "Contents:"
ls -la "$OUTPUT_DIR"
echo ""
echo "Next: Run evaluation with:"
echo "  bash scripts/03_evaluate.sh $OUTPUT_DIR/checkpoint_best $QA_DIR/octa_qa_test.json"
echo "=============================================="
