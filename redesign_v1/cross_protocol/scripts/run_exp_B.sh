#!/bin/bash
# Cross-Protocol Experiment: Exp-B: 6mm→3mm
# Cross-protocol generalization

TRAIN_DATA="$DATA_DIR/6mm/train_qa.json"
VAL_DATA="$DATA_DIR/6mm/val_qa.json"
OUTPUT_DIR="$OUTPUT_DIR/exp_B"

python train_v4.py \
    --train_json $TRAIN_DATA \
    --val_json $VAL_DATA \
    --output_dir $OUTPUT_DIR \
    --epochs 3 \
    --batch_size 2 \
    --lr 5e-5 \
    --weight_impossible 2.5

echo "Training complete for Exp-B: 6mm→3mm"
